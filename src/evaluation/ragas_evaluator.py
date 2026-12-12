"""
RAGAS evaluation wrapper (optional — requires a configured LLM).

RAGAS metrics used
  faithfulness       — answer contains only info from retrieved context
  answer_relevancy   — answer actually addresses the question
  context_precision  — retrieved chunks are relevant to the question
  context_recall     — retrieved chunks cover the ground-truth answer

All four metrics use an LLM as a judge.  We inject our DeepSeek LLM so no
separate API key or model download is needed.

Interview note — why RAGAS over manual LLM-judge prompts?
  RAGAS defines standardised prompts, normalises scores to [0, 1], and
  aggregates results with confidence intervals.  Rolling your own judge prompt
  works for one metric but becomes unmaintainable for a full suite.

Usage
  from src.evaluation.ragas_evaluator import run_ragas
  scores = run_ragas(results, llm=our_llm, embeddings=our_embeddings)
  # scores: {"faithfulness": 0.87, "answer_relevancy": 0.91, ...}
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.observability.logging import get_logger

if TYPE_CHECKING:
    from src.evaluation.runner import EvalResult

logger = get_logger(__name__)

# RAGAS metrics to run (can be overridden by caller)
_DEFAULT_METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]


def _import_ragas():
    try:
        import ragas
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
        return evaluate, [faithfulness, answer_relevancy, context_precision, context_recall]
    except ImportError as exc:
        raise ImportError(
            "ragas is required for RAGAS evaluation. pip install ragas"
        ) from exc


def run_ragas(
    results: "list[EvalResult]",
    llm: Any,
    embeddings: Any,
    metrics: list[str] | None = None,
) -> dict[str, float]:
    """
    Run RAGAS metrics on a list of EvalResult objects.

    Parameters
    ----------
    results:
        Output of EvaluationRunner.run() — each has question, generated_answer,
        retrieved_contexts, and ground_truth.
    llm:
        A LangChain BaseChatModel (e.g. our DeepSeek instance).
    embeddings:
        A LangChain Embeddings instance (e.g. our HuggingFaceEmbeddings singleton).
    metrics:
        Subset of _DEFAULT_METRICS to run.  None → all four.

    Returns
    -------
    dict[str, float]  — metric_name -> mean score across all results
    """
    evaluate, ragas_metrics = _import_ragas()

    try:
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        ragas_llm = LangchainLLMWrapper(llm)
        ragas_emb = LangchainEmbeddingsWrapper(embeddings)
    except ImportError:
        # Older RAGAS versions accept the LangChain objects directly
        ragas_llm = llm
        ragas_emb = embeddings

    # Inject our LLM and embeddings into every metric
    for metric in ragas_metrics:
        if hasattr(metric, "llm"):
            metric.llm = ragas_llm
        if hasattr(metric, "embeddings"):
            metric.embeddings = ragas_emb

    # Build HuggingFace Dataset
    try:
        from datasets import Dataset
    except ImportError as exc:
        raise ImportError(
            "datasets is required for RAGAS. pip install datasets"
        ) from exc

    dataset = Dataset.from_dict({
        "question":     [r.question for r in results],
        "answer":       [r.generated_answer for r in results],
        "contexts":     [r.retrieved_contexts for r in results],
        "ground_truth": [r.ground_truth for r in results],
    })

    logger.info("Running RAGAS evaluation", cases=len(results))
    result = evaluate(dataset, metrics=ragas_metrics)

    # result.to_pandas() gives per-case scores; .scores gives aggregates
    scores: dict[str, float] = {}
    try:
        df = result.to_pandas()
        for col in df.columns:
            if col not in ("question", "answer", "contexts", "ground_truth"):
                scores[col] = float(df[col].mean())
    except Exception:
        # Fallback for API changes across RAGAS versions
        scores = dict(result.scores) if hasattr(result, "scores") else {}

    logger.info("RAGAS evaluation complete", scores=scores)
    return scores
