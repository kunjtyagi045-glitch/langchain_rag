"""
EvaluationRunner — orchestrates the full evaluation loop.

Flow for each test case
  1. Run the RAG pipeline (GenerationService.generate)
  2. Compute built-in token-level metrics (no LLM needed)
  3. Optionally run RAGAS metrics (requires DeepSeek API key)
  4. Aggregate per-case metrics into a report

Interview note — sync vs async:
  GenerationService.generate() is synchronous.  Using it here (instead of
  agenerate) keeps the runner simple — evaluation is batch, not interactive,
  so there is no benefit to async concurrency.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.evaluation.dataset import EvalCase
from src.evaluation.metrics import score_case
from src.observability.logging import get_logger

logger = get_logger(__name__)


# ── result / report types ─────────────────────────────────────────────────────

@dataclass
class EvalResult:
    question: str
    generated_answer: str
    retrieved_contexts: list[str]
    ground_truth: str
    metrics: dict[str, float]
    latency_ms: int


@dataclass
class EvaluationReport:
    cases: list[EvalResult]
    aggregate: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def print_summary(self) -> None:
        print(f"\n{'='*55}")
        print(f"  Evaluation Report  ({self.metadata.get('timestamp', '')})")
        print(f"  Cases: {len(self.cases)}")
        print(f"{'='*55}")
        for name, value in sorted(self.aggregate.items()):
            print(f"  {name:<28} {value:.4f}")
        print(f"{'='*55}\n")

    def to_dict(self) -> dict:
        return {
            "metadata": self.metadata,
            "aggregate": self.aggregate,
            "cases": [
                {
                    "question": r.question,
                    "generated_answer": r.generated_answer,
                    "ground_truth": r.ground_truth,
                    "latency_ms": r.latency_ms,
                    "metrics": r.metrics,
                    "retrieved_contexts": r.retrieved_contexts,
                }
                for r in self.cases
            ],
        }

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Evaluation report saved", path=str(path))


# ── runner ────────────────────────────────────────────────────────────────────

class EvaluationRunner:
    """
    Run evaluation on a dataset of EvalCase objects.

    Parameters
    ----------
    generation_service:
        A GenerationService with .generate(question) method.
    run_ragas:
        Enable RAGAS LLM-judge metrics.  Requires a configured LLM and API key.
    llm:
        LLM to pass to RAGAS (defaults to get_llm() if None).
    embeddings:
        Embeddings to pass to RAGAS (defaults to get_embeddings() if None).
    """

    def __init__(
        self,
        generation_service: Any,
        run_ragas: bool = False,
        llm: Any = None,
        embeddings: Any = None,
    ) -> None:
        self._service = generation_service
        self._run_ragas = run_ragas
        self._llm = llm
        self._embeddings = embeddings

    def run(self, dataset: list[EvalCase]) -> EvaluationReport:
        if not dataset:
            raise ValueError("Dataset is empty")

        logger.info("Starting evaluation", cases=len(dataset))
        results: list[EvalResult] = []

        for i, case in enumerate(dataset):
            logger.info(f"Evaluating case {i+1}/{len(dataset)}", question=case.question[:60])
            t0 = time.monotonic()

            try:
                gen = self._service.generate(case.question)
                contexts = [d.page_content for d in gen.source_docs]
                answer = gen.answer
                latency = int((time.monotonic() - t0) * 1000)
            except Exception as exc:
                logger.error("Generation failed for case", question=case.question, error=str(exc))
                # Record the failure with zero scores
                results.append(EvalResult(
                    question=case.question,
                    generated_answer="",
                    retrieved_contexts=[],
                    ground_truth=case.ground_truth,
                    metrics={k: 0.0 for k in ("answer_f1", "answer_em", "context_recall", "context_length")},
                    latency_ms=0,
                ))
                continue

            metrics = score_case(answer, case.ground_truth, contexts)
            results.append(EvalResult(
                question=case.question,
                generated_answer=answer,
                retrieved_contexts=contexts,
                ground_truth=case.ground_truth,
                metrics=metrics,
                latency_ms=latency,
            ))

        # Optional RAGAS
        if self._run_ragas and results:
            self._add_ragas_scores(results)

        # Aggregate: mean of each metric across all cases
        all_metric_keys = set()
        for r in results:
            all_metric_keys.update(r.metrics.keys())

        aggregate: dict[str, float] = {}
        for key in sorted(all_metric_keys):
            vals = [r.metrics.get(key, 0.0) for r in results]
            aggregate[key] = sum(vals) / len(vals)

        # Also include mean latency
        aggregate["mean_latency_ms"] = sum(r.latency_ms for r in results) / len(results)

        import datetime
        report = EvaluationReport(
            cases=results,
            aggregate=aggregate,
            metadata={
                "timestamp": datetime.datetime.now().isoformat(),
                "total_cases": len(results),
                "ragas_enabled": self._run_ragas,
            },
        )
        logger.info("Evaluation complete", aggregate=aggregate)
        return report

    def _add_ragas_scores(self, results: list[EvalResult]) -> None:
        try:
            from src.evaluation.ragas_evaluator import run_ragas
            llm = self._llm
            emb = self._embeddings
            if llm is None:
                from src.generation.llm_factory import get_llm
                llm = get_llm()
            if emb is None:
                from src.embeddings.factory import get_embeddings
                emb = get_embeddings()

            ragas_scores = run_ragas(results, llm=llm, embeddings=emb)
            # ragas_scores are aggregates; annotate each case with the same values
            # (per-case RAGAS scores require a different call — omitted for simplicity)
            for r in results:
                r.metrics.update({f"ragas_{k}": v for k, v in ragas_scores.items()})
        except Exception as exc:
            logger.error("RAGAS evaluation failed", error=str(exc))
