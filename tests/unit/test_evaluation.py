"""
Unit tests for the evaluation framework.

Covers:
  - Built-in token-level metrics (answer_f1, answer_em, context_recall)
  - EvalCase / dataset serialisation
  - EvaluationRunner with a mock GenerationService
  - EvaluationReport aggregation and JSON serialisation
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from src.evaluation.dataset import EvalCase, load_dataset, save_dataset
from src.evaluation.metrics import answer_em, answer_f1, context_recall, score_case
from src.evaluation.runner import EvaluationReport, EvaluationRunner, EvalResult


# ── answer_f1 ─────────────────────────────────────────────────────────────────

def test_f1_identical() -> None:
    assert answer_f1("the cat sat", "the cat sat") == 1.0


def test_f1_no_overlap() -> None:
    assert answer_f1("dog runs fast", "cat sits slowly") == 0.0


def test_f1_partial_overlap() -> None:
    score = answer_f1("the cat sat on mat", "the cat sat")
    assert 0 < score < 1


def test_f1_empty_prediction() -> None:
    assert answer_f1("", "some ground truth") == 0.0


def test_f1_empty_ground_truth() -> None:
    assert answer_f1("some prediction", "") == 0.0


def test_f1_case_insensitive() -> None:
    assert answer_f1("RAG is great", "rag is great") == 1.0


def test_f1_ignores_punctuation() -> None:
    assert answer_f1("RAG, is great.", "RAG is great") == 1.0


def test_f1_symmetric() -> None:
    a, b = "one two three", "two three four"
    assert abs(answer_f1(a, b) - answer_f1(b, a)) < 1e-9


# ── answer_em ─────────────────────────────────────────────────────────────────

def test_em_exact() -> None:
    assert answer_em("RAG is great", "RAG is great") == 1.0


def test_em_case_normalized() -> None:
    assert answer_em("rag is great", "RAG IS GREAT") == 1.0


def test_em_different() -> None:
    assert answer_em("RAG is great", "RAG is bad") == 0.0


def test_em_leading_whitespace() -> None:
    assert answer_em("  RAG  ", "RAG") == 1.0


# ── context_recall ────────────────────────────────────────────────────────────

def test_context_recall_full() -> None:
    # Every word in ground truth is in the context
    assert context_recall("retrieval augmented generation", ["retrieval augmented generation is powerful"]) == 1.0


def test_context_recall_zero() -> None:
    assert context_recall("quantum physics", ["cats and dogs"]) == 0.0


def test_context_recall_partial() -> None:
    score = context_recall("retrieval augmented generation", ["retrieval augmented"])
    # "generation" is missing → ~0.67
    assert 0.5 < score < 1.0


def test_context_recall_empty_gt() -> None:
    assert context_recall("", ["some context"]) == 0.0


def test_context_recall_multiple_chunks() -> None:
    # Every token from ground truth appears in at least one chunk
    # ground truth tokens: {"dense", "sparse", "retrieval"}
    score = context_recall(
        "dense sparse retrieval",
        ["dense retrieval uses embeddings", "sparse retrieval uses BM25"],
    )
    assert score == 1.0


# ── score_case ────────────────────────────────────────────────────────────────

def test_score_case_returns_all_keys() -> None:
    result = score_case("answer", "ground truth", ["context"])
    assert "answer_f1" in result
    assert "answer_em" in result
    assert "context_recall" in result
    assert "context_length" in result


# ── EvalCase / dataset ────────────────────────────────────────────────────────

def test_eval_case_round_trip() -> None:
    case = EvalCase(question="Q?", ground_truth="A.", doc_ids=["doc1"])
    assert case.to_dict() == {"question": "Q?", "ground_truth": "A.", "doc_ids": ["doc1"]}


def test_save_load_dataset(tmp_path: Path) -> None:
    cases = [
        EvalCase("What is RAG?", "RAG stands for Retrieval Augmented Generation.", []),
        EvalCase("What is LCEL?", "LCEL is LangChain Expression Language.", []),
    ]
    path = tmp_path / "eval.json"
    save_dataset(path, cases)

    loaded = load_dataset(path)
    assert len(loaded) == 2
    assert loaded[0].question == "What is RAG?"
    assert loaded[1].ground_truth == "LCEL is LangChain Expression Language."


def test_load_dataset_missing_field(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('[{"question": "Q?"}]')  # missing ground_truth
    with pytest.raises(ValueError, match="ground_truth"):
        load_dataset(path)


def test_load_dataset_not_array(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"question": "Q?", "ground_truth": "A."}')
    with pytest.raises(ValueError):
        load_dataset(path)


# ── EvaluationRunner ──────────────────────────────────────────────────────────

def _mock_service(answer: str, contexts: list[str]) -> MagicMock:
    """Return a mock GenerationService whose .generate() returns fixed values."""
    from src.generation.rag_pipeline import GenerationResult

    service = MagicMock()
    result = GenerationResult(
        answer=answer,
        citations=[],
        source_docs=[Document(page_content=c, metadata={}) for c in contexts],
        conversation_id="test",
        latency_ms=50,
    )
    service.generate.return_value = result
    return service


def test_runner_produces_report() -> None:
    cases = [EvalCase("What is RAG?", "RAG is Retrieval Augmented Generation.")]
    service = _mock_service("RAG is Retrieval Augmented Generation.", ["RAG context"])
    runner = EvaluationRunner(generation_service=service)
    report = runner.run(cases)

    assert len(report.cases) == 1
    assert report.cases[0].question == "What is RAG?"
    assert report.cases[0].metrics["answer_f1"] == 1.0
    assert report.cases[0].metrics["answer_em"] == 1.0


def test_runner_aggregates_metrics() -> None:
    cases = [
        EvalCase("Q1?", "exact answer"),
        EvalCase("Q2?", "exact answer"),
    ]
    service = _mock_service("exact answer", ["exact answer context"])
    runner = EvaluationRunner(generation_service=service)
    report = runner.run(cases)

    assert report.aggregate["answer_f1"] == 1.0
    assert "mean_latency_ms" in report.aggregate


def test_runner_multiple_cases_different_scores() -> None:
    from unittest.mock import patch

    cases = [EvalCase("Q1?", "correct"), EvalCase("Q2?", "correct")]

    answers = ["correct", "wrong answer totally different"]
    call_count = 0

    def side_effect(question: str):
        nonlocal call_count
        from src.generation.rag_pipeline import GenerationResult
        answer = answers[call_count % len(answers)]
        call_count += 1
        return GenerationResult(
            answer=answer, citations=[], source_docs=[], conversation_id="x", latency_ms=10
        )

    service = MagicMock()
    service.generate.side_effect = side_effect

    runner = EvaluationRunner(generation_service=service)
    report = runner.run(cases)

    assert 0 < report.aggregate["answer_f1"] < 1.0


def test_runner_empty_dataset_raises() -> None:
    runner = EvaluationRunner(generation_service=MagicMock())
    with pytest.raises(ValueError, match="empty"):
        runner.run([])


# ── EvaluationReport ─────────────────────────────────────────────────────────

def test_report_save_json(tmp_path: Path) -> None:
    report = EvaluationReport(
        cases=[
            EvalResult(
                question="Q?",
                generated_answer="A.",
                retrieved_contexts=["ctx"],
                ground_truth="A.",
                metrics={"answer_f1": 1.0, "answer_em": 1.0},
                latency_ms=42,
            )
        ],
        aggregate={"answer_f1": 1.0, "answer_em": 1.0, "mean_latency_ms": 42.0},
        metadata={"timestamp": "2025-01-01T00:00:00"},
    )
    path = tmp_path / "report.json"
    report.save_json(path)

    data = json.loads(path.read_text())
    assert data["aggregate"]["answer_f1"] == 1.0
    assert len(data["cases"]) == 1
    assert data["cases"][0]["metrics"]["answer_em"] == 1.0
