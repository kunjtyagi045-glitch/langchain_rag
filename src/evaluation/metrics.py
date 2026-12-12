"""
Built-in evaluation metrics — no LLM or API key required.

Interview note — why build-in metrics alongside RAGAS?
  RAGAS faithfulness and answer-relevancy are powerful but require LLM calls
  for each test case — expensive and slow in CI.  Token-level metrics run in
  microseconds and catch regressions reliably (a hallucinated answer almost
  always has lower F1 against the ground truth).  Use both: token metrics for
  fast CI smoke tests, RAGAS for deeper offline evaluation.

Metric catalogue
  answer_f1       — word-level F1 between generated answer and ground truth
  answer_em       — exact match after normalization (lowercase + strip punctuation)
  context_recall  — fraction of ground-truth words that appear in any retrieved chunk
  context_length  — number of retrieved chunks (proxy for retrieval breadth)
"""

from __future__ import annotations

import re
import string


# ── helpers ───────────────────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def _tokens(text: str) -> list[str]:
    return _normalize(text).split()


# ── public metrics ────────────────────────────────────────────────────────────

def answer_f1(prediction: str, ground_truth: str) -> float:
    """
    Word-level F1 between prediction and ground truth (SQuAD-style).

    F1 = 2 * precision * recall / (precision + recall)
    where precision = |common| / |pred| and recall = |common| / |gt|.

    Uses multiset (bag-of-words) counts so "the cat sat" vs "cat cat sat"
    is scored correctly.
    """
    pred = _tokens(prediction)
    gt = _tokens(ground_truth)
    if not pred or not gt:
        return 0.0

    # Multiset intersection
    from collections import Counter
    pred_counts = Counter(pred)
    gt_counts = Counter(gt)
    common = sum((pred_counts & gt_counts).values())

    if common == 0:
        return 0.0

    precision = common / len(pred)
    recall = common / len(gt)
    return 2 * precision * recall / (precision + recall)


def answer_em(prediction: str, ground_truth: str) -> float:
    """
    Exact Match after normalization. Returns 1.0 or 0.0.
    """
    return 1.0 if _normalize(prediction) == _normalize(ground_truth) else 0.0


def context_recall(ground_truth: str, contexts: list[str]) -> float:
    """
    Fraction of ground-truth tokens that appear in at least one retrieved chunk.

    This is a rough proxy for the RAGAS context recall metric (which uses an
    LLM to identify ground-truth claims rather than tokens).  It is fast and
    has no external dependencies.

    Returns 0.0 when ground_truth is empty, 1.0 when all GT tokens are found.
    """
    gt_tokens = set(_tokens(ground_truth))
    if not gt_tokens:
        return 0.0

    all_context_tokens: set[str] = set()
    for ctx in contexts:
        all_context_tokens.update(_tokens(ctx))

    matched = gt_tokens & all_context_tokens
    return len(matched) / len(gt_tokens)


def context_length(contexts: list[str]) -> int:
    """Number of retrieved chunks — proxy for retrieval breadth."""
    return len(contexts)


# ── composite scorer ──────────────────────────────────────────────────────────

def score_case(
    prediction: str,
    ground_truth: str,
    contexts: list[str],
) -> dict[str, float]:
    """Return all built-in metrics for a single test case."""
    return {
        "answer_f1": answer_f1(prediction, ground_truth),
        "answer_em": answer_em(prediction, ground_truth),
        "context_recall": context_recall(ground_truth, contexts),
        "context_length": float(context_length(contexts)),
    }
