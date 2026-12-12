"""
Unit tests for the CrossEncoder reranker — uses a mock encoder, no download.
"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src.core.settings import RerankingConfig
from src.retrieval.reranker import DocumentReranker


# ── mock cross-encoder ────────────────────────────────────────────────────────

class MockCrossEncoder:
    """
    Keyword-overlap scorer — no model download needed.
    Score = Σ doc.count(word) for each word in query.
    Counting occurrences in the doc (not just presence) lets tests
    distinguish "java java java" > "java spring boot" for query "java java".
    """

    def predict(self, pairs: list[tuple[str, str]], **kwargs) -> list[float]:
        scores = []
        for query, doc in pairs:
            q_words = query.lower().split()
            d_words = doc.lower().split()
            scores.append(float(sum(d_words.count(w) for w in q_words)))
        return scores


def _cfg(top_k: int = 3, enabled: bool = True) -> RerankingConfig:
    return RerankingConfig(
        enabled=enabled,
        model="cross-encoder/ms-marco-MiniLM-L6-v2",
        top_k=top_k,
        batch_size=8,
    )


def _reranker(top_k: int = 3) -> DocumentReranker:
    return DocumentReranker(config=_cfg(top_k=top_k), cross_encoder=MockCrossEncoder())


def _docs(texts: list[str]) -> list[Document]:
    return [Document(page_content=t, metadata={"chunk_id": f"c{i}"}) for i, t in enumerate(texts)]


# ── basic reranking ───────────────────────────────────────────────────────────

def test_rerank_returns_list_of_documents() -> None:
    docs = _docs(["python language", "machine learning", "deep neural networks"])
    result = _reranker().rerank("python programming", docs)
    assert isinstance(result, list)
    assert all(isinstance(d, Document) for d in result)


def test_rerank_respects_top_k() -> None:
    docs = _docs(["a b c", "d e f", "g h i", "j k l", "m n o"])
    result = _reranker(top_k=2).rerank("a b", docs)
    assert len(result) == 2


def test_rerank_top_k_larger_than_candidates() -> None:
    """When top_k >= len(docs), return all docs (no padding)."""
    docs = _docs(["alpha beta", "gamma delta"])
    result = _reranker(top_k=10).rerank("alpha", docs)
    assert len(result) == 2


def test_rerank_sorts_by_relevance() -> None:
    """The most keyword-overlapping document should come first."""
    docs = _docs([
        "python is great",         # 0 overlap with "java"
        "java spring boot",         # 2 overlap
        "java enterprise edition",  # 2 overlap
        "java java java",           # 3 overlap
    ])
    result = _reranker(top_k=4).rerank("java java", docs)
    assert result[0].page_content == "java java java"


def test_rerank_empty_input_returns_empty() -> None:
    result = _reranker().rerank("query", [])
    assert result == []


def test_rerank_single_document() -> None:
    docs = _docs(["only document"])
    result = _reranker(top_k=5).rerank("only", docs)
    assert len(result) == 1
    assert result[0].page_content == "only document"


# ── rerank_with_scores ────────────────────────────────────────────────────────

def test_rerank_with_scores_returns_tuples() -> None:
    docs = _docs(["python language", "java framework"])
    result = _reranker().rerank_with_scores("python", docs)
    assert isinstance(result, list)
    for doc, score in result:
        assert isinstance(doc, Document)
        assert isinstance(score, float)


def test_rerank_with_scores_descending_order() -> None:
    docs = _docs(["a a a", "a a", "a", "z z z"])
    result = _reranker(top_k=4).rerank_with_scores("a a a", docs)
    scores = [s for _, s in result]
    assert scores == sorted(scores, reverse=True)


def test_rerank_with_scores_respects_top_k() -> None:
    docs = _docs(["one", "two", "three", "four", "five"])
    result = _reranker(top_k=3).rerank_with_scores("query", docs)
    assert len(result) == 3


def test_rerank_with_scores_empty_input() -> None:
    assert _reranker().rerank_with_scores("query", []) == []


# ── metadata preservation ─────────────────────────────────────────────────────

def test_rerank_preserves_chunk_metadata() -> None:
    docs = [
        Document(page_content="python is great", metadata={"chunk_id": "c1", "doc_id": "d1"}),
        Document(page_content="java enterprise", metadata={"chunk_id": "c2", "doc_id": "d2"}),
    ]
    result = _reranker(top_k=2).rerank("python", docs)
    assert all("chunk_id" in d.metadata for d in result)
    assert all("doc_id" in d.metadata for d in result)
