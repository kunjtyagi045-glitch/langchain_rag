"""
Unit tests for retrieval strategies.

BM25 tests use documents directly (no model/ChromaDB download).
Dense and hybrid tests mock ChromaDB + embeddings so they're offline.
"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.core.settings import RetrievalConfig
from src.retrieval.retrievers import (
    build_sparse_retriever,
    build_retriever,
    _load_corpus_from_collection,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _cfg(**kwargs) -> RetrievalConfig:
    defaults = {"strategy": "sparse", "dense_top_k": 10, "sparse_top_k": 5, "rrf_k": 60}
    defaults.update(kwargs)
    return RetrievalConfig(**defaults)


def _docs() -> list[Document]:
    return [
        Document(page_content="Python is a programming language", metadata={"doc_id": "d1", "chunk_id": "c1"}),
        Document(page_content="Machine learning uses statistics",   metadata={"doc_id": "d2", "chunk_id": "c2"}),
        Document(page_content="Python is widely used in AI",         metadata={"doc_id": "d3", "chunk_id": "c3"}),
        Document(page_content="Deep learning is a machine learning subset", metadata={"doc_id": "d4", "chunk_id": "c4"}),
        Document(page_content="FastAPI is a Python web framework",   metadata={"doc_id": "d5", "chunk_id": "c5"}),
    ]


# ── BM25 ──────────────────────────────────────────────────────────────────────

def test_bm25_returns_base_retriever() -> None:
    retriever = build_sparse_retriever("col", _cfg(), corpus=_docs())
    assert isinstance(retriever, BaseRetriever)


def test_bm25_returns_up_to_k_results() -> None:
    retriever = build_sparse_retriever("col", _cfg(sparse_top_k=2), corpus=_docs())
    results = retriever.invoke("Python programming")
    assert len(results) <= 2


def test_bm25_keyword_relevance() -> None:
    """Documents containing query keywords should rank first."""
    retriever = build_sparse_retriever("col", _cfg(sparse_top_k=5), corpus=_docs())
    results = retriever.invoke("Python")
    # At least one of the top results should contain "Python"
    assert any("Python" in r.page_content for r in results)


def test_bm25_different_queries_different_results() -> None:
    """Different keywords should return different top results."""
    retriever = build_sparse_retriever("col", _cfg(sparse_top_k=1), corpus=_docs())
    python_top = retriever.invoke("Python language")[0].page_content
    ml_top = retriever.invoke("machine learning statistics")[0].page_content
    assert python_top != ml_top


def test_bm25_empty_corpus_returns_retriever() -> None:
    """Empty corpus should not raise — returns a placeholder retriever."""
    retriever = build_sparse_retriever("col", _cfg(), corpus=[])
    assert isinstance(retriever, BaseRetriever)


def test_bm25_metadata_preserved() -> None:
    """Metadata from corpus documents should survive retrieval."""
    retriever = build_sparse_retriever("col", _cfg(sparse_top_k=5), corpus=_docs())
    results = retriever.invoke("Python")
    assert all("doc_id" in r.metadata for r in results)


# ── corpus loader ─────────────────────────────────────────────────────────────

def test_load_corpus_nonexistent_collection_returns_empty() -> None:
    """When the collection does not exist, return [] without raising."""
    class _FakeClient:
        def get_collection(self, name):
            raise Exception("not found")

    class _FakeManager:
        _client = _FakeClient()

    result = _load_corpus_from_collection("missing", _FakeManager())
    assert result == []


def test_load_corpus_filters_empty_docs() -> None:
    """Documents with blank text should be excluded from the corpus."""
    class _FakeCol:
        def get(self, **kwargs):
            return {
                "documents": ["real content", "", "  ", "more content"],
                "metadatas": [{}, {}, {}, {}],
            }

    class _FakeClient:
        def get_collection(self, name):
            return _FakeCol()

    class _FakeManager:
        _client = _FakeClient()

    result = _load_corpus_from_collection("col", _FakeManager())
    assert len(result) == 2
    assert all(r.page_content.strip() for r in result)


# ── build_retriever factory ───────────────────────────────────────────────────

def test_build_retriever_sparse_returns_bm25(monkeypatch) -> None:
    retriever = build_retriever(
        "col",
        config=_cfg(strategy="sparse"),
        corpus=_docs(),
    )
    assert isinstance(retriever, BaseRetriever)


def test_build_retriever_dense_requires_store(monkeypatch) -> None:
    """Dense retriever needs a ChromaDB store — test that it at least builds."""
    from unittest.mock import MagicMock

    mock_store = MagicMock()
    mock_store.as_retriever.return_value = MagicMock(spec=BaseRetriever)

    mock_manager = MagicMock()
    mock_manager.get_or_create_store.return_value = mock_store

    retriever = build_retriever(
        "col",
        config=_cfg(strategy="dense"),
        manager=mock_manager,
        embedding_function=MagicMock(),
    )
    mock_manager.get_or_create_store.assert_called_once()
    assert retriever is mock_store.as_retriever.return_value


# ── pipeline integration (sparse only, no model) ─────────────────────────────

def test_pipeline_retrieve_sparse_no_reranking() -> None:
    from src.core.settings import RerankingConfig
    from src.retrieval.pipeline import RetrievalPipeline

    pipeline = RetrievalPipeline(
        collection_name="col",
        retrieval_config=_cfg(strategy="sparse", sparse_top_k=3),
        reranking_config=RerankingConfig(enabled=False),
        corpus=_docs(),
    )
    results = pipeline.retrieve("Python programming")
    assert isinstance(results, list)
    assert all(isinstance(d, Document) for d in results)
    assert len(results) <= 3


def test_pipeline_retrieve_with_mock_reranker() -> None:
    """Pipeline with reranking enabled and a mock reranker."""
    from unittest.mock import MagicMock
    from src.core.settings import RerankingConfig
    from src.retrieval.pipeline import RetrievalPipeline

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = _docs()[:2]

    pipeline = RetrievalPipeline(
        collection_name="col",
        retrieval_config=_cfg(strategy="sparse", sparse_top_k=5),
        reranking_config=RerankingConfig(enabled=True),
        corpus=_docs(),
        reranker=mock_reranker,
    )
    results = pipeline.retrieve("Python")
    mock_reranker.rerank.assert_called_once()
    assert len(results) == 2
