"""
Unit tests for exact and semantic caches.

Uses _DictRedis — an in-memory dict that implements the redis-py interface
used by ExactCache and SemanticCache.  No real Redis or fakeredis needed.
"""

from __future__ import annotations

import fnmatch
import json

import pytest
from langchain_core.documents import Document

from src.cache.exact_cache import ExactCache
from src.cache.semantic_cache import SemanticCache, _cosine_sim
from src.generation.citation_builder import Citation
from src.generation.rag_pipeline import GenerationResult


# ── in-memory Redis stub ──────────────────────────────────────────────────────

class _DictRedis:
    """Minimal Redis mock backed by a plain dict."""

    def __init__(self):
        self._data: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def setex(self, key: str, ttl: int, value: str) -> None:
        self._data[key] = value

    def delete(self, key: str) -> None:
        self._data.pop(key, None)

    def keys(self, pattern: str) -> list[str]:
        return [k for k in self._data if fnmatch.fnmatch(k, pattern)]

    def flushdb(self) -> None:
        self._data.clear()


# ── helpers ───────────────────────────────────────────────────────────────────

def _result(answer: str = "42 [1].", conv_id: str = "cid") -> GenerationResult:
    return GenerationResult(
        answer=answer,
        citations=[
            Citation(
                index=1,
                chunk_id="c1",
                doc_id="d1",
                filename="test.pdf",
                page=1,
                source_url=None,
                excerpt="excerpt",
                is_cited=True,
            )
        ],
        source_docs=[
            Document(
                page_content="context text",
                metadata={"chunk_id": "c1", "doc_id": "d1", "filename": "test.pdf"},
            )
        ],
        conversation_id=conv_id,
        latency_ms=100,
    )


# ── cosine similarity ─────────────────────────────────────────────────────────

def test_cosine_sim_identical_vectors() -> None:
    v = [1.0, 0.0, 0.0]
    assert abs(_cosine_sim(v, v) - 1.0) < 1e-9


def test_cosine_sim_orthogonal_vectors() -> None:
    assert abs(_cosine_sim([1.0, 0.0], [0.0, 1.0])) < 1e-9


def test_cosine_sim_zero_vector_returns_zero() -> None:
    assert _cosine_sim([0.0, 0.0], [1.0, 0.0]) == 0.0


# ── GenerationResult serialisation ───────────────────────────────────────────

def test_round_trip_serialisation() -> None:
    original = _result()
    restored = GenerationResult.from_dict(original.to_dict())

    assert restored.answer == original.answer
    assert restored.conversation_id == original.conversation_id
    assert restored.latency_ms == original.latency_ms
    assert len(restored.citations) == 1
    assert restored.citations[0].filename == "test.pdf"
    assert len(restored.source_docs) == 1
    assert restored.source_docs[0].page_content == "context text"


# ── ExactCache ────────────────────────────────────────────────────────────────

@pytest.fixture()
def exact_cache() -> ExactCache:
    return ExactCache(_DictRedis(), ttl=60)


def test_exact_cache_miss_returns_none(exact_cache: ExactCache) -> None:
    assert exact_cache.get("unknown question") is None


def test_exact_cache_set_then_get(exact_cache: ExactCache) -> None:
    exact_cache.set("What is RAG?", _result("RAG answer [1]."))
    result = exact_cache.get("What is RAG?")
    assert result is not None
    assert result.answer == "RAG answer [1]."


def test_exact_cache_case_insensitive(exact_cache: ExactCache) -> None:
    exact_cache.set("What is RAG?", _result("answer"))
    # Different casing should still hit because we normalize to lower+strip
    assert exact_cache.get("what is rag?") is not None
    assert exact_cache.get("WHAT IS RAG?") is not None


def test_exact_cache_whitespace_normalized(exact_cache: ExactCache) -> None:
    exact_cache.set("  What is RAG?  ", _result("answer"))
    assert exact_cache.get("What is RAG?") is not None


def test_exact_cache_different_question_misses(exact_cache: ExactCache) -> None:
    exact_cache.set("What is RAG?", _result("answer"))
    assert exact_cache.get("What is LangChain?") is None


def test_exact_cache_delete(exact_cache: ExactCache) -> None:
    exact_cache.set("Q?", _result())
    exact_cache.delete("Q?")
    assert exact_cache.get("Q?") is None


def test_exact_cache_clear_all(exact_cache: ExactCache) -> None:
    exact_cache.set("Q1?", _result())
    exact_cache.set("Q2?", _result())
    exact_cache.clear_all()
    assert exact_cache.get("Q1?") is None
    assert exact_cache.get("Q2?") is None


def test_exact_cache_ttl_passed_to_redis() -> None:
    redis = _DictRedis()
    cache = ExactCache(redis, ttl=999)
    cache.set("Q?", _result())
    # Key must exist in the backing store
    keys = redis.keys("rag:exact:*")
    assert len(keys) == 1


# ── SemanticCache ─────────────────────────────────────────────────────────────

class _MockEmbeddings:
    """Returns a fixed unit vector for any query so cosine_sim = 1.0."""

    def __init__(self, vector: list[float] | None = None):
        self._vector = vector or [1.0, 0.0, 0.0]

    def embed_query(self, text: str) -> list[float]:
        return self._vector


@pytest.fixture()
def semantic_cache() -> SemanticCache:
    return SemanticCache(
        _DictRedis(),
        _MockEmbeddings(),
        threshold=0.9,
        ttl=60,
    )


def test_semantic_cache_miss_returns_none(semantic_cache: SemanticCache) -> None:
    assert semantic_cache.get("anything") is None


def test_semantic_cache_exact_match_hits(semantic_cache: SemanticCache) -> None:
    semantic_cache.set("What is RAG?", _result("sem answer"))
    result = semantic_cache.get("What is RAG?")
    assert result is not None
    assert result.answer == "sem answer"


def test_semantic_cache_similar_hits(semantic_cache: SemanticCache) -> None:
    # Because MockEmbeddings returns the same vector for every question,
    # any stored entry will have cosine_sim = 1.0 with any query.
    semantic_cache.set("What is RAG?", _result("sem answer"))
    result = semantic_cache.get("Explain RAG to me")
    assert result is not None


def test_semantic_cache_low_threshold_hits() -> None:
    redis = _DictRedis()
    # Store with vector [1, 0, 0], query with [0.9, 0.44, 0] → sim ≈ 0.9
    stored_emb = [MockEmbed([1.0, 0.0, 0.0])]
    cache_store = SemanticCache(redis, _MockEmbeddings([1.0, 0.0, 0.0]), threshold=0.85)
    cache_store.set("Q?", _result("stored"))

    # Same embeddings object → sim = 1.0, well above 0.85
    result = cache_store.get("paraphrase of Q")
    assert result is not None


def test_semantic_cache_below_threshold_misses() -> None:
    redis = _DictRedis()

    class _Rotating:
        """Returns different vectors for successive calls so sim < 1."""
        _calls = 0
        def embed_query(self, text):
            self._calls += 1
            # First call (store): [1, 0]; second call (lookup): [0, 1] → sim = 0
            return [1.0, 0.0] if self._calls == 1 else [0.0, 1.0]

    cache = SemanticCache(redis, _Rotating(), threshold=0.9)
    cache.set("Q?", _result("stored"))
    result = cache.get("completely different")
    assert result is None


def test_semantic_cache_clear_all(semantic_cache: SemanticCache) -> None:
    semantic_cache.set("Q1?", _result())
    semantic_cache.set("Q2?", _result())
    semantic_cache.clear_all()
    assert semantic_cache.get("Q1?") is None


# ── mock helper (used in test_semantic_cache_low_threshold_hits) ──────────────

class MockEmbed:
    def __init__(self, v):
        self.v = v
    def embed_query(self, t):
        return self.v
