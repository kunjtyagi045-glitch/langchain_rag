"""
Unit tests for the ChromaDB vector store manager.

Uses chromadb.EphemeralClient (in-memory, no disk I/O) and a deterministic
mock embedding function so tests run fast and are fully offline.
"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src.vectorstore.chroma_store import (
    ChromaStoreManager,
    collection_name_for,
    reset_store_manager,
)
from src.core.settings import ChunkingConfig


# ── mock embedding ────────────────────────────────────────────────────────────

class _MockEmbeddings:
    """
    Deterministic 384-d embeddings based on text hash.
    Not semantically meaningful but fast and reproducible.
    """
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @staticmethod
    def _vec(text: str) -> list[float]:
        seed = abs(hash(text)) % 1000
        return [float(seed) / 1000.0] + [0.0] * 383


MOCK_EMB = _MockEmbeddings()


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def ephemeral_manager(tmp_path):
    """
    ChromaStoreManager backed by an isolated PersistentClient.

    chromadb.EphemeralClient() in 1.5.x reuses an underlying in-memory
    store across calls within the same process, so state bleeds between
    tests.  Using PersistentClient with pytest's tmp_path (a unique
    directory per test) guarantees full isolation without hitting disk
    meaningfully (OS buffers the writes in RAM for such short-lived paths).
    """
    import chromadb
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    mgr = ChromaStoreManager(client=client)
    yield mgr
    reset_store_manager()


def _make_chunks(doc_id: str, n: int = 3) -> list[Document]:
    return [
        Document(
            page_content=f"This is chunk {i} of document {doc_id}.",
            metadata={
                "chunk_id": f"{doc_id}-chunk-{i:04d}",
                "doc_id": doc_id,
                "chunk_index": i,
                "total_chunks": n,
                "source_type": "txt",
                "filename": "test.txt",
                "strategy": "recursive",
                "chunk_size_tokens": 200,
                "overlap_tokens": 30,
            },
        )
        for i in range(n)
    ]


COL = "test-collection"


# ── collection naming ─────────────────────────────────────────────────────────

def test_collection_name_for_contains_strategy() -> None:
    cfg = ChunkingConfig(strategy="recursive", chunk_size_tokens=200, overlap_tokens=30)
    name = collection_name_for(cfg, "sentence-transformers/all-MiniLM-L6-v2")
    assert "recursive" in name


def test_collection_name_for_contains_chunk_size() -> None:
    cfg = ChunkingConfig(strategy="fixed", chunk_size_tokens=256, overlap_tokens=10)
    name = collection_name_for(cfg, "sentence-transformers/all-MiniLM-L6-v2")
    assert "256" in name


def test_collection_name_safe_chars() -> None:
    """ChromaDB names must match ^[a-zA-Z0-9_-]{3,63}$."""
    import re
    cfg = ChunkingConfig()
    name = collection_name_for(cfg, "sentence-transformers/all-MiniLM-L6-v2")
    assert re.match(r"^[a-zA-Z0-9_-]{3,63}$", name), f"Invalid collection name: {name!r}"


def test_collection_name_max_length() -> None:
    cfg = ChunkingConfig()
    name = collection_name_for(cfg, "sentence-transformers/all-MiniLM-L6-v2")
    assert len(name) <= 63


# ── add and retrieve ──────────────────────────────────────────────────────────

def test_add_chunks_returns_count(ephemeral_manager) -> None:
    chunks = _make_chunks("doc1")
    added = ephemeral_manager.add_chunks(chunks, COL, embedding_function=MOCK_EMB)
    assert added == len(chunks)


def test_add_empty_chunks_returns_zero(ephemeral_manager) -> None:
    assert ephemeral_manager.add_chunks([], COL, embedding_function=MOCK_EMB) == 0


def test_get_chunk_count_after_add(ephemeral_manager) -> None:
    chunks = _make_chunks("doc1", n=5)
    ephemeral_manager.add_chunks(chunks, COL, embedding_function=MOCK_EMB)
    assert ephemeral_manager.get_chunk_count(COL) == 5


def test_similarity_search_returns_documents(ephemeral_manager) -> None:
    chunks = _make_chunks("doc1", n=4)
    ephemeral_manager.add_chunks(chunks, COL, embedding_function=MOCK_EMB)
    results = ephemeral_manager.similarity_search_with_score(
        "chunk of document", COL, k=2, embedding_function=MOCK_EMB
    )
    assert len(results) == 2
    assert all(isinstance(doc, Document) for doc, _ in results)
    assert all(isinstance(score, float) for _, score in results)


def test_similarity_search_respects_k(ephemeral_manager) -> None:
    chunks = _make_chunks("doc1", n=10)
    ephemeral_manager.add_chunks(chunks, COL, embedding_function=MOCK_EMB)
    results = ephemeral_manager.similarity_search_with_score(
        "text", COL, k=3, embedding_function=MOCK_EMB
    )
    assert len(results) == 3


# ── delete by doc_id ──────────────────────────────────────────────────────────

def test_delete_by_doc_id_removes_all_chunks(ephemeral_manager) -> None:
    chunks = _make_chunks("docA", n=4) + _make_chunks("docB", n=3)
    ephemeral_manager.add_chunks(chunks, COL, embedding_function=MOCK_EMB)

    deleted = ephemeral_manager.delete_by_doc_id("docA", COL)
    assert deleted == 4
    assert ephemeral_manager.get_chunk_count(COL) == 3


def test_delete_by_doc_id_nonexistent_returns_zero(ephemeral_manager) -> None:
    chunks = _make_chunks("docA", n=2)
    ephemeral_manager.add_chunks(chunks, COL, embedding_function=MOCK_EMB)
    assert ephemeral_manager.delete_by_doc_id("ghost", COL) == 0


def test_delete_does_not_affect_other_docs(ephemeral_manager) -> None:
    ephemeral_manager.add_chunks(_make_chunks("docA", n=3), COL, embedding_function=MOCK_EMB)
    ephemeral_manager.add_chunks(_make_chunks("docB", n=2), COL, embedding_function=MOCK_EMB)

    ephemeral_manager.delete_by_doc_id("docA", COL)

    # docB's chunks should still be there
    results = ephemeral_manager.similarity_search_with_score(
        "chunk", COL, k=10, embedding_function=MOCK_EMB
    )
    remaining_doc_ids = {r[0].metadata["doc_id"] for r in results}
    assert remaining_doc_ids == {"docB"}


# ── collection existence ──────────────────────────────────────────────────────

def test_collection_exists_after_add(ephemeral_manager) -> None:
    chunks = _make_chunks("doc1", n=1)
    ephemeral_manager.add_chunks(chunks, COL, embedding_function=MOCK_EMB)
    assert ephemeral_manager.collection_exists(COL)


def test_collection_not_exists_before_any_add(ephemeral_manager) -> None:
    assert not ephemeral_manager.collection_exists("never-created")
