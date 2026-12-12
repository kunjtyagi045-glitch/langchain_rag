"""
Unit tests for chunking — no model download, uses a word-count mock tokenizer.
"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src.core.settings import ChunkingConfig
from src.chunking.splitter_factory import (
    ChunkingResult,
    _enrich_metadata,
    _make_chunk_id,
    chunk_documents,
)


# ── mock tokenizer ────────────────────────────────────────────────────────────

class MockTokenizer:
    """Word-count tokenizer — no HuggingFace download needed."""

    def encode(self, text: str, **kwargs) -> list[str]:
        return text.split()


MOCK_TOK = MockTokenizer()
_LONG_TEXT = " ".join([f"word{i}" for i in range(400)])  # 400 "tokens"


# ── config factory ────────────────────────────────────────────────────────────

def _cfg(strategy: str = "recursive", size: int = 50, overlap: int = 5) -> ChunkingConfig:
    return ChunkingConfig(strategy=strategy, chunk_size_tokens=size, overlap_tokens=overlap)


# ── chunk ID ──────────────────────────────────────────────────────────────────

def test_chunk_id_is_deterministic() -> None:
    cid1 = _make_chunk_id("doc1", 0, "hello world")
    cid2 = _make_chunk_id("doc1", 0, "hello world")
    assert cid1 == cid2


def test_chunk_id_is_twenty_hex_chars() -> None:
    assert len(_make_chunk_id("doc1", 0, "text")) == 20


def test_chunk_id_differs_on_different_index() -> None:
    assert _make_chunk_id("doc1", 0, "text") != _make_chunk_id("doc1", 1, "text")


def test_chunk_id_differs_on_different_doc() -> None:
    assert _make_chunk_id("doc1", 0, "text") != _make_chunk_id("doc2", 0, "text")


# ── metadata enrichment ───────────────────────────────────────────────────────

def test_enrich_metadata_adds_required_fields() -> None:
    chunk = Document(page_content="hello", metadata={"page": 2})
    enriched = _enrich_metadata(
        chunk,
        chunk_id="abc123",
        doc_id="doc1",
        chunk_index=0,
        total_chunks=5,
        source_type="txt",
        filename="test.txt",
        source_url=None,
        strategy="recursive",
        chunk_size_tokens=200,
        overlap_tokens=30,
    )
    assert enriched.metadata["chunk_id"] == "abc123"
    assert enriched.metadata["doc_id"] == "doc1"
    assert enriched.metadata["chunk_index"] == 0
    assert enriched.metadata["total_chunks"] == 5
    assert enriched.metadata["strategy"] == "recursive"


def test_enrich_metadata_preserves_original_metadata() -> None:
    chunk = Document(page_content="text", metadata={"page": 2, "source": "file.pdf"})
    enriched = _enrich_metadata(
        chunk,
        chunk_id="x",
        doc_id="d",
        chunk_index=0,
        total_chunks=1,
        source_type="pdf",
        filename="file.pdf",
        source_url=None,
        strategy="recursive",
        chunk_size_tokens=200,
        overlap_tokens=30,
    )
    assert enriched.metadata["page"] == 2
    assert enriched.metadata["source"] == "file.pdf"


def test_enrich_metadata_adds_source_url() -> None:
    chunk = Document(page_content="text", metadata={})
    enriched = _enrich_metadata(
        chunk,
        chunk_id="x",
        doc_id="d",
        chunk_index=0,
        total_chunks=1,
        source_type="url",
        filename="page",
        source_url="https://example.com",
        strategy="recursive",
        chunk_size_tokens=200,
        overlap_tokens=30,
    )
    assert enriched.metadata["source_url"] == "https://example.com"


def test_enrich_metadata_no_source_url_key_when_none() -> None:
    chunk = Document(page_content="text", metadata={})
    enriched = _enrich_metadata(
        chunk,
        chunk_id="x",
        doc_id="d",
        chunk_index=0,
        total_chunks=1,
        source_type="txt",
        filename="file.txt",
        source_url=None,
        strategy="recursive",
        chunk_size_tokens=200,
        overlap_tokens=30,
    )
    assert "source_url" not in enriched.metadata


# ── chunk_documents ───────────────────────────────────────────────────────────

def _run(strategy: str, size: int = 50, overlap: int = 5) -> ChunkingResult:
    docs = [Document(page_content=_LONG_TEXT, metadata={"page": 0})]
    return chunk_documents(
        docs,
        doc_id="doc1",
        source_type="txt",
        filename="test.txt",
        chunking_config=_cfg(strategy, size, overlap),
        embedding_model_name="mock",
        tokenizer=MOCK_TOK,
    )


def test_recursive_chunking_produces_multiple_chunks() -> None:
    result = _run("recursive")
    assert result.total_chunks > 1
    assert result.strategy == "recursive"


def test_fixed_chunking_produces_multiple_chunks() -> None:
    result = _run("fixed")
    assert result.total_chunks > 1
    assert result.strategy == "fixed"


def test_all_chunks_have_required_metadata() -> None:
    result = _run("recursive")
    for chunk in result.chunks:
        assert "chunk_id" in chunk.metadata
        assert "doc_id" in chunk.metadata
        assert "chunk_index" in chunk.metadata
        assert "total_chunks" in chunk.metadata
        assert chunk.metadata["doc_id"] == "doc1"


def test_chunk_ids_are_unique_within_document() -> None:
    result = _run("recursive")
    ids = [c.metadata["chunk_id"] for c in result.chunks]
    assert len(ids) == len(set(ids))


def test_chunk_indices_are_sequential() -> None:
    result = _run("recursive")
    indices = [c.metadata["chunk_index"] for c in result.chunks]
    assert indices == list(range(len(indices)))


def test_total_chunks_matches_len() -> None:
    result = _run("recursive")
    assert result.total_chunks == len(result.chunks)


def test_empty_input_returns_empty_result() -> None:
    result = chunk_documents(
        [],
        doc_id="doc1",
        source_type="txt",
        filename="test.txt",
        chunking_config=_cfg(),
        embedding_model_name="mock",
        tokenizer=MOCK_TOK,
    )
    assert result.total_chunks == 0
    assert result.chunks == []


def test_overlap_produces_at_least_as_many_chunks() -> None:
    """With overlap the splitter may produce more or equal chunks vs. no overlap."""
    result_overlap = _run("recursive", size=50, overlap=10)
    result_no_overlap = _run("recursive", size=50, overlap=0)
    assert result_overlap.total_chunks >= result_no_overlap.total_chunks


def test_smaller_chunk_size_produces_more_chunks() -> None:
    result_small = _run("recursive", size=30)
    result_large = _run("recursive", size=100)
    assert result_small.total_chunks > result_large.total_chunks


def test_original_text_content_preserved() -> None:
    """Every word in the original text must appear in at least one chunk."""
    words = set(_LONG_TEXT.split())
    result = _run("recursive")
    chunk_text = " ".join(c.page_content for c in result.chunks)
    chunk_words = set(chunk_text.split())
    # With overlap some words appear multiple times — set covers all
    assert words.issubset(chunk_words)
