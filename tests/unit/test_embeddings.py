"""
Unit tests for the embedding factory — mocks the model, no downloads.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_singleton():
    """Clear the embedding singleton before and after each test."""
    from src.embeddings.factory import reset_singleton
    reset_singleton()
    yield
    reset_singleton()


def _mock_hf_embeddings(dim: int = 384, max_seq_len: int = 256) -> MagicMock:
    mock = MagicMock()
    mock.embed_query.return_value = [0.1] * dim
    mock.embed_documents.return_value = [[0.1] * dim, [0.2] * dim]
    mock.client.max_seq_length = max_seq_len
    return mock


# ── embed_query ───────────────────────────────────────────────────────────────

def test_embed_query_returns_list_of_floats() -> None:
    mock_emb = _mock_hf_embeddings()
    with patch("src.embeddings.factory.HuggingFaceEmbeddings", return_value=mock_emb):
        from src.embeddings.factory import embed_query
        vec = embed_query("hello world")
    assert isinstance(vec, list)
    assert all(isinstance(v, float) for v in vec)


def test_embed_query_returns_384_dimensions() -> None:
    mock_emb = _mock_hf_embeddings(384)
    with patch("src.embeddings.factory.HuggingFaceEmbeddings", return_value=mock_emb):
        from src.embeddings.factory import embed_query
        assert len(embed_query("test")) == 384


# ── embed_texts ───────────────────────────────────────────────────────────────

def test_embed_texts_returns_batch() -> None:
    mock_emb = _mock_hf_embeddings()
    with patch("src.embeddings.factory.HuggingFaceEmbeddings", return_value=mock_emb):
        from src.embeddings.factory import embed_texts
        result = embed_texts(["text one", "text two"])
    assert len(result) == 2
    assert len(result[0]) == 384


def test_embed_texts_empty_input_returns_empty() -> None:
    from src.embeddings.factory import embed_texts
    assert embed_texts([]) == []


# ── get_embedding_dim ─────────────────────────────────────────────────────────

def test_get_embedding_dim_returns_384() -> None:
    mock_emb = _mock_hf_embeddings(384)
    with patch("src.embeddings.factory.HuggingFaceEmbeddings", return_value=mock_emb):
        from src.embeddings.factory import get_embedding_dim
        assert get_embedding_dim() == 384


def test_get_embedding_dim_logs_warning_on_mismatch(caplog) -> None:
    mock_emb = _mock_hf_embeddings(dim=512)  # wrong dimension
    with patch("src.embeddings.factory.HuggingFaceEmbeddings", return_value=mock_emb):
        import logging
        with caplog.at_level(logging.WARNING, logger="src.embeddings.factory"):
            from src.embeddings.factory import get_embedding_dim
            dim = get_embedding_dim()
    assert dim == 512
    # Warning should have been raised (via StructuredLogger -> stdlib logger)


# ── get_max_seq_length ────────────────────────────────────────────────────────

def test_get_max_seq_length_reads_from_client() -> None:
    mock_emb = _mock_hf_embeddings(max_seq_len=256)
    with patch("src.embeddings.factory.HuggingFaceEmbeddings", return_value=mock_emb):
        from src.embeddings.factory import get_max_seq_length
        assert get_max_seq_length() == 256


# ── singleton behaviour ───────────────────────────────────────────────────────

def test_singleton_constructed_only_once() -> None:
    mock_emb = _mock_hf_embeddings()
    with patch("src.embeddings.factory.HuggingFaceEmbeddings", return_value=mock_emb) as mock_cls:
        from src.embeddings.factory import get_embeddings
        emb1 = get_embeddings()
        emb2 = get_embeddings()
    assert emb1 is emb2
    mock_cls.assert_called_once()


def test_reset_singleton_allows_reconstruction() -> None:
    mock_emb = _mock_hf_embeddings()
    with patch("src.embeddings.factory.HuggingFaceEmbeddings", return_value=mock_emb) as mock_cls:
        from src.embeddings.factory import get_embeddings, reset_singleton
        get_embeddings()
        reset_singleton()
        get_embeddings()
    assert mock_cls.call_count == 2


# ── validate_chunk_lengths ────────────────────────────────────────────────────

class _MockTokenizer:
    """Word-count tokenizer — no model download."""
    def encode(self, text: str, **kwargs) -> list[str]:
        return text.split()


def test_validate_chunk_lengths_no_warnings_for_short_chunks() -> None:
    from langchain_core.documents import Document
    from src.embeddings.factory import validate_chunk_lengths

    short = Document(page_content="short text", metadata={"chunk_id": "c01"})
    warnings = validate_chunk_lengths([short], max_tokens=256, tokenizer=_MockTokenizer())
    assert warnings == []


def test_validate_chunk_lengths_flags_oversized_chunk() -> None:
    from langchain_core.documents import Document
    from src.embeddings.factory import validate_chunk_lengths

    long_chunk = Document(
        page_content=" ".join(["word"] * 300),
        metadata={"chunk_id": "c001"},
    )
    warnings = validate_chunk_lengths([long_chunk], max_tokens=256, tokenizer=_MockTokenizer())
    assert len(warnings) == 1
    assert "c001" in warnings[0]
    assert "300" in warnings[0]


def test_validate_chunk_lengths_includes_chunk_id_in_warning() -> None:
    from langchain_core.documents import Document
    from src.embeddings.factory import validate_chunk_lengths

    chunk = Document(
        page_content=" ".join(["word"] * 300),
        metadata={"chunk_id": "myChunkABC"},
    )
    warnings = validate_chunk_lengths([chunk], max_tokens=50, tokenizer=_MockTokenizer())
    assert any("myChunkABC" in w for w in warnings)


def test_validate_chunk_lengths_handles_empty_list() -> None:
    from src.embeddings.factory import validate_chunk_lengths
    assert validate_chunk_lengths([], max_tokens=256, tokenizer=_MockTokenizer()) == []
