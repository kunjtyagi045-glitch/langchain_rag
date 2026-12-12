"""Unit tests for text preprocessing — pure functions, no I/O."""

from __future__ import annotations

from langchain_core.documents import Document

from src.ingestion.preprocessing import (
    clean_whitespace,
    compute_content_hash,
    detect_scanned_pdf,
    normalize_unicode,
    preprocess_documents,
    preprocess_text,
)


def test_unicode_normalization_ligature() -> None:
    # ﬁ is a ligature (U+FB01) → should become "fi"
    assert normalize_unicode("ﬁle") == "file"


def test_unicode_normalization_fullwidth() -> None:
    assert normalize_unicode("ｈｅｌｌｏ") == "hello"


def test_clean_whitespace_removes_null_bytes() -> None:
    assert "\x00" not in clean_whitespace("hel\x00lo")


def test_clean_whitespace_collapses_spaces() -> None:
    result = clean_whitespace("hello   world")
    assert result == "hello world"


def test_clean_whitespace_collapses_blank_lines() -> None:
    result = clean_whitespace("line1\n\n\n\n\nline2")
    assert result == "line1\n\nline2"


def test_clean_whitespace_normalizes_crlf() -> None:
    result = clean_whitespace("line1\r\nline2\rline3")
    assert "\r" not in result
    assert "line1" in result and "line2" in result


def test_preprocess_text_strips_and_normalizes() -> None:
    result = preprocess_text("  ﬁle  \x00  hello   world  ")
    assert result == "file hello world"


def test_preprocess_documents_drops_empty() -> None:
    docs = [
        Document(page_content="  \x00  ", metadata={"page": 0}),
        Document(page_content="Hello world", metadata={"page": 1}),
    ]
    result = preprocess_documents(docs)
    assert len(result) == 1
    assert result[0].page_content == "Hello world"


def test_preprocess_documents_preserves_metadata() -> None:
    docs = [Document(page_content="text", metadata={"source": "test.pdf", "page": 3})]
    result = preprocess_documents(docs)
    assert result[0].metadata["page"] == 3
    assert result[0].metadata["source"] == "test.pdf"


def test_preprocess_documents_empty_input() -> None:
    assert preprocess_documents([]) == []


def test_compute_content_hash_deterministic() -> None:
    docs = [Document(page_content="hello"), Document(page_content="world")]
    h1 = compute_content_hash(docs)
    h2 = compute_content_hash(docs)
    assert h1 == h2
    assert len(h1) == 64  # SHA-256 hex


def test_compute_content_hash_differs_for_different_content() -> None:
    a = compute_content_hash([Document(page_content="hello")])
    b = compute_content_hash([Document(page_content="world")])
    assert a != b


def test_detect_scanned_pdf_true_for_sparse_text() -> None:
    # Average < 50 chars → flagged as scanned
    docs = [Document(page_content="OK", metadata={"page": i}) for i in range(5)]
    assert detect_scanned_pdf(docs) is True


def test_detect_scanned_pdf_false_for_rich_text() -> None:
    text = "A" * 200
    docs = [Document(page_content=text, metadata={"page": i}) for i in range(3)]
    assert detect_scanned_pdf(docs) is False


def test_detect_scanned_pdf_false_for_empty_list() -> None:
    assert detect_scanned_pdf([]) is False
