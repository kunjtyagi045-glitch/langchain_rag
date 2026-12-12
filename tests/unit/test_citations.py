"""Unit tests for citation parsing and building — pure logic, no LLM calls."""

from __future__ import annotations

from langchain_core.documents import Document

from src.generation.citation_builder import (
    Citation,
    build_citations,
    parse_citation_indices,
)


# ── parse_citation_indices ────────────────────────────────────────────────────

def test_parse_empty_text_returns_empty() -> None:
    assert parse_citation_indices("") == set()


def test_parse_no_citations_returns_empty() -> None:
    assert parse_citation_indices("This answer has no references.") == set()


def test_parse_single_citation() -> None:
    assert parse_citation_indices("See [1] for details.") == {1}


def test_parse_multiple_citations() -> None:
    assert parse_citation_indices("Based on [1] and [3].") == {1, 3}


def test_parse_repeated_citation_deduplicated() -> None:
    assert parse_citation_indices("[1] says this. As noted in [1].") == {1}


def test_parse_adjacent_citations() -> None:
    assert parse_citation_indices("See [1][2][3].") == {1, 2, 3}


def test_parse_large_index() -> None:
    assert parse_citation_indices("Source [42].") == {42}


def test_parse_ignores_bracketed_non_numbers() -> None:
    assert parse_citation_indices("Use [abc] or [n].") == set()


# ── build_citations ───────────────────────────────────────────────────────────

def _doc(content: str, chunk_id: str = "c1", doc_id: str = "d1", **meta) -> Document:
    return Document(
        page_content=content,
        metadata={
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "filename": "test.pdf",
            "page": 1,
            **meta,
        },
    )


def test_build_citations_empty_docs_returns_empty() -> None:
    assert build_citations([], "some answer") == []


def test_build_citations_indices_are_1_based() -> None:
    docs = [_doc("text A", "c1"), _doc("text B", "c2")]
    citations = build_citations(docs, "answer")
    assert citations[0].index == 1
    assert citations[1].index == 2


def test_build_citations_is_cited_set_correctly() -> None:
    docs = [_doc("chunk A"), _doc("chunk B"), _doc("chunk C")]
    answer = "Answer based on [1] and [3]."
    citations = build_citations(docs, answer)

    assert citations[0].is_cited is True   # [1]
    assert citations[1].is_cited is False  # not cited
    assert citations[2].is_cited is True   # [3]


def test_build_citations_all_uncited_when_no_markers() -> None:
    docs = [_doc("chunk A"), _doc("chunk B")]
    citations = build_citations(docs, "No citations here.")
    assert all(not c.is_cited for c in citations)


def test_build_citations_all_cited() -> None:
    docs = [_doc("A"), _doc("B")]
    citations = build_citations(docs, "[1] says X. [2] confirms Y.")
    assert all(c.is_cited for c in citations)


def test_build_citations_excerpt_max_300_chars() -> None:
    long_content = "word " * 200  # 1000+ chars
    docs = [_doc(long_content)]
    citations = build_citations(docs, "answer")
    assert len(citations[0].excerpt) <= 300


def test_build_citations_metadata_mapped_correctly() -> None:
    doc = Document(
        page_content="content",
        metadata={
            "chunk_id": "ch-abc",
            "doc_id": "doc-xyz",
            "filename": "report.pdf",
            "page": 5,
            "source_url": "https://example.com",
        },
    )
    citation = build_citations([doc], "[1]")[0]
    assert citation.chunk_id == "ch-abc"
    assert citation.doc_id == "doc-xyz"
    assert citation.filename == "report.pdf"
    assert citation.page == 5
    assert citation.source_url == "https://example.com"


def test_build_citations_missing_metadata_uses_defaults() -> None:
    doc = Document(page_content="bare content", metadata={})
    citation = build_citations([doc], "")[0]
    assert citation.chunk_id == ""
    assert citation.doc_id == ""
    assert citation.filename == ""
    assert citation.page is None
    assert citation.source_url is None
