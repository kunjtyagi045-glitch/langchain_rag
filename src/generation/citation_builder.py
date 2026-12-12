"""
Citation builder — maps [n] references in LLM output back to source chunks.

Design
  The generation prompt numbers context chunks [1], [2], ...
  The LLM is instructed to use those numbers as inline citations.
  After generation, parse_citation_indices() extracts every [n] from the
  answer text, and build_citations() converts them into Citation objects
  carrying the chunk metadata the frontend needs to render source cards.

  Uncited documents are included in the citations list with is_cited=False
  so the caller can decide whether to show them as "additional sources".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Citation:
    index: int          # 1-based position in the context ([1], [2], ...)
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None
    source_url: str | None
    excerpt: str        # first 300 chars of chunk content
    is_cited: bool      # True if the LLM explicitly referenced this [n]


# ── parsing ───────────────────────────────────────────────────────────────────

def parse_citation_indices(text: str) -> set[int]:
    """Return the set of integer indices referenced as [n] in text."""
    return {int(m) for m in re.findall(r"\[(\d+)\]", text)}


# ── builder ───────────────────────────────────────────────────────────────────

def build_citations(
    source_docs,
    answer: str,
) -> list[Citation]:
    """
    Build a Citation list from retrieved documents and the generated answer.

    Parameters
    ----------
    source_docs:
        The list of LangChain Documents that were passed as context to the LLM.
        Order matters — index 0 → [1], index 1 → [2], etc.
    answer:
        The LLM-generated answer text, possibly containing [n] markers.
    """
    cited_indices = parse_citation_indices(answer)

    citations: list[Citation] = []
    for i, doc in enumerate(source_docs, start=1):
        meta = doc.metadata if hasattr(doc, "metadata") else {}
        citations.append(Citation(
            index=i,
            chunk_id=meta.get("chunk_id", ""),
            doc_id=meta.get("doc_id", ""),
            filename=meta.get("filename", ""),
            page=meta.get("page"),
            source_url=meta.get("source_url"),
            excerpt=doc.page_content[:300],
            is_cited=(i in cited_indices),
        ))

    return citations
