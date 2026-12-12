"""
Text preprocessing applied to every LangChain Document after loading.

All functions are pure and stateless — no DB calls, no I/O.
They are tested independently in tests/unit/test_preprocessing.py.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

from langchain_core.documents import Document


def normalize_unicode(text: str) -> str:
    """
    NFKC normalisation resolves compatibility characters:
    ligatures (ﬁ → fi), full-width letters, superscripts, etc.
    """
    return unicodedata.normalize("NFKC", text)


def clean_whitespace(text: str) -> str:
    """Remove null bytes, normalise line endings, collapse whitespace runs."""
    text = text.replace("\x00", "")          # null bytes
    text = re.sub(r"\r\n|\r", "\n", text)    # Windows / old-Mac line endings
    text = re.sub(r"[ \t]+", " ", text)      # collapse horizontal whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)   # collapse excessive blank lines
    return text.strip()


def preprocess_text(text: str) -> str:
    """Apply the full text cleaning pipeline to a single string."""
    return clean_whitespace(normalize_unicode(text))


def preprocess_documents(docs: list[Document]) -> list[Document]:
    """
    Clean every Document's page_content and drop pages that are empty after
    cleaning.  Metadata is preserved unchanged.
    """
    cleaned: list[Document] = []
    for doc in docs:
        text = preprocess_text(doc.page_content)
        if text:
            cleaned.append(Document(page_content=text, metadata=doc.metadata))
    return cleaned


def compute_content_hash(docs: list[Document]) -> str:
    """
    Deterministic SHA-256 over the full text corpus of a document.

    Joining with double newlines mirrors how context is typically assembled,
    making the hash stable across re-ingestions of the same content.
    """
    combined = "\n\n".join(d.page_content for d in docs)
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def detect_scanned_pdf(docs: list[Document]) -> bool:
    """
    Heuristic: if average text per page is fewer than 50 characters the PDF
    likely contains only images and needs OCR (not supported in Phase 2).
    Returns True to signal a warning — the document is still stored.
    """
    if not docs:
        return False
    avg = sum(len(d.page_content) for d in docs) / len(docs)
    return avg < 50
