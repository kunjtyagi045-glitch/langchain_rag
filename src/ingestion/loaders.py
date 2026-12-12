"""
LangChain document loader factory.

Each loader function wraps a LangChain community integration.  Imports are
deferred to the function body so a missing optional dependency (e.g. pypdf)
only raises when that specific loader is called, not at import time.

URL content is NOT loaded here — the IngestionService fetches and validates
URLs first, then calls load_from_web_content() with the already-fetched bytes.
This two-step approach prevents the loader from issuing an unvalidated second
HTTP request behind the SSRF guard.
"""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

from langchain_core.documents import Document


# ── File loaders ──────────────────────────────────────────────────────────────

def load_pdf(path: Path) -> list[Document]:
    """
    PyPDFLoader returns one Document per page, with metadata["page"] = int.
    This granularity is preserved for per-page citations.
    """
    from langchain_community.document_loaders import PyPDFLoader  # type: ignore[import-untyped]

    loader = PyPDFLoader(str(path))
    return loader.load()


def load_docx(path: Path) -> list[Document]:
    """Docx2txtLoader returns the entire document as a single Document."""
    from langchain_community.document_loaders import Docx2txtLoader  # type: ignore[import-untyped]

    loader = Docx2txtLoader(str(path))
    return loader.load()


def load_csv(path: Path) -> list[Document]:
    """CSVLoader returns one Document per data row by default."""
    from langchain_community.document_loaders import CSVLoader  # type: ignore[import-untyped]

    loader = CSVLoader(file_path=str(path), encoding="utf-8")
    return loader.load()


def load_text(path: Path) -> list[Document]:
    """TextLoader returns the entire file as a single Document."""
    from langchain_community.document_loaders import TextLoader  # type: ignore[import-untyped]

    loader = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True)
    return loader.load()


_LOADER_MAP: dict[str, object] = {
    "pdf": load_pdf,
    "docx": load_docx,
    "csv": load_csv,
    "txt": load_text,
}


def load_document(path: Path, source_type: str) -> list[Document]:
    """Dispatch to the right LangChain loader based on source_type."""
    fn = _LOADER_MAP.get(source_type)
    if fn is None:
        raise ValueError(f"No loader registered for source_type='{source_type}'")
    return fn(path)  # type: ignore[call-arg]


# ── Web content loader ────────────────────────────────────────────────────────

class _HTMLTextExtractor(HTMLParser):
    """
    Minimal HTML → plain-text extractor using the stdlib html.parser.
    Skips script/style/nav/header/footer tags and their subtrees.
    No external dependencies required.
    """

    _SKIP_TAGS: frozenset[str] = frozenset(
        {"script", "style", "nav", "header", "footer", "aside", "noscript", "form"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth: int = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            stripped = data.strip()
            if stripped:
                self._parts.append(stripped)

    def get_text(self) -> str:
        return "\n".join(self._parts)


def load_from_web_content(content: bytes, url: str, content_type: str) -> list[Document]:
    """
    Convert already-fetched web bytes into LangChain Documents.
    HTML is stripped to plain text; other content types are decoded as-is.
    """
    if "html" in content_type.lower():
        extractor = _HTMLTextExtractor()
        try:
            extractor.feed(content.decode("utf-8", errors="replace"))
        except Exception:
            pass
        text = extractor.get_text()
    else:
        text = content.decode("utf-8", errors="replace")

    return [
        Document(
            page_content=text,
            metadata={"source": url, "source_type": "url"},
        )
    ]
