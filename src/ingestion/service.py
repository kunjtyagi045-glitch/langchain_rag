"""
Ingestion orchestrator — coordinates validation, loading, preprocessing,
deduplication, and persistence for both file and URL sources.

Design decisions:
- Synchronous LangChain loaders are run via asyncio.to_thread() so they
  do not block the event loop.
- A job record is created before any work starts so the caller always
  gets a job ID to poll, even if ingestion fails mid-way.
- The raw file is saved to data/raw/{doc_id}/{filename} and the path is
  stored in SQLite.  Downstream phases re-load from that path rather than
  serialising LangChain Documents into the DB.
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

import httpx
from sqlalchemy.orm import Session

from src.core.errors import (
    DuplicateDocumentError,
    FileTooLargeError,
    ServiceUnavailableError,
    ValidationError,
)
from src.core.settings import Settings
from src.database.models import Document, IngestionJob
from src.database.repository import DocumentRepository, JobRepository
from src.ingestion.loaders import load_document, load_from_web_content
from src.ingestion.preprocessing import (
    compute_content_hash,
    detect_scanned_pdf,
    preprocess_documents,
)
from src.observability.logging import get_logger
from src.observability.metrics import inc_documents
from src.security.upload import validate_url_ssrf

logger = get_logger(__name__)

_RAW_DIR = Path("data/raw")


def _url_to_filename(url: str) -> str:
    """Derive a short, safe filename from a URL for display purposes."""
    from urllib.parse import urlparse

    parsed = urlparse(url)
    hostname = parsed.hostname or "unknown"
    path_part = parsed.path.rstrip("/").rsplit("/", 1)[-1] or "index"
    name = f"{hostname}_{path_part}"[:200]
    # Strip characters unsafe for filenames
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)
    return safe or "webpage"


class IngestionService:
    def __init__(self, db: Session, settings: Settings) -> None:
        self._db = db
        self._settings = settings
        self._doc_repo = DocumentRepository(db)
        self._job_repo = JobRepository(db)
        _RAW_DIR.mkdir(parents=True, exist_ok=True)

    # ── File ingestion ─────────────────────────────────────────────────────────

    async def ingest_file(
        self,
        content: bytes,
        filename: str,
        source_type: str,
        allowed_roles: str = "*",
    ) -> tuple[Document, IngestionJob]:
        """
        Persist a raw file, extract text via LangChain, deduplicate, store metadata.
        Returns the new Document and the completed IngestionJob.
        """
        job = self._job_repo.create(source_type=source_type, original_name=filename)
        doc_id = str(uuid.uuid4())

        try:
            # Save raw file synchronously from async context
            doc_dir = _RAW_DIR / doc_id
            doc_dir.mkdir(parents=True, exist_ok=True)
            file_path = doc_dir / filename
            await asyncio.to_thread(file_path.write_bytes, content)

            # Load via LangChain (blocking I/O → thread)
            lc_docs = await asyncio.to_thread(load_document, file_path, source_type)
            lc_docs = preprocess_documents(lc_docs)

            if not lc_docs:
                raise ValidationError("Document contains no readable text after extraction")

            content_hash = compute_content_hash(lc_docs)
            self._check_duplicate(content_hash)

            is_scanned = source_type == "pdf" and detect_scanned_pdf(lc_docs)
            if is_scanned:
                logger.warning(
                    "Possible scanned PDF — text layer is very sparse",
                    filename=filename,
                    page_count=len(lc_docs),
                )

            doc = self._doc_repo.create(
                id=doc_id,
                filename=filename,
                source_type=source_type,
                content_hash=content_hash,
                raw_path=str(file_path),
                page_count=len(lc_docs),
                is_scanned_pdf=is_scanned,
                allowed_roles=allowed_roles,
            )
            self._job_repo.complete(job.id, doc.id)
            inc_documents()

            logger.info(
                "File ingested",
                doc_id=doc.id,
                filename=filename,
                pages=len(lc_docs),
                hash=content_hash[:12],
            )
            return doc, job

        except Exception as exc:
            self._job_repo.fail(job.id, str(exc))
            # Clean up the raw dir on failure (best-effort)
            try:
                import shutil
                shutil.rmtree(doc_dir, ignore_errors=True)
            except Exception:
                pass
            raise

    # ── URL ingestion ──────────────────────────────────────────────────────────

    async def ingest_url(self, url: str) -> tuple[Document, IngestionJob]:
        """
        SSRF-guard a URL, fetch its content, convert to LangChain Documents,
        deduplicate, and store metadata.
        """
        job = self._job_repo.create(source_type="url", original_name=url)

        try:
            content_bytes, final_url, content_type = await self._safe_fetch(url)

            lc_docs = load_from_web_content(content_bytes, final_url, content_type)
            lc_docs = preprocess_documents(lc_docs)

            if not lc_docs:
                raise ValidationError("URL returned no readable text content")

            content_hash = compute_content_hash(lc_docs)
            self._check_duplicate(content_hash)

            doc = self._doc_repo.create(
                id=str(uuid.uuid4()),
                filename=_url_to_filename(final_url),
                source_type="url",
                source_url=final_url,
                content_hash=content_hash,
                page_count=len(lc_docs),
            )
            self._job_repo.complete(job.id, doc.id)
            inc_documents()

            logger.info("URL ingested", doc_id=doc.id, url=final_url)
            return doc, job

        except Exception as exc:
            self._job_repo.fail(job.id, str(exc))
            raise

    # ── Deletion ───────────────────────────────────────────────────────────────

    def delete_document(self, doc_id: str) -> None:
        """Remove document record and its raw file from disk (if any)."""
        doc = self._doc_repo.find_by_id(doc_id)
        if doc is None:
            from src.core.errors import NotFoundError
            raise NotFoundError("Document", doc_id)

        # Remove raw file
        if doc.raw_path:
            try:
                import shutil
                raw_dir = Path(doc.raw_path).parent
                shutil.rmtree(raw_dir, ignore_errors=True)
            except Exception:
                pass

        # Remove vectors from ChromaDB so deleted docs never appear in citations
        try:
            from src.vectorstore.chroma_store import get_store_manager
            from src.vectorstore.chroma_store import collection_name_for
            col_name = collection_name_for(self._settings.chunking, self._settings.embedding.model)
            get_store_manager().delete_by_doc_id(doc_id, col_name)
        except Exception:
            pass

        self._doc_repo.delete(doc)
        logger.info("Document deleted", doc_id=doc_id)

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _check_duplicate(self, content_hash: str) -> None:
        existing = self._doc_repo.find_by_hash(content_hash)
        if existing:
            raise DuplicateDocumentError(content_hash)

    async def _safe_fetch(self, url: str) -> tuple[bytes, str, str]:
        """Validate URL via SSRF guard and fetch with size/timeout limits."""
        await validate_url_ssrf(url)

        max_bytes = 10 * 1024 * 1024  # 10 MB

        try:
            async with httpx.AsyncClient(
                follow_redirects=True,
                max_redirects=3,
                timeout=httpx.Timeout(10.0),
                headers={"User-Agent": "Advanced-RAG-Indexer/1.0"},
            ) as client:
                resp = await client.get(url)
                resp.raise_for_status()

            final_url = str(resp.url)

            # Re-validate the final URL after redirect resolution
            await validate_url_ssrf(final_url)

            content_bytes = resp.content
            if len(content_bytes) > max_bytes:
                raise FileTooLargeError(10)

            content_type = resp.headers.get("content-type", "text/plain")
            return content_bytes, final_url, content_type

        except (FileTooLargeError, DuplicateDocumentError, ValidationError):
            raise
        except httpx.HTTPStatusError as exc:
            raise ServiceUnavailableError(f"URL {url} — HTTP {exc.response.status_code}")
        except httpx.RequestError as exc:
            raise ServiceUnavailableError(f"URL fetch failed: {exc}")
