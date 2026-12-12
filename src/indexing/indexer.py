"""
Indexing service — full pipeline from stored file to searchable vectors.

Flow:
  1. Load document record from SQLite
  2. Re-load raw file from disk via LangChain loader (or re-fetch URL)
  3. Preprocess (unicode, whitespace, empty-doc filter)
  4. Chunk (Phase 3 — three strategies, deterministic chunk IDs)
  5. Add chunks to ChromaDB (Phase 4)
  6. Update SQLite: is_indexed=True, chunk_count, job status

Blocking LangChain loaders run in asyncio.to_thread() to avoid blocking
the event loop.  BackgroundTasks (called from the API layer) provide the
scheduling; this service has no knowledge of HTTP.
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

from sqlalchemy.orm import Session

from src.core.errors import NotFoundError, ServiceUnavailableError
from src.core.settings import get_settings
from src.database.models import Document, IngestionJob
from src.database.repository import DocumentRepository, JobRepository
from src.ingestion.loaders import load_document
from src.ingestion.preprocessing import preprocess_documents
from src.observability.logging import get_logger

logger = get_logger(__name__)


class IndexingService:
    """Chunk and vectorise documents already stored in SQLite."""

    def __init__(
        self,
        db: Session,
        chroma_client=None,  # None → use production PersistentClient
    ) -> None:
        self._db = db
        self._doc_repo = DocumentRepository(db)
        self._job_repo = JobRepository(db)
        self._chroma_client = chroma_client

    # ── helpers ───────────────────────────────────────────────────────────────

    def _get_store_manager(self):
        from src.vectorstore.chroma_store import ChromaStoreManager
        return ChromaStoreManager(client=self._chroma_client)

    def _collection_name(self) -> str:
        from src.vectorstore.chroma_store import collection_name_for
        cfg = get_settings()
        return collection_name_for(cfg.chunking, cfg.embedding.model)

    # ── public API ────────────────────────────────────────────────────────────

    async def index_document(self, doc_id: str) -> None:
        """
        Run the full chunk → embed → store pipeline for one document.

        Creates a new IngestionJob for this indexing run.
        Updates is_indexed and chunk_count on the Document record.
        """
        doc: Document | None = self._doc_repo.find_by_id(doc_id)
        if doc is None:
            raise NotFoundError(f"Document '{doc_id}' not found")

        job = self._job_repo.create(
            source_type=doc.source_type,
            original_name=doc.filename,
            document_id=doc.id,
        )

        try:
            lc_docs = await self._load(doc)
            lc_docs = preprocess_documents(lc_docs)

            cfg = get_settings()
            from src.chunking.splitter_factory import chunk_documents
            result = await asyncio.to_thread(
                chunk_documents,
                lc_docs,
                doc_id,
                doc.source_type,
                doc.filename,
                cfg.chunking,
                cfg.embedding.model,
                source_url=doc.source_url,
            )

            if result.chunks:
                # Stamp per-role boolean flags so ChromaDB $eq filter works reliably.
                # allowed_roles="*" → all roles get access; otherwise comma-separated list.
                allowed = doc.allowed_roles or "*"
                is_public = allowed.strip() == "*"
                allowed_set = set(r.strip() for r in allowed.split(",")) if not is_public else set()

                for chunk in result.chunks:
                    chunk.metadata["allowed_roles"] = allowed
                    for role in ("admin", "manager", "employee", "guest"):
                        chunk.metadata[f"role_{role}"] = 1 if (is_public or role in allowed_set) else 0

                manager = self._get_store_manager()
                col_name = self._collection_name()
                # Delete old chunks first so stale ACL metadata never persists
                await asyncio.to_thread(manager.delete_by_doc_id, doc_id, col_name)
                await asyncio.to_thread(
                    manager.add_chunks, result.chunks, col_name
                )

            # Update DB record
            doc.is_indexed = True
            doc.chunk_count = result.total_chunks
            doc.status = "indexed"
            self._db.commit()

            self._job_repo.complete(job.id)
            logger.info("Document indexed", doc_id=doc_id, chunks=result.total_chunks)

        except Exception as exc:
            logger.error("Indexing failed", doc_id=doc_id, error=str(exc))
            doc.status = "error"
            doc.error = str(exc)
            self._db.commit()
            self._job_repo.fail(job.id, str(exc))
            raise

    async def reindex_document(self, doc_id: str) -> None:
        """Delete existing vectors for doc_id, then run index_document."""
        doc: Document | None = self._doc_repo.find_by_id(doc_id)
        if doc is None:
            raise NotFoundError(f"Document '{doc_id}' not found")

        manager = self._get_store_manager()
        col_name = self._collection_name()
        deleted = await asyncio.to_thread(
            manager.delete_by_doc_id, doc_id, col_name
        )
        logger.info("Old vectors deleted", doc_id=doc_id, count=deleted)

        doc.is_indexed = False
        doc.chunk_count = 0
        self._db.commit()

        await self.index_document(doc_id)

    # ── private: loading ──────────────────────────────────────────────────────

    async def _load(self, doc: Document):
        """Load a Document's content via the appropriate LangChain loader."""
        from langchain_core.documents import Document as LCDocument

        if doc.source_type == "url":
            # Re-fetch the URL (original HTML may have changed)
            import httpx
            from src.security.upload import validate_url_ssrf
            from src.ingestion.loaders import load_from_web_content

            await validate_url_ssrf(doc.source_url or "")
            async with httpx.AsyncClient(
                follow_redirects=True,
                max_redirects=3,
                timeout=10.0,
            ) as client:
                response = await client.get(doc.source_url or "")
            return load_from_web_content(
                response.content,
                source_url=doc.source_url or "",
            )

        raw_path = doc.raw_path
        if not raw_path or not Path(raw_path).exists():
            raise ServiceUnavailableError(
                f"Raw file not found for document '{doc.id}': {raw_path}"
            )

        return await asyncio.to_thread(load_document, raw_path, doc.source_type)
