"""
Document management endpoints.

POST /api/v1/documents/upload  — ingest a file
POST /api/v1/documents/url     — ingest a website URL
GET  /api/v1/documents         — list documents (paginated)
GET  /api/v1/documents/{id}    — get one document
DELETE /api/v1/documents/{id}  — delete a document
POST /api/v1/documents/{id}/reindex — trigger reindex (Phase 4)
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from src.core.dependencies import get_settings_dep
from src.core.errors import AppError
from src.core.settings import Settings
from src.database.connection import SessionLocal, get_db
from src.database.models import ALL_ROLES, User
from src.database.repository import DocumentRepository
from src.ingestion.service import IngestionService
from src.security.dependencies import get_current_user, get_optional_user
from src.security.upload import validate_upload

router = APIRouter()


# ── background task helper ────────────────────────────────────────────────────

async def _background_index(doc_id: str) -> None:
    """
    Run indexing in a FastAPI BackgroundTask.
    Opens its own DB session so the request session is not reused after close.
    """
    from src.indexing.indexer import IndexingService

    db = SessionLocal()
    try:
        await IndexingService(db=db).index_document(doc_id)
    except Exception:
        pass  # errors are logged and stored in job/document records
    finally:
        db.close()


# ── Response schemas ──────────────────────────────────────────────────────────

class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    source_type: str
    source_url: str | None
    content_hash: str
    status: str
    is_indexed: bool
    is_scanned_pdf: bool
    page_count: int
    chunk_count: int
    version: int
    allowed_roles: str
    created_at: datetime
    updated_at: datetime


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    document_id: str | None
    source_type: str
    original_name: str
    status: str
    error: str | None
    started_at: datetime
    completed_at: datetime | None


class UploadResponse(BaseModel):
    document: DocumentOut
    job: JobOut
    warnings: list[str] = []


class DocumentListResponse(BaseModel):
    documents: list[DocumentOut]
    total: int
    page: int
    page_size: int
    has_next: bool


class UrlIngestRequest(BaseModel):
    url: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/upload", response_model=UploadResponse, status_code=201, summary="Ingest a file")
async def upload_document(
    file: UploadFile = File(...),
    allowed_roles: str = Form(default="*"),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
    current_user: User | None = Depends(get_optional_user),
) -> UploadResponse:
    """
    Upload a PDF, DOCX, CSV, TXT, or Markdown file for ingestion.

    allowed_roles: comma-separated roles that can access this document,
    e.g. "admin,manager" or "*" for everyone.
    Only admins can restrict documents; others always get "*".
    """
    filename = file.filename or "upload"
    content = await file.read()

    # Only admins may restrict document access
    if current_user and current_user.role == "admin":
        roles = allowed_roles.strip() or "*"
    else:
        roles = "*"

    # Security: validate type and size
    source_type = validate_upload(filename, len(content), settings.security.max_upload_size_mb)

    service = IngestionService(db=db, settings=settings)
    doc, job = await service.ingest_file(content, filename, source_type, allowed_roles=roles)

    warnings: list[str] = []
    if doc.is_scanned_pdf:
        warnings.append(
            "This PDF appears to be scanned (very little text detected). "
            "OCR is not supported in this release; retrieval quality may be poor."
        )

    background_tasks.add_task(_background_index, doc.id)
    return UploadResponse(
        document=DocumentOut.model_validate(doc),
        job=JobOut.model_validate(job),
        warnings=warnings,
    )


@router.post("/url", response_model=UploadResponse, status_code=201, summary="Ingest a URL")
async def ingest_url(
    request: UrlIngestRequest,
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> UploadResponse:
    """
    Fetch and ingest a public web page. Private/internal URLs are blocked
    via SSRF protection.
    """
    service = IngestionService(db=db, settings=settings)
    doc, job = await service.ingest_url(request.url)

    background_tasks.add_task(_background_index, doc.id)
    return UploadResponse(
        document=DocumentOut.model_validate(doc),
        job=JobOut.model_validate(job),
    )


@router.get("", response_model=DocumentListResponse, summary="List documents")
async def list_documents(
    page: int = 1,
    page_size: int = 20,
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    """Return a paginated list of all ingested documents."""
    page = max(1, page)
    page_size = max(1, min(100, page_size))

    repo = DocumentRepository(db)
    docs, total = repo.list_all(page=page, page_size=page_size)

    return DocumentListResponse(
        documents=[DocumentOut.model_validate(d) for d in docs],
        total=total,
        page=page,
        page_size=page_size,
        has_next=(page * page_size) < total,
    )


@router.get("/{doc_id}", response_model=DocumentOut, summary="Get a document")
async def get_document(doc_id: str, db: Session = Depends(get_db)) -> DocumentOut:
    doc = DocumentRepository(db).find_by_id(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    return DocumentOut.model_validate(doc)


@router.delete("/{doc_id}", status_code=204, summary="Delete a document")
async def delete_document(
    doc_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> None:
    service = IngestionService(db=db, settings=settings)
    service.delete_document(doc_id)


@router.post("/{doc_id}/reindex", status_code=202, summary="Reindex a document")
async def reindex_document(
    doc_id: str,
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db),
) -> dict:
    """
    Delete existing vectors for the document and re-chunk + re-embed from
    the original stored file.  Returns immediately; indexing runs in the
    background.
    """
    doc = DocumentRepository(db).find_by_id(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")

    async def _bg_reindex(did: str) -> None:
        from src.indexing.indexer import IndexingService
        db2 = SessionLocal()
        try:
            await IndexingService(db=db2).reindex_document(did)
        except Exception:
            pass
        finally:
            db2.close()

    background_tasks.add_task(_bg_reindex, doc_id)
    return {"message": "Reindex queued", "doc_id": doc_id}
