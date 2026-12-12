"""
SQLAlchemy ORM models for document lifecycle tracking.

SQLite is the backing store for the MVP — it tracks document metadata,
content hashes (for deduplication), ingestion jobs, and indexing state.
ChromaDB (Phase 4) stores the actual vector embeddings.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Role constants
ROLE_ADMIN = "admin"
ROLE_MANAGER = "manager"
ROLE_EMPLOYEE = "employee"
ROLE_GUEST = "guest"
ALL_ROLES = [ROLE_ADMIN, ROLE_MANAGER, ROLE_EMPLOYEE, ROLE_GUEST]


class Base(DeclarativeBase):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class Document(Base):
    """
    One row per ingested document (file or URL).

    Status lifecycle:
      ready   → document is ingested and text is extractable
      indexed → chunks are in ChromaDB (set in Phase 4)
      failed  → ingestion or indexing error
    """

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    filename: Mapped[str] = mapped_column(String(512))
    source_type: Mapped[str] = mapped_column(String(20))          # pdf|docx|csv|txt|url
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    raw_path: Mapped[str | None] = mapped_column(Text, nullable=True)  # None for URLs

    status: Mapped[str] = mapped_column(String(20), default="ready")
    is_indexed: Mapped[bool] = mapped_column(Boolean, default=False)
    is_scanned_pdf: Mapped[bool] = mapped_column(Boolean, default=False)

    page_count: Mapped[int] = mapped_column(Integer, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)  # updated in Phase 4
    version: Mapped[int] = mapped_column(Integer, default=1)

    # Comma-separated roles that can access this document, e.g. "admin,manager"
    # "*" means all roles (default).
    allowed_roles: Mapped[str] = mapped_column(String(100), default="*")

    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class User(Base):
    """Application user with a role that controls document access and LLM persona."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    email: Mapped[str] = mapped_column(String(256), unique=True, index=True)
    hashed_password: Mapped[str] = mapped_column(String(256))
    role: Mapped[str] = mapped_column(String(20), default=ROLE_GUEST)  # admin|manager|employee|guest
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class IngestionJob(Base):
    """
    Tracks the lifecycle of a single ingest request.

    One job is created immediately when a request arrives; its status
    transitions from running → completed|failed.  The document_id is
    populated only on success.
    """

    __tablename__ = "ingestion_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    document_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    source_type: Mapped[str] = mapped_column(String(20))
    original_name: Mapped[str] = mapped_column(String(512))

    status: Mapped[str] = mapped_column(String(20), default="running")  # running|completed|failed
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
