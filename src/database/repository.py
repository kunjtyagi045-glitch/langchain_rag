"""
Repository layer: thin CRUD wrappers over SQLAlchemy sessions.

Keeps SQL out of the service layer and makes the DB easy to swap in tests.
All methods take an explicit Session so callers control transaction scope.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence

from sqlalchemy.orm import Session

from src.database.models import Document, IngestionJob, User


class DocumentRepository:
    def __init__(self, db: Session) -> None:
        self._db = db

    def create(
        self,
        *,
        id: str,
        filename: str,
        source_type: str,
        content_hash: str,
        page_count: int,
        raw_path: str | None = None,
        source_url: str | None = None,
        is_scanned_pdf: bool = False,
        allowed_roles: str = "*",
    ) -> Document:
        doc = Document(
            id=id,
            filename=filename,
            source_type=source_type,
            content_hash=content_hash,
            page_count=page_count,
            raw_path=raw_path,
            source_url=source_url,
            is_scanned_pdf=is_scanned_pdf,
            allowed_roles=allowed_roles,
            status="ready",
        )
        self._db.add(doc)
        self._db.commit()
        self._db.refresh(doc)
        return doc

    def find_by_id(self, doc_id: str) -> Document | None:
        return self._db.get(Document, doc_id)

    def find_by_hash(self, content_hash: str) -> Document | None:
        return (
            self._db.query(Document)
            .filter(Document.content_hash == content_hash)
            .first()
        )

    def list_for_role(self, role: str, page: int = 1, page_size: int = 20) -> tuple[Sequence[Document], int]:
        """Return documents accessible to a given role."""
        query = self._db.query(Document).filter(
            (Document.allowed_roles == "*") | Document.allowed_roles.contains(role)
        )
        total = query.count()
        docs = query.order_by(Document.created_at.desc()).offset((page - 1) * page_size).limit(page_size).all()
        return docs, total

    def list_all(self, page: int = 1, page_size: int = 20) -> tuple[Sequence[Document], int]:
        total: int = self._db.query(Document).count()
        docs = (
            self._db.query(Document)
            .order_by(Document.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
            .all()
        )
        return docs, total

    def delete(self, doc: Document) -> None:
        self._db.delete(doc)
        self._db.commit()

    def mark_indexed(self, doc_id: str, chunk_count: int) -> Document | None:
        doc = self.find_by_id(doc_id)
        if doc:
            doc.is_indexed = True
            doc.chunk_count = chunk_count
            doc.status = "indexed"
            doc.updated_at = datetime.now(timezone.utc)
            self._db.commit()
            self._db.refresh(doc)
        return doc


class JobRepository:
    def __init__(self, db: Session) -> None:
        self._db = db

    def create(self, *, source_type: str, original_name: str, document_id: str | None = None) -> IngestionJob:
        job = IngestionJob(source_type=source_type, original_name=original_name, document_id=document_id)
        self._db.add(job)
        self._db.commit()
        self._db.refresh(job)
        return job

    def find_by_id(self, job_id: str) -> IngestionJob | None:
        return self._db.get(IngestionJob, job_id)

    def complete(self, job_id: str, document_id: str) -> None:
        job = self.find_by_id(job_id)
        if job:
            job.status = "completed"
            job.document_id = document_id
            job.completed_at = datetime.now(timezone.utc)
            self._db.commit()

    def fail(self, job_id: str, error: str) -> None:
        job = self.find_by_id(job_id)
        if job:
            job.status = "failed"
            job.error = error[:2000]
            job.completed_at = datetime.now(timezone.utc)
            self._db.commit()


class UserRepository:
    def __init__(self, db: Session) -> None:
        self._db = db

    def create(self, *, email: str, hashed_password: str, role: str) -> User:
        user = User(email=email, hashed_password=hashed_password, role=role)
        self._db.add(user)
        self._db.commit()
        self._db.refresh(user)
        return user

    def find_by_email(self, email: str) -> User | None:
        return self._db.query(User).filter(User.email == email).first()

    def find_by_id(self, user_id: str) -> User | None:
        return self._db.get(User, user_id)

    def update_role(self, user_id: str, role: str) -> User | None:
        user = self.find_by_id(user_id)
        if user:
            user.role = role
            user.updated_at = datetime.now(timezone.utc)
            self._db.commit()
            self._db.refresh(user)
        return user

    def list_all(self) -> list[User]:
        return self._db.query(User).order_by(User.created_at).all()
