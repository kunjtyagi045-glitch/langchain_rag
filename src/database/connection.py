"""
SQLAlchemy engine, session factory, and FastAPI dependency.

Uses a synchronous engine backed by SQLite for the MVP.
Phase 8 will document how to migrate to async or a different DB.
The `check_same_thread=False` flag is required for SQLite when sessions
are created in one thread and used in another (FastAPI's thread pool).
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.core.settings import get_settings


def _db_url() -> str:
    url = get_settings().database_url
    if url.startswith("sqlite:///"):
        db_path = Path(url.replace("sqlite:///", ""))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    return url


engine = create_engine(
    _db_url(),
    connect_args={"check_same_thread": False},
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    """Create all ORM-mapped tables. Idempotent — safe to call on every startup."""
    from src.database.models import Base  # local import avoids circular deps at module level
    from sqlalchemy import text

    Base.metadata.create_all(bind=engine)

    # Migrate: add columns that didn't exist in older DB versions
    with engine.connect() as conn:
        for stmt in [
            "ALTER TABLE documents ADD COLUMN allowed_roles VARCHAR(256) DEFAULT '*'",
            "ALTER TABLE ingestion_jobs ADD COLUMN document_id VARCHAR(36)",
        ]:
            try:
                conn.execute(text(stmt))
                conn.commit()
            except Exception:
                pass  # column already exists — SQLite raises on duplicate ALTER


def get_db():
    """FastAPI dependency that yields a SQLAlchemy Session per request."""
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()
