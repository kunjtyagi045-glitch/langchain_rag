"""
SQLAlchemy engine, session factory, and FastAPI dependency.

Supports both SQLite (local dev) and PostgreSQL (Docker / production).
DATABASE_URL in .env or docker-compose environment selects the backend.
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.core.settings import get_settings


def _build_engine():
    url = get_settings().database_url
    if url.startswith("sqlite"):
        db_path = Path(url.replace("sqlite:///", "").lstrip("/"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url, connect_args={"check_same_thread": False}, echo=False)
    # PostgreSQL (or any other dialect) — no special connect_args needed
    return create_engine(url, pool_pre_ping=True, echo=False)


engine = _build_engine()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _is_postgres() -> bool:
    return engine.dialect.name == "postgresql"


def init_db() -> None:
    """Create all ORM-mapped tables. Idempotent — safe to call on every startup."""
    from src.database.models import Base
    from sqlalchemy import text

    Base.metadata.create_all(bind=engine)

    # Migrate: add columns that didn't exist in older DB versions.
    # PostgreSQL supports IF NOT EXISTS; SQLite uses try/except.
    with engine.connect() as conn:
        if _is_postgres():
            for stmt in [
                "ALTER TABLE documents ADD COLUMN IF NOT EXISTS allowed_roles VARCHAR(256) DEFAULT '*'",
                "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS document_id VARCHAR(36)",
            ]:
                conn.execute(text(stmt))
            conn.commit()
        else:
            for stmt in [
                "ALTER TABLE documents ADD COLUMN allowed_roles VARCHAR(256) DEFAULT '*'",
                "ALTER TABLE ingestion_jobs ADD COLUMN document_id VARCHAR(36)",
            ]:
                try:
                    conn.execute(text(stmt))
                    conn.commit()
                except Exception:
                    pass  # column already exists


def get_db():
    """FastAPI dependency that yields a SQLAlchemy Session per request."""
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()
