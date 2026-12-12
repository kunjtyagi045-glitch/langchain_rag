"""
Integration tests for the document ingestion API.

Uses an in-memory SQLite database and mocked LangChain loaders so no
real files or network requests are needed.
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document as LCDocument
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from main import app
from src.database.connection import get_db
from src.database.models import Base


# ── Test DB fixture ───────────────────────────────────────────────────────────

@pytest.fixture()
def test_db():
    """
    In-memory SQLite database shared across all connections in the test.

    StaticPool is required: without it, each new SQLAlchemy connection gets
    its own in-memory database, so tables created by create_all() are invisible
    to the sessions used by route handlers.
    """
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    # Patch init_db so the lifespan does not create tables in the production DB
    with patch("src.database.connection.init_db"):
        yield

    app.dependency_overrides.pop(get_db, None)
    Base.metadata.drop_all(bind=engine)


@pytest.fixture()
def client(test_db) -> TestClient:
    return TestClient(app)


# ── Helpers ───────────────────────────────────────────────────────────────────

_FAKE_DOCS = [LCDocument(page_content="Hello from test document.", metadata={"page": 0})]


def _patch_loaders():
    """Context manager that replaces all blocking LangChain loaders with a stub."""
    return patch(
        "src.ingestion.service.load_document",
        return_value=_FAKE_DOCS,
    )


def _patch_write_bytes():
    """Context manager that skips actual disk writes."""
    return patch("asyncio.to_thread", side_effect=_fake_to_thread)


async def _fake_to_thread(fn, *args, **kwargs):
    """Replace asyncio.to_thread calls: skip write_bytes, run others normally."""
    if fn is Path.write_bytes or (hasattr(fn, "__name__") and fn.__name__ == "write_bytes"):
        return None
    # For load_document calls, return the fake docs directly
    return fn(*args, **kwargs)


# ── Upload tests ──────────────────────────────────────────────────────────────

def test_upload_txt_returns_201(client: TestClient) -> None:
    with _patch_loaders(), patch("asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
        mock_thread.side_effect = _fake_to_thread
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.txt", b"Hello world content", "text/plain")},
        )
    assert resp.status_code == 201
    body = resp.json()
    assert body["document"]["source_type"] == "txt"
    assert body["job"]["status"] == "completed"


def test_upload_unsupported_type_returns_415(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("virus.exe", b"MZ...", "application/octet-stream")},
    )
    assert resp.status_code == 415


def test_upload_duplicate_returns_409(client: TestClient) -> None:
    with _patch_loaders(), patch("asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
        mock_thread.side_effect = _fake_to_thread
        # First upload
        client.post(
            "/api/v1/documents/upload",
            files={"file": ("a.txt", b"Same content here", "text/plain")},
        )
        # Second upload of same content → should conflict
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("b.txt", b"Same content here", "text/plain")},
        )
    assert resp.status_code == 409


def test_list_documents_empty(client: TestClient) -> None:
    resp = client.get("/api/v1/documents")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 0
    assert body["documents"] == []


def test_list_documents_after_upload(client: TestClient) -> None:
    with _patch_loaders(), patch("asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
        mock_thread.side_effect = _fake_to_thread
        client.post(
            "/api/v1/documents/upload",
            files={"file": ("myfile.txt", b"unique content abc", "text/plain")},
        )

    resp = client.get("/api/v1/documents")
    assert resp.status_code == 200
    assert resp.json()["total"] == 1


def test_get_document_not_found(client: TestClient) -> None:
    resp = client.get("/api/v1/documents/nonexistent-id")
    assert resp.status_code == 404


def test_get_job_not_found(client: TestClient) -> None:
    resp = client.get("/api/v1/jobs/nonexistent-job")
    assert resp.status_code == 404


def test_delete_document_not_found(client: TestClient) -> None:
    resp = client.delete("/api/v1/documents/nonexistent-id")
    assert resp.status_code == 404
