"""Integration-style tests for the health endpoints using FastAPI TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from main import app
from src.core.dependencies import get_settings_dep
from src.core.settings import Settings, load_settings


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture()
def test_settings(tmp_path) -> Settings:
    return load_settings(config_path=tmp_path / "missing.yaml")


def test_health_returns_200(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert "timestamp" in body
    assert "service" in body


def test_ready_returns_200(client: TestClient) -> None:
    resp = client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert "checks" in body
    assert body["checks"]["configuration"]["status"] == "ok"


def test_metrics_returns_200(client: TestClient) -> None:
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert "uptime_seconds" in body
    assert "requests_total" in body
    assert body["uptime_seconds"] >= 0


def test_request_id_header_echoed(client: TestClient) -> None:
    resp = client.get("/health", headers={"X-Request-ID": "test-123"})
    assert resp.headers.get("x-request-id") == "test-123"


def test_unknown_route_returns_404(client: TestClient) -> None:
    resp = client.get("/api/v1/does-not-exist")
    assert resp.status_code == 404
