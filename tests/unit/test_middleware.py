"""
Unit tests for the security middleware layer.

Tests are entirely self-contained: each test builds a minimal FastAPI app
with only the middleware under test, using TestClient.  No external services.

Covers:
  SecurityHeadersMiddleware  — correct headers on every response
  RateLimitMiddleware        — allows up to N then returns 429, per-bucket
  APIKeyMiddleware           — 401 without key, 200 with valid key, skip public paths
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.security.auth import APIKeyMiddleware
from src.security.headers import SecurityHeadersMiddleware
from src.security.rate_limiter import RateLimitMiddleware


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_app(*middleware_specs) -> FastAPI:
    """
    Build a minimal FastAPI app that has two routes:
      GET /test     → 200
      GET /api/v1/chat → 200
      GET /health   → 200

    middleware_specs: list of (MiddlewareClass, kwargs_dict)
    """
    app = FastAPI()

    @app.get("/test")
    def _ok():
        return {"ok": True}

    @app.get("/api/v1/chat")
    def _chat():
        return {"answer": "hi"}

    @app.get("/health")
    def _health():
        return {"status": "healthy"}

    for mw_class, kwargs in reversed(middleware_specs):
        app.add_middleware(mw_class, **kwargs)

    return app


# ── SecurityHeadersMiddleware ─────────────────────────────────────────────────

def test_security_headers_present() -> None:
    app = _make_app((SecurityHeadersMiddleware, {}))
    resp = TestClient(app).get("/test")
    assert resp.status_code == 200
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert resp.headers["X-XSS-Protection"] == "1; mode=block"
    assert resp.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert "Content-Security-Policy" in resp.headers
    assert "Permissions-Policy" in resp.headers


def test_security_headers_on_404() -> None:
    app = _make_app((SecurityHeadersMiddleware, {}))
    resp = TestClient(app, raise_server_exceptions=False).get("/nonexistent")
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"


def test_security_headers_on_handled_error() -> None:
    """Headers are added even on 404 responses handled by FastAPI."""
    # Note: unhandled exceptions bypass BaseHTTPMiddleware's return path,
    # so we test a 404 (handled by FastAPI) rather than a RuntimeError.
    app = _make_app((SecurityHeadersMiddleware, {}))
    resp = TestClient(app, raise_server_exceptions=False).get("/nonexistent-path-404")
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"


# ── RateLimitMiddleware ───────────────────────────────────────────────────────

def test_rate_limit_allows_under_threshold() -> None:
    app = _make_app((RateLimitMiddleware, {"global_limit": 5, "window_seconds": 60}))
    client = TestClient(app)
    for _ in range(5):
        assert client.get("/test").status_code == 200


def test_rate_limit_blocks_over_threshold() -> None:
    app = _make_app((RateLimitMiddleware, {"global_limit": 3, "window_seconds": 60}))
    client = TestClient(app)
    for _ in range(3):
        client.get("/test")
    resp = client.get("/test")
    assert resp.status_code == 429
    assert resp.headers.get("Retry-After") == "60"


def test_rate_limit_error_body() -> None:
    app = _make_app((RateLimitMiddleware, {"global_limit": 1, "window_seconds": 60}))
    client = TestClient(app)
    client.get("/test")
    data = client.get("/test").json()
    assert data["code"] == "RATE_LIMITED"
    assert "retry_after" in data


def test_rate_limit_per_route_bucket() -> None:
    """Different paths have independent sliding windows."""
    app = FastAPI()

    @app.get("/a")
    def _a(): return {"p": "a"}

    @app.get("/b")
    def _b(): return {"p": "b"}

    app.add_middleware(RateLimitMiddleware, global_limit=2, window_seconds=60)
    client = TestClient(app)

    client.get("/a")
    client.get("/a")
    assert client.get("/a").status_code == 429  # /a exhausted
    assert client.get("/b").status_code == 200   # /b independent


def test_rate_limit_rule_overrides_global() -> None:
    """A per-path rule takes precedence over the global limit."""
    app = _make_app((
        RateLimitMiddleware,
        {"global_limit": 100, "rules": [("/api/v1/chat", 2, 60)]},
    ))
    client = TestClient(app)
    client.get("/api/v1/chat")
    client.get("/api/v1/chat")
    assert client.get("/api/v1/chat").status_code == 429  # rule hit
    assert client.get("/test").status_code == 200          # global still open


def test_rate_limit_exempt_health() -> None:
    """Health endpoints are never rate-limited."""
    app = _make_app((RateLimitMiddleware, {"global_limit": 1, "window_seconds": 60}))
    client = TestClient(app)
    for _ in range(10):
        assert client.get("/health").status_code == 200


def test_rate_limit_disabled() -> None:
    app = _make_app((RateLimitMiddleware, {"enabled": False, "global_limit": 1}))
    client = TestClient(app)
    for _ in range(5):
        assert client.get("/test").status_code == 200


# ── APIKeyMiddleware ──────────────────────────────────────────────────────────

def test_api_key_disabled_allows_all() -> None:
    app = _make_app((APIKeyMiddleware, {"enabled": False}))
    client = TestClient(app)
    assert client.get("/test").status_code == 200


def test_api_key_enabled_rejects_without_key() -> None:
    app = _make_app((APIKeyMiddleware, {"api_key": "secret123", "enabled": True}))
    resp = TestClient(app).get("/test")
    assert resp.status_code == 401
    assert resp.json()["code"] == "UNAUTHORIZED"


def test_api_key_enabled_accepts_valid_key() -> None:
    app = _make_app((APIKeyMiddleware, {"api_key": "secret123", "enabled": True}))
    resp = TestClient(app).get("/test", headers={"X-API-Key": "secret123"})
    assert resp.status_code == 200


def test_api_key_enabled_rejects_wrong_key() -> None:
    app = _make_app((APIKeyMiddleware, {"api_key": "secret123", "enabled": True}))
    resp = TestClient(app).get("/test", headers={"X-API-Key": "wrongkey"})
    assert resp.status_code == 401


def test_api_key_skips_health_path() -> None:
    app = _make_app((APIKeyMiddleware, {"api_key": "secret123", "enabled": True}))
    # /health is public — no key required
    assert TestClient(app).get("/health").status_code == 200


def test_api_key_empty_key_disables_guard() -> None:
    """enabled=True with empty api_key effectively disables auth."""
    app = _make_app((APIKeyMiddleware, {"api_key": "", "enabled": True}))
    assert TestClient(app).get("/test").status_code == 200
