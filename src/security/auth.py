"""
Optional API key authentication middleware.

When SECURITY_API_KEY_ENABLED=true (and SECURITY_API_KEY is set), every
request to /api/* must carry a valid key in the X-API-Key header.
Health, docs, and Prometheus endpoints are always public.

Design choices:
  - Middleware (not FastAPI Depends) so it covers ALL /api routes without
    touching each router; adding a new router automatically inherits auth.
  - Constant-time comparison (hmac.compare_digest) prevents timing attacks
    that would let an attacker infer how many leading characters matched.
  - Disabled by default so the app works out of the box without configuration.

Interview note — middleware vs Depends:
  FastAPI's Depends is per-route and explicit, which is good for selective
  auth.  Middleware is implicit and global, which is better for a blanket
  policy.  For a public API where every route needs the same guard, middleware
  wins: one place to change, impossible to forget on a new router.
"""

from __future__ import annotations

import hmac

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

# Paths that bypass authentication even when the key guard is active.
_PUBLIC_PREFIXES = ("/health", "/ready", "/metrics", "/prometheus", "/docs", "/redoc", "/openapi")


class APIKeyMiddleware(BaseHTTPMiddleware):
    """
    Gate /api/* paths behind a bearer API key.

    Parameters
    ----------
    app:
        The ASGI app.
    api_key:
        The expected key value.  Empty string disables the guard.
    enabled:
        When False the middleware is a no-op pass-through (default: False).
    """

    def __init__(self, app, *, api_key: str = "", enabled: bool = False) -> None:
        super().__init__(app)
        self._key = api_key
        self._enabled = enabled and bool(api_key)

    async def dispatch(self, request: Request, call_next) -> Response:
        if not self._enabled:
            return await call_next(request)

        path = request.url.path
        if any(path.startswith(p) for p in _PUBLIC_PREFIXES):
            return await call_next(request)

        provided = request.headers.get("X-API-Key", "")
        # constant-time comparison — prevents timing-based key enumeration
        if not hmac.compare_digest(provided, self._key):
            return JSONResponse(
                {"error": "Invalid or missing API key", "code": "UNAUTHORIZED"},
                status_code=401,
                headers={"WWW-Authenticate": 'ApiKey realm="Advanced RAG"'},
            )

        return await call_next(request)
