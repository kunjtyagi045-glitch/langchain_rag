"""
Sliding-window rate limiter middleware.

Algorithm: per-IP, per-route-bucket sliding window.

  For each (client_ip, bucket) pair the middleware maintains a list of
  request timestamps in the past `window_seconds`.  On each request it
  prunes expired entries and rejects if the count >= limit.

  Route buckets are matched by longest prefix so /api/v1/chat/stream
  inherits the stricter /api/v1/chat limit rather than the global one.

Complexity: O(n) per bucket where n = requests in the current window.
At the default limits (≤100/min) this is negligible.

Interview note — why a custom middleware over slowapi/fastapi-limiter?
  slowapi requires adding `request: Request` to every endpoint signature.
  fastapi-limiter requires Redis.  For a portfolio app that might run
  without Redis, a pure-Python in-memory implementation is simpler and
  demonstrates that you understand the algorithm, not just the library.

  Production trade-offs: in-memory state is not shared across processes
  or replicas → use Redis with a sorted set for multi-instance deployments.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from typing import NamedTuple

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


class _Rule(NamedTuple):
    prefix: str
    limit: int      # max requests in the window
    window: int     # window size in seconds


# Health / observability endpoints are exempt from rate limiting.
_EXEMPT_PREFIXES = ("/health", "/ready", "/metrics", "/prometheus", "/docs", "/redoc", "/openapi")


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Per-IP sliding-window rate limiter.

    Parameters
    ----------
    app:
        The ASGI application.
    enabled:
        When False the middleware is a no-op (default: True).
    global_limit:
        Max requests per minute for any path not covered by a specific rule.
    rules:
        Ordered list of (prefix, limit, window_seconds) tuples.  The
        longest-matching prefix wins.  Rules override the global limit.
    """

    def __init__(
        self,
        app,
        *,
        enabled: bool = True,
        global_limit: int = 100,
        window_seconds: int = 60,
        rules: list[tuple[str, int, int]] | None = None,
    ) -> None:
        super().__init__(app)
        self._enabled = enabled
        self._global_limit = global_limit
        self._global_window = window_seconds
        # Sort by prefix length descending so longest match wins.
        self._rules: list[_Rule] = sorted(
            [_Rule(p, lim, win) for p, lim, win in (rules or [])],
            key=lambda r: len(r.prefix),
            reverse=True,
        )
        # state[ip][bucket] = sorted list of timestamps
        self._state: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self._lock = threading.Lock()

    def _get_rule(self, path: str) -> tuple[int, int]:
        """Return (limit, window_seconds) for the given path."""
        for rule in self._rules:
            if path.startswith(rule.prefix):
                return rule.limit, rule.window
        return self._global_limit, self._global_window

    def _is_allowed(self, ip: str, bucket: str, limit: int, window: int) -> bool:
        now = time.monotonic()
        cutoff = now - window
        with self._lock:
            timestamps = self._state[ip][bucket]
            # Prune old entries
            self._state[ip][bucket] = [t for t in timestamps if t > cutoff]
            if len(self._state[ip][bucket]) >= limit:
                return False
            self._state[ip][bucket].append(now)
            return True

    async def dispatch(self, request: Request, call_next) -> Response:
        if not self._enabled:
            return await call_next(request)

        path = request.url.path
        if any(path.startswith(e) for e in _EXEMPT_PREFIXES):
            return await call_next(request)

        client_ip = (request.client.host if request.client else "unknown")
        limit, window = self._get_rule(path)
        bucket = path  # one bucket per path is a reasonable approximation

        if not self._is_allowed(client_ip, bucket, limit, window):
            return JSONResponse(
                {
                    "error": "Too many requests. Please slow down.",
                    "code": "RATE_LIMITED",
                    "retry_after": window,
                },
                status_code=429,
                headers={"Retry-After": str(window)},
            )

        return await call_next(request)
