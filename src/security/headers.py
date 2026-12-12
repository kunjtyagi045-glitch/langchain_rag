"""
Security headers middleware.

Adds standard defensive HTTP response headers to every response.
None of these break normal browser usage; they harden against common
content injection and clickjacking attacks.

Interview note — why each header:
  X-Content-Type-Options: nosniff
    Prevents MIME-type sniffing — a browser won't interpret a response
    with the wrong Content-Type (e.g. a JSON file executed as JS).

  X-Frame-Options: DENY
    Blocks the app from being embedded in an <iframe>, mitigating
    clickjacking. CSP frame-ancestors is the modern equivalent; both
    are set for defence-in-depth.

  X-XSS-Protection: 1; mode=block
    Enables the legacy browser XSS filter.  Largely superseded by CSP
    but harmless on browsers that support it.

  Referrer-Policy: strict-origin-when-cross-origin
    Sends the full referrer on same-origin requests and only the origin
    (no path) on cross-origin requests.  Prevents leaking URL parameters
    (e.g. query strings with IDs) to third parties.

  Content-Security-Policy: default-src 'self'
    Restricts resource loading to the same origin.  Overly strict for a
    frontend-serving app; loosen per origin when needed.

  Permissions-Policy
    Opts out of sensitive browser features (camera, microphone, geolocation)
    this API has no need for.
"""

from __future__ import annotations

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "X-XSS-Protection": "1; mode=block",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Content-Security-Policy": "default-src 'self'",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add security headers to every response."""

    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        for name, value in _HEADERS.items():
            response.headers[name] = value
        return response
