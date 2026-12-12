"""
FastAPI dependency providers.

Each function here is a pure factory — it takes no request state and returns
a singleton or request-scoped object. This makes them trivially overridable
in tests via app.dependency_overrides.
"""

from __future__ import annotations

from src.core.settings import Settings, get_settings


def get_settings_dep() -> Settings:
    """Inject application settings into a route handler."""
    return get_settings()
