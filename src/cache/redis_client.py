"""
Redis connection factory.

Returns None (and logs a warning) instead of crashing when Redis is unavailable
so the application degrades gracefully to no-cache mode.
"""

from __future__ import annotations

import threading
from typing import Any

from src.observability.logging import get_logger

logger = get_logger(__name__)

_client: Any | None = None
_lock = threading.Lock()


def get_redis_client(settings=None) -> Any | None:
    """Return (and lazily create) the Redis singleton, or None if unavailable."""
    global _client
    if _client is not None:
        return _client
    with _lock:
        if _client is not None:
            return _client
        _client = _build_client(settings)
    return _client


def _build_client(settings) -> Any | None:
    if settings is None:
        from src.core.settings import get_settings
        settings = get_settings()

    if not settings.cache.enabled:
        logger.info("Redis caching disabled via config")
        return None

    try:
        import redis

        client = redis.from_url(settings.redis_url, decode_responses=True)
        client.ping()
        logger.info("Redis connected", url=settings.redis_url)
        return client
    except Exception as exc:
        logger.warning("Redis unavailable — caching disabled", error=str(exc))
        return None


def reset_redis_client() -> None:
    """Reset singleton — for testing only."""
    global _client
    _client = None
