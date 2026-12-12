"""
Exact question-level cache.

Key: SHA-256(normalize(question))  → stored under rag:exact:{hash}
Value: JSON-serialized GenerationResult

This is the fastest cache layer — zero retrieval and zero LLM tokens on a hit.
Appropriate for FAQs and repeated identical queries (e.g. the same user asking
the same thing twice, or many users asking the same common question).

Interview note — why normalize before hashing?
  "What is RAG?" and "what is rag?" are the same question.
  Lowercasing + stripping whitespace doubles the effective hit rate without
  needing an embedding model.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

from src.observability.logging import get_logger

if TYPE_CHECKING:
    from src.generation.rag_pipeline import GenerationResult

logger = get_logger(__name__)

_PREFIX = "rag:exact"


class ExactCache:
    def __init__(self, redis_client: Any, ttl: int = 86400) -> None:
        self._redis = redis_client
        self._ttl = ttl

    # ── key ───────────────────────────────────────────────────────────────────

    @staticmethod
    def _key(question: str) -> str:
        normalized = question.lower().strip()
        h = hashlib.sha256(normalized.encode()).hexdigest()[:32]
        return f"{_PREFIX}:{h}"

    # ── public ────────────────────────────────────────────────────────────────

    def get(self, question: str) -> "GenerationResult | None":
        raw = self._redis.get(self._key(question))
        if raw is None:
            return None
        try:
            from src.generation.rag_pipeline import GenerationResult
            result = GenerationResult.from_dict(json.loads(raw))
            logger.info("Exact cache hit")
            return result
        except Exception as exc:
            logger.warning("Exact cache deserialize failed", error=str(exc))
            return None

    def set(self, question: str, result: "GenerationResult") -> None:
        try:
            self._redis.setex(self._key(question), self._ttl, json.dumps(result.to_dict()))
        except Exception as exc:
            logger.warning("Exact cache write failed", error=str(exc))

    def delete(self, question: str) -> None:
        self._redis.delete(self._key(question))

    def clear_all(self) -> None:
        """Remove all exact cache entries — for testing or admin use."""
        for key in self._redis.keys(f"{_PREFIX}:*"):
            self._redis.delete(key)
