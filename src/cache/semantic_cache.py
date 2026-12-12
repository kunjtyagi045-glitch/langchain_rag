"""
Semantic question-level cache.

Stores question embeddings alongside cached GenerationResults.
On lookup, embeds the new question, iterates over all cached entries, and
returns the cached answer whose question embedding has cosine similarity
above `threshold` with the new question.

This catches paraphrases ("What is RAG?" vs "Can you explain Retrieval
Augmented Generation?") that an exact cache would miss entirely.

Interview note — why not RediSearch / FAISS?
  For a portfolio project with <10 k cached entries, iterating in Python and
  computing cosine similarity with NumPy is fast enough (< 10 ms) and requires
  zero extra infrastructure.  Production systems would use a vector index
  (Redis VSS, Pinecone, Weaviate) to avoid the linear scan.

Interview note — why separate from the exact cache?
  Two-layer architecture: exact check is O(1) and free; semantic check is
  O(n * embed_dim) and requires a model call.  Always check exact first.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

from src.observability.logging import get_logger

if TYPE_CHECKING:
    from src.generation.rag_pipeline import GenerationResult

logger = get_logger(__name__)

_PREFIX = "rag:semantic"


def _cosine_sim(a: list[float], b: list[float]) -> float:
    """Cosine similarity without scikit-learn — just NumPy."""
    import numpy as np
    va, vb = np.array(a, dtype=float), np.array(b, dtype=float)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / denom) if denom > 0 else 0.0


class SemanticCache:
    def __init__(
        self,
        redis_client: Any,
        embeddings: Any,
        threshold: float = 0.92,
        ttl: int = 86400,
    ) -> None:
        self._redis = redis_client
        self._embeddings = embeddings
        self._threshold = threshold
        self._ttl = ttl

    # ── helpers ───────────────────────────────────────────────────────────────

    def _embed(self, text: str) -> list[float]:
        return self._embeddings.embed_query(text)

    @staticmethod
    def _key(question: str) -> str:
        h = hashlib.sha256(question.encode()).hexdigest()[:32]
        return f"{_PREFIX}:{h}"

    # ── public ────────────────────────────────────────────────────────────────

    def get(self, question: str) -> "GenerationResult | None":
        try:
            q_vec = self._embed(question)
        except Exception as exc:
            logger.warning("Semantic cache embed failed", error=str(exc))
            return None

        keys = self._redis.keys(f"{_PREFIX}:*")
        best_sim, best_data = 0.0, None

        for key in keys:
            raw = self._redis.get(key)
            if not raw:
                continue
            try:
                data = json.loads(raw)
                sim = _cosine_sim(q_vec, data["embedding"])
                if sim > best_sim:
                    best_sim, best_data = sim, data
            except Exception:
                continue

        if best_sim >= self._threshold and best_data:
            try:
                from src.generation.rag_pipeline import GenerationResult
                result = GenerationResult.from_dict(best_data["result"])
                logger.info("Semantic cache hit", similarity=round(best_sim, 4))
                return result
            except Exception as exc:
                logger.warning("Semantic cache deserialize failed", error=str(exc))

        return None

    def set(self, question: str, result: "GenerationResult") -> None:
        try:
            q_vec = self._embed(question)
            entry = {"embedding": q_vec, "result": result.to_dict()}
            self._redis.setex(self._key(question), self._ttl, json.dumps(entry))
        except Exception as exc:
            logger.warning("Semantic cache write failed", error=str(exc))

    def clear_all(self) -> None:
        for key in self._redis.keys(f"{_PREFIX}:*"):
            self._redis.delete(key)
