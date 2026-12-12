"""
CrossEncoder reranker using sentence-transformers.

Interview note — why rerank?
  First-stage retrieval (dense / BM25 / hybrid) optimises for recall:
  it casts a wide net to avoid missing the right answer.  The resulting
  top-20 or top-30 documents contain noise.  CrossEncoders score every
  (query, document) pair jointly — full attention over both — giving much
  higher precision than bi-encoder cosine similarity.  The two-stage
  pipeline (fast retrieval + accurate rerank) is the industry standard
  for RAG and search systems.

  CrossEncoder vs bi-encoder:
    Bi-encoder: query and document embedded separately → fast (O(1) at
    query time), but representations are independent.
    CrossEncoder: query and document concatenated as one input → slow
    (O(n) per candidate) but understands cross-token interactions.

Using sentence_transformers.CrossEncoder directly instead of the LangChain
wrapper (langchain.retrievers.document_compressors.CrossEncoderReranker)
avoids an extra abstraction layer and is simpler to mock in tests.
"""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from src.core.settings import RerankingConfig, get_settings
from src.observability.logging import get_logger

logger = get_logger(__name__)

_reranker_singleton: "DocumentReranker | None" = None


def get_reranker(config: "RerankingConfig | None" = None) -> "DocumentReranker":
    """Return the process-wide DocumentReranker, loading the model only once."""
    global _reranker_singleton
    if _reranker_singleton is None:
        _reranker_singleton = DocumentReranker(config=config)
    return _reranker_singleton


class DocumentReranker:
    """
    Two-stage reranker: accepts candidates from retrieval, returns the top-k
    reordered by cross-encoder relevance score.

    Parameters
    ----------
    config:
        RerankingConfig (defaults to settings).
    cross_encoder:
        Injectable cross-encoder for testing.  Must implement
        ``predict(list[tuple[str, str]]) -> list[float]``.
    """

    def __init__(
        self,
        config: RerankingConfig | None = None,
        cross_encoder: Any = None,
    ) -> None:
        cfg = config or get_settings().reranking
        self._top_k = cfg.top_k
        self._batch_size = cfg.batch_size
        self._model_name = cfg.model

        if cross_encoder is not None:
            self._encoder = cross_encoder
        else:
            # Lazy load — model download happens here (~90 MB)
            from sentence_transformers import CrossEncoder
            logger.info("Loading CrossEncoder", model=self._model_name)
            self._encoder = CrossEncoder(self._model_name)
            logger.info("CrossEncoder ready", model=self._model_name)

    def rerank(self, query: str, documents: list[Document]) -> list[Document]:
        """
        Score every (query, document) pair and return the top-k by score.

        Never silently truncates to zero — if top_k >= len(documents), all
        documents are returned (no padding).
        """
        if not documents:
            return []

        pairs = [(query, doc.page_content) for doc in documents]
        scores: list[float] = [
            float(s)
            for s in self._encoder.predict(pairs, batch_size=self._batch_size)
        ]

        ranked = sorted(
            zip(documents, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        top_k = min(self._top_k, len(ranked))
        result = [doc for doc, _ in ranked[:top_k]]

        logger.info(
            "Reranking complete",
            candidates=len(documents),
            returned=len(result),
            top_score=round(ranked[0][1], 4) if ranked else None,
        )
        return result

    def rerank_with_scores(
        self, query: str, documents: list[Document]
    ) -> list[tuple[Document, float]]:
        """Like rerank() but also returns the cross-encoder score per document."""
        if not documents:
            return []

        pairs = [(query, doc.page_content) for doc in documents]
        scores = [
            float(s)
            for s in self._encoder.predict(pairs, batch_size=self._batch_size)
        ]

        ranked = sorted(
            zip(documents, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:min(self._top_k, len(ranked))]
