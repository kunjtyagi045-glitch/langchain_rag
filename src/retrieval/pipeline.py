"""
RetrievalPipeline: retrieval + optional reranking in one call.

Used by the generation layer (Phase 6) so it only needs to call
``pipeline.retrieve(query)`` regardless of which strategy is active.
"""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from src.core.settings import RerankingConfig, RetrievalConfig, get_settings
from src.observability.logging import get_logger
from src.retrieval.retrievers import build_retriever

logger = get_logger(__name__)


class RetrievalPipeline:
    """
    Thin orchestrator that calls the right retriever then optionally reranks.

    Parameters
    ----------
    collection_name:
        ChromaDB collection to retrieve from.
    retrieval_config / reranking_config:
        Override settings for testing.
    manager:
        Inject a ChromaStoreManager (required in tests that use ephemeral DB).
    embedding_function:
        Override the embedding model (required in tests without the full model).
    corpus:
        Pre-built document list for BM25 (bypass ChromaDB in tests).
    reranker:
        Inject a DocumentReranker with a mock cross-encoder.
    """

    def __init__(
        self,
        collection_name: str,
        retrieval_config: RetrievalConfig | None = None,
        reranking_config: RerankingConfig | None = None,
        manager: Any = None,
        embedding_function: Any = None,
        corpus: list[Document] | None = None,
        reranker: Any = None,
    ) -> None:
        self._collection_name = collection_name
        self._retrieval_config = retrieval_config or get_settings().retrieval
        self._reranking_config = reranking_config or get_settings().reranking
        self._manager = manager
        self._embedding_function = embedding_function
        self._corpus = corpus
        self._reranker = reranker

    def retrieve(self, query: str, user_role: str | None = None) -> list[Document]:
        """
        Retrieve and optionally rerank documents for a query.

        Returns up to reranking.top_k documents (or retrieval.dense_top_k
        when reranking is disabled).
        """
        retriever = build_retriever(
            self._collection_name,
            config=self._retrieval_config,
            manager=self._manager,
            embedding_function=self._embedding_function,
            corpus=self._corpus,
            user_role=user_role,
        )
        docs: list[Document] = retriever.invoke(query)

        logger.info("Retrieved documents", query_len=len(query), count=len(docs))

        if self._reranking_config.enabled and docs:
            from src.retrieval.reranker import get_reranker
            reranker = self._reranker or get_reranker(config=self._reranking_config)
            docs = reranker.rerank(query, docs)

        return docs
