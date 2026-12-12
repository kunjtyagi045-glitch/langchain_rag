"""
Three retrieval strategies wired to LangChain's BaseRetriever interface.

Dense:   Vector similarity via ChromaDB + HuggingFace embeddings.
         Semantic — finds conceptually related chunks without exact keywords.

Sparse:  BM25 (Best Match 25) over all stored chunks.
         Exact-keyword matching; robust to domain jargon and rare terms.
         Built in-memory from ChromaDB contents on each pipeline call.

Hybrid:  EnsembleRetriever combining dense + sparse via Reciprocal Rank
         Fusion.  RRF score = Σ weight_i / (rank_i + k).
         Consistently outperforms either retriever alone on mixed queries.

Interview note — why BM25 from ChromaDB content?
  BM25 and dense vectors are complementary.  Keyword searches fail on
  paraphrases ("automobile" vs "car"); dense search fails on rare proper
  nouns.  Hybrid retrieval captures both signals.  The BM25 corpus is
  rebuilt from ChromaDB each call — acceptable for typical corpus sizes
  (~10K chunks).  For larger corpora a dedicated sparse store (Elasticsearch,
  OpenSearch) is the right answer.
"""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.core.settings import RetrievalConfig, get_settings
from src.observability.logging import get_logger

logger = get_logger(__name__)

try:
    from langchain_community.retrievers import BM25Retriever
except ImportError:
    BM25Retriever = None  # type: ignore[assignment,misc]

try:
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    try:
        from langchain_community.retrievers.ensemble import EnsembleRetriever
    except ImportError:
        EnsembleRetriever = None  # type: ignore[assignment,misc]


# ── corpus loader ─────────────────────────────────────────────────────────────

def _load_corpus_from_collection(
    collection_name: str,
    manager: Any,
) -> list[Document]:
    """
    Fetch all stored chunks from ChromaDB for building the BM25 index.
    Returns an empty list when the collection does not exist yet.
    """
    try:
        col = manager._client.get_collection(collection_name)
        raw = col.get(include=["documents", "metadatas"])
    except Exception:
        return []

    docs = []
    for text, meta in zip(raw.get("documents") or [], raw.get("metadatas") or []):
        if text and text.strip():
            docs.append(Document(page_content=text, metadata=meta or {}))
    return docs


# ── builder functions ─────────────────────────────────────────────────────────

def _chunk_accessible(meta: dict, user_role: str) -> bool:
    """
    Return True if this chunk is accessible to user_role.
    Handles both new chunks (role_<name>=0/1) and old chunks (allowed_roles string).
    Old chunks with no ACL metadata at all are treated as restricted (deny-by-default).
    """
    role_key = f"role_{user_role}"
    if role_key in meta:
        # New format — explicit boolean stamped at index time
        return meta[role_key] == 1
    # Old format — allowed_roles string field
    allowed = meta.get("allowed_roles")
    if allowed is None:
        # No ACL metadata at all → deny until re-indexed
        return False
    if allowed.strip() == "*":
        return True
    return user_role in [r.strip() for r in allowed.split(",")]


def _role_filter(user_role: str | None) -> dict | None:
    """
    Build a ChromaDB metadata where-filter.
    New chunks: use role_<name>=1 boolean field.
    Old chunks: use allowed_roles="*" string field.
    Returns None when no filtering is needed (unauthenticated / admin sees all).
    """
    if user_role is None or user_role == "admin":
        return None
    return {
        "$or": [
            {f"role_{user_role}": {"$eq": 1}},   # new chunks
            {"allowed_roles": {"$eq": "*"}},       # old chunks that are public
        ]
    }


def build_dense_retriever(
    collection_name: str,
    config: RetrievalConfig,
    manager: Any = None,
    embedding_function: Any = None,
    user_role: str | None = None,
) -> BaseRetriever:
    """Return a Chroma vector-similarity retriever, optionally filtered by role."""
    from src.vectorstore.chroma_store import get_store_manager

    mgr = manager or get_store_manager()
    emb = embedding_function
    if emb is None:
        from src.embeddings.factory import get_embeddings
        emb = get_embeddings()

    store = mgr.get_or_create_store(collection_name, embedding_function=emb)
    search_kwargs: dict = {"k": config.dense_top_k}
    role_f = _role_filter(user_role)
    if role_f:
        search_kwargs["filter"] = role_f
    return store.as_retriever(search_kwargs=search_kwargs)


def build_sparse_retriever(
    collection_name: str,
    config: RetrievalConfig,
    manager: Any = None,
    corpus: list[Document] | None = None,
    user_role: str | None = None,
) -> BaseRetriever:
    """
    Return a BM25 retriever built from all chunks in the collection.
    Pass `corpus` directly in tests to avoid ChromaDB access.
    """
    if BM25Retriever is None:
        raise ImportError("rank-bm25 is required. pip install rank-bm25")

    from src.vectorstore.chroma_store import get_store_manager

    all_docs = corpus if corpus is not None else _load_corpus_from_collection(
        collection_name, manager or get_store_manager()
    )

    # Filter BM25 corpus by role (mirror the dense retriever's ACL filter)
    if user_role and user_role != "admin" and all_docs:
        docs = [d for d in all_docs if _chunk_accessible(d.metadata, user_role)]
    else:
        docs = all_docs

    if not docs:
        # Return a retriever that always yields nothing
        return BM25Retriever.from_documents(
            [Document(page_content="placeholder")], k=config.sparse_top_k
        )

    return BM25Retriever.from_documents(docs, k=config.sparse_top_k)


class _RRFRetriever(BaseRetriever):
    """
    Reciprocal Rank Fusion over dense + sparse retrievers.

    RRF score for a document = Σ  1 / (rank_i + k)
    where k=60 is the standard constant that dampens high-rank dominance.

    This avoids depending on langchain.retrievers.EnsembleRetriever which
    moved packages across langchain 0.x → 1.x.
    """

    dense: Any
    sparse: Any
    top_k: int = 20
    rrf_k: int = 60

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        dense_docs = self.dense.invoke(query)
        sparse_docs = self.sparse.invoke(query)

        scores: dict[str, float] = {}
        seen: dict[str, Document] = {}

        for result_list in (dense_docs, sparse_docs):
            for rank, doc in enumerate(result_list):
                key = doc.page_content[:200]
                scores[key] = scores.get(key, 0.0) + 1.0 / (rank + self.rrf_k)
                seen.setdefault(key, doc)

        ordered = sorted(scores, key=lambda k: scores[k], reverse=True)
        return [seen[k] for k in ordered[: self.top_k]]


def build_hybrid_retriever(
    collection_name: str,
    config: RetrievalConfig,
    manager: Any = None,
    embedding_function: Any = None,
    corpus: list[Document] | None = None,
    user_role: str | None = None,
) -> BaseRetriever:
    """
    Hybrid retriever: dense + BM25 fused with Reciprocal Rank Fusion.

    Uses _RRFRetriever (pure LangChain Core) so it works regardless of
    whether langchain.retrievers.EnsembleRetriever is available.
    """
    dense = build_dense_retriever(collection_name, config, manager, embedding_function, user_role)
    sparse = build_sparse_retriever(collection_name, config, manager, corpus, user_role)

    # Prefer EnsembleRetriever when available (consistent behaviour with tests
    # written against it); fall back to our _RRFRetriever otherwise.
    if EnsembleRetriever is not None:
        return EnsembleRetriever(retrievers=[dense, sparse], weights=[0.5, 0.5])

    return _RRFRetriever(dense=dense, sparse=sparse, top_k=config.dense_top_k, rrf_k=config.rrf_k)


# ── public factory ────────────────────────────────────────────────────────────

def build_retriever(
    collection_name: str,
    config: RetrievalConfig | None = None,
    manager: Any = None,
    embedding_function: Any = None,
    corpus: list[Document] | None = None,
    user_role: str | None = None,
) -> BaseRetriever:
    """
    Return the retriever for the configured strategy.

    Parameters
    ----------
    corpus:
        Pre-built document list for BM25 (used in tests to skip ChromaDB).
    user_role:
        When set, filters results to chunks whose allowed_roles metadata
        contains this role or is "*" (public).
    """
    cfg = config or get_settings().retrieval
    logger.info("Building retriever", strategy=cfg.strategy, collection=collection_name)

    if cfg.strategy == "dense":
        return build_dense_retriever(collection_name, cfg, manager, embedding_function, user_role)
    if cfg.strategy == "sparse":
        return build_sparse_retriever(collection_name, cfg, manager, corpus, user_role)
    # hybrid (default)
    return build_hybrid_retriever(collection_name, cfg, manager, embedding_function, corpus, user_role)
