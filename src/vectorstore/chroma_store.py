"""
ChromaDB vector store manager.

Design decisions:

Collection naming
  Each (strategy, chunk_size, overlap, model) tuple gets its own collection:
    rag-{strategy}-{chunk_size}-{overlap}-{model_short}
  Changing any config param creates a new collection rather than corrupting
  the existing one.  This makes config migrations explicit and reversible.

Client injection
  The chromadb client is passed in rather than created internally.  Production
  code passes PersistentClient; tests pass EphemeralClient (in-memory, no disk).

LangChain Chroma vs. raw chromadb
  langchain_chroma.Chroma wraps the raw client and delegates embedding to our
  singleton HuggingFaceEmbeddings instance, keeping embedding calls centralised.

Upsert semantics
  Chunk IDs are deterministic (Phase 3).  For initial indexing we call
  add_documents(); for reindexing we delete-then-add.  ChromaDB's add() raises
  on duplicate IDs, so the delete step is mandatory before reindexing.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.documents import Document

from src.core.settings import ChunkingConfig, VectorDatabaseConfig, get_settings
from src.observability.logging import get_logger

logger = get_logger(__name__)

try:
    from langchain_chroma import Chroma
    import chromadb
except ImportError:
    Chroma = None  # type: ignore[assignment,misc]
    chromadb = None  # type: ignore[assignment]


# ── naming ────────────────────────────────────────────────────────────────────

def collection_name_for(
    chunking: ChunkingConfig,
    model: str,
) -> str:
    """
    Return a deterministic, ChromaDB-safe collection name.

    ChromaDB names must match ^[a-zA-Z0-9_-]{3,63}$ and must not start/end
    with a hyphen.
    """
    model_short = re.sub(r"[^a-zA-Z0-9_-]", "-", model.split("/")[-1])[:20]
    name = f"rag-{chunking.strategy}-{chunking.chunk_size_tokens}-{chunking.overlap_tokens}-{model_short}"
    return name[:63]


# ── client factory ────────────────────────────────────────────────────────────

def _make_persistent_client(config: VectorDatabaseConfig) -> Any:
    if chromadb is None:
        raise ImportError("chromadb is not installed. pip install chromadb")
    return chromadb.PersistentClient(path=config.persist_directory)


# ── store manager ─────────────────────────────────────────────────────────────

class ChromaStoreManager:
    """
    Thin manager that owns a ChromaDB client and vends per-collection Chroma
    instances.  One manager per process; collections are cached after first use.
    """

    def __init__(
        self,
        client: Any = None,
        config: VectorDatabaseConfig | None = None,
    ) -> None:
        cfg = config or get_settings().vector_database
        self._client = client or _make_persistent_client(cfg)
        self._distance_metric = cfg.distance_metric
        self._stores: dict[str, Any] = {}

    def _distance_to_hnsw(self) -> str:
        return {"cosine": "cosine", "l2": "l2", "ip": "ip"}[self._distance_metric]

    def get_or_create_store(
        self,
        collection_name: str,
        embedding_function: Any = None,
    ) -> Any:
        """Return (and cache) a LangChain Chroma instance for the given collection."""
        if collection_name not in self._stores:
            if Chroma is None:
                raise ImportError("langchain-chroma is not installed. pip install langchain-chroma")
            if embedding_function is None:
                from src.embeddings.factory import get_embeddings
                embedding_function = get_embeddings()

            self._stores[collection_name] = Chroma(
                client=self._client,
                collection_name=collection_name,
                embedding_function=embedding_function,
                collection_metadata={"hnsw:space": self._distance_to_hnsw()},
            )
            logger.info("ChromaDB collection ready", collection=collection_name)
        return self._stores[collection_name]

    # ── write operations ──────────────────────────────────────────────────────

    def add_chunks(
        self,
        chunks: list[Document],
        collection_name: str,
        embedding_function: Any = None,
    ) -> int:
        """Add chunks to ChromaDB; returns the number added."""
        if not chunks:
            return 0
        store = self.get_or_create_store(collection_name, embedding_function)
        ids = [c.metadata["chunk_id"] for c in chunks]
        store.add_documents(chunks, ids=ids)
        logger.info("Chunks added", collection=collection_name, count=len(chunks))
        return len(chunks)

    def delete_by_doc_id(self, doc_id: str, collection_name: str) -> int:
        """Delete all vectors belonging to doc_id; returns count deleted."""
        # Use the raw chromadb collection directly — langchain-chroma's
        # internal attribute name changed between versions, so going through
        # the LangChain wrapper for delete/query is fragile.
        try:
            col = self._client.get_collection(collection_name)
        except Exception:
            return 0  # collection doesn't exist yet
        result = col.get(where={"doc_id": doc_id})
        ids: list[str] = result.get("ids", [])
        if ids:
            col.delete(ids=ids)
            logger.info("Chunks deleted", collection=collection_name, doc_id=doc_id, count=len(ids))
        return len(ids)

    # ── read operations ───────────────────────────────────────────────────────

    def similarity_search_with_score(
        self,
        query: str,
        collection_name: str,
        k: int = 20,
        embedding_function: Any = None,
    ) -> list[tuple[Document, float]]:
        """Return (Document, relevance_score) pairs; score in [0, 1] (higher = better)."""
        store = self.get_or_create_store(collection_name, embedding_function)
        return store.similarity_search_with_relevance_scores(query, k=k)

    def get_chunk_count(self, collection_name: str) -> int:
        """Return total number of vectors in the collection."""
        try:
            return self._client.get_collection(collection_name).count()
        except Exception:
            return 0

    def collection_exists(self, collection_name: str) -> bool:
        """Check if the named ChromaDB collection already exists."""
        try:
            names = [c.name for c in self._client.list_collections()]
            return collection_name in names
        except Exception:
            return False


# ── process-level singleton ───────────────────────────────────────────────────

_manager: ChromaStoreManager | None = None


def get_store_manager(client: Any = None) -> ChromaStoreManager:
    """Return the application-wide ChromaStoreManager singleton."""
    global _manager
    if _manager is None:
        _manager = ChromaStoreManager(client=client)
    return _manager


def reset_store_manager() -> None:
    """Reset the singleton — for testing only."""
    global _manager
    _manager = None
