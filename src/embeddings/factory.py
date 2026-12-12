"""
Single-process HuggingFaceEmbeddings singleton.

Interview note — why a singleton?
  SentenceTransformer initialization takes ~1 s and loads ~100 MB into RAM.
  Creating a fresh instance per request would dominate latency.
  One instance is created at first use and reused for all embed calls.

  In a multi-worker deployment each worker process holds its own copy
  (no shared memory between processes).  For high-throughput production
  replace with a dedicated embedding service (e.g. text-embeddings-inference).
"""

from __future__ import annotations

import threading
from typing import Any

# langchain_huggingface pulls in sentence-transformers + torch (~2 GB).
# A try/except lets the module load in test environments where those packages
# are not yet installed; tests that mock this class replace the None sentinel
# with their mock at the module-namespace level, which is where the patch
# target ("src.embeddings.factory.HuggingFaceEmbeddings") must live.
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    HuggingFaceEmbeddings = None  # type: ignore[assignment,misc]

from src.core.errors import ConfigurationError  # noqa: F401 — keep re-export
from src.core.settings import EmbeddingConfig, get_settings
from src.observability.logging import get_logger

logger = get_logger(__name__)

# Double-checked locking so the model is only loaded once even under
# concurrent async startup calls.
_embeddings: HuggingFaceEmbeddings | None = None
_embedding_dim: int | None = None
_max_seq_length: int | None = None
_lock = threading.Lock()

EXPECTED_DIM: int = 384  # all-MiniLM-L6-v2


# ── singleton access ──────────────────────────────────────────────────────────

def get_embeddings(config: EmbeddingConfig | None = None) -> Any:
    """Return (and lazily create) the application-wide embedding singleton."""
    global _embeddings
    if _embeddings is None:
        with _lock:
            if _embeddings is None:
                if HuggingFaceEmbeddings is None:
                    raise ImportError(
                        "langchain-huggingface is not installed. "
                        "pip install langchain-huggingface"
                    )
                cfg = config or get_settings().embedding
                logger.info("Loading embedding model", model=cfg.model, device=cfg.device)
                _embeddings = HuggingFaceEmbeddings(
                    model_name=cfg.model,
                    model_kwargs={"device": cfg.device},
                    encode_kwargs={"normalize_embeddings": cfg.normalize},
                )
                logger.info("Embedding model ready", model=cfg.model)
    return _embeddings


def get_embedding_dim() -> int:
    """
    Return the actual embedding dimension.
    Logs a warning when it differs from EXPECTED_DIM (384 for all-MiniLM-L6-v2).
    """
    global _embedding_dim
    if _embedding_dim is None:
        emb = get_embeddings()
        test_vec = emb.embed_query("dimension check")
        _embedding_dim = len(test_vec)
        if _embedding_dim != EXPECTED_DIM:
            logger.warning(
                "Embedding dimension mismatch",
                expected=EXPECTED_DIM,
                actual=_embedding_dim,
                model=get_settings().embedding.model,
            )
    return _embedding_dim


def get_max_seq_length() -> int:
    """Read the model's maximum input sequence length (tokens)."""
    global _max_seq_length
    if _max_seq_length is None:
        emb = get_embeddings()
        # HuggingFaceEmbeddings stores the SentenceTransformer as `.client`
        _max_seq_length = emb.client.max_seq_length
    return _max_seq_length


# ── embed helpers ─────────────────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of passage strings."""
    if not texts:
        return []
    return get_embeddings().embed_documents(texts)


def embed_query(text: str) -> list[float]:
    """Embed a single query string (uses query-specific encode path)."""
    return get_embeddings().embed_query(text)


# ── validation ────────────────────────────────────────────────────────────────

def validate_chunk_lengths(
    chunks: list[Any],
    max_tokens: int | None = None,
    tokenizer: Any = None,
) -> list[str]:
    """
    Return warning strings for any chunk that exceeds the model's max sequence
    length.  Does NOT truncate — the caller decides how to handle oversized input.

    Parameters
    ----------
    tokenizer:
        Pre-built tokenizer.  When None, the embedding model's HF tokenizer
        is loaded.  Pass a mock in tests to avoid model downloads.
    """
    limit = max_tokens or get_max_seq_length()

    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(get_settings().embedding.model)

    warnings: list[str] = []
    for chunk in chunks:
        text = chunk.page_content if hasattr(chunk, "page_content") else str(chunk)
        token_count = len(tokenizer.encode(text, add_special_tokens=True))
        if token_count > limit:
            chunk_id = (
                chunk.metadata.get("chunk_id", "?")
                if hasattr(chunk, "metadata")
                else "?"
            )
            warnings.append(
                f"Chunk {chunk_id} has {token_count} tokens "
                f"(limit {limit}) — may be truncated during embedding."
            )
    return warnings


# ── test helper ───────────────────────────────────────────────────────────────

def reset_singleton() -> None:
    """Reset all cached state.  For testing only."""
    global _embeddings, _embedding_dim, _max_seq_length
    _embeddings = None
    _embedding_dim = None
    _max_seq_length = None
