"""
Three chunking strategies backed by LangChain text splitters.

All strategies use the embedding model's own tokenizer so that
chunk_size_tokens maps directly to model input space.

Interview note — why three strategies?
  Fixed:     Fills each chunk to chunk_size_tokens regardless of paragraph
             boundaries.  Good for homogeneous text (logs, legal clauses).
  Recursive: Tries \\n\\n → \\n → space → char in order, stopping as soon
             as a split fits.  Best default for mixed documents.
  Semantic:  Embeds each sentence, cuts at similarity drops.  Topic-aware
             but slower and variable-count; use for quality comparison.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.core.settings import ChunkingConfig, get_settings
from src.observability.logging import get_logger

logger = get_logger(__name__)

# Module-level tokenizer cache (one entry per model name).
_TOKENIZER_CACHE: dict[str, Any] = {}


# ── data class ────────────────────────────────────────────────────────────────

@dataclass
class ChunkingResult:
    chunks: list[Document]
    strategy: str
    chunk_size_tokens: int
    overlap_tokens: int
    total_chunks: int
    model_name: str
    warnings: list[str] = field(default_factory=list)


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_chunk_id(doc_id: str, chunk_index: int, text: str) -> str:
    """20-hex-char deterministic ID; stable across identical re-chunking."""
    payload = f"{doc_id}:{chunk_index}:{text[:200]}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _enrich_metadata(
    chunk: Document,
    *,
    chunk_id: str,
    doc_id: str,
    chunk_index: int,
    total_chunks: int,
    source_type: str,
    filename: str,
    source_url: str | None,
    strategy: str,
    chunk_size_tokens: int,
    overlap_tokens: int,
) -> Document:
    meta = {
        **chunk.metadata,
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "source_type": source_type,
        "filename": filename,
        "strategy": strategy,
        "chunk_size_tokens": chunk_size_tokens,
        "overlap_tokens": overlap_tokens,
    }
    if source_url:
        meta["source_url"] = source_url
    return Document(page_content=chunk.page_content, metadata=meta)


# ── tokenizer loading ─────────────────────────────────────────────────────────

def _get_hf_tokenizer(model_name: str) -> Any:
    """Load (and cache) the HuggingFace tokenizer for the given model."""
    if model_name not in _TOKENIZER_CACHE:
        from transformers import AutoTokenizer
        logger.info("Loading tokenizer", model=model_name)
        _TOKENIZER_CACHE[model_name] = AutoTokenizer.from_pretrained(model_name)
    return _TOKENIZER_CACHE[model_name]


# ── splitter builders ─────────────────────────────────────────────────────────

def _build_fixed_splitter(
    config: ChunkingConfig, tokenizer: Any
) -> RecursiveCharacterTextSplitter:
    """
    Fixed-size: space and char separators only.
    Packs tokens without respecting paragraph/sentence structure.

    We build the splitter with a custom length_function instead of calling
    from_huggingface_tokenizer() because that classmethod imports
    transformers.tokenization_utils_base to validate the tokenizer type,
    which breaks tests that inject a lightweight mock tokenizer.
    """
    def _tok_len(text: str) -> int:
        return len(tokenizer.encode(text))

    return RecursiveCharacterTextSplitter(
        length_function=_tok_len,
        chunk_size=config.chunk_size_tokens,
        chunk_overlap=config.overlap_tokens,
        separators=[" ", ""],
        add_start_index=True,
    )


def _build_recursive_splitter(
    config: ChunkingConfig, tokenizer: Any
) -> RecursiveCharacterTextSplitter:
    """
    Recursive: paragraph → newline → space → char (LangChain default order).
    Preserves natural text structure where possible.
    """
    def _tok_len(text: str) -> int:
        return len(tokenizer.encode(text))

    return RecursiveCharacterTextSplitter(
        length_function=_tok_len,
        chunk_size=config.chunk_size_tokens,
        chunk_overlap=config.overlap_tokens,
        add_start_index=True,
    )


def _build_semantic_splitter(config: ChunkingConfig, embeddings: Any) -> Any:
    """
    Semantic: embeds every sentence, cuts at cosine-distance percentile drops.
    Requires langchain-experimental.
    """
    try:
        from langchain_experimental.text_splitter import SemanticChunker
    except ImportError as exc:
        raise ImportError(
            "langchain-experimental is required for semantic chunking. "
            "pip install langchain-experimental"
        ) from exc

    return SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=config.semantic_breakpoint_percentile,
    )


# ── public API ────────────────────────────────────────────────────────────────

def chunk_documents(
    docs: list[Document],
    doc_id: str,
    source_type: str,
    filename: str,
    chunking_config: ChunkingConfig,
    embedding_model_name: str,
    source_url: str | None = None,
    tokenizer: Any = None,
) -> ChunkingResult:
    """
    Split and enrich a list of LangChain Documents.

    Parameters
    ----------
    tokenizer:
        Pre-built tokenizer for testing.  When None the embedding model's
        HuggingFace tokenizer is loaded from the HF Hub cache.
    """
    if not docs:
        return ChunkingResult(
            chunks=[],
            strategy=chunking_config.strategy,
            chunk_size_tokens=chunking_config.chunk_size_tokens,
            overlap_tokens=chunking_config.overlap_tokens,
            total_chunks=0,
            model_name=embedding_model_name,
        )

    strategy = chunking_config.strategy

    if strategy == "semantic":
        from src.embeddings.factory import get_embeddings
        splitter = _build_semantic_splitter(chunking_config, get_embeddings())
    else:
        tok = tokenizer or _get_hf_tokenizer(embedding_model_name)
        splitter = (
            _build_fixed_splitter(chunking_config, tok)
            if strategy == "fixed"
            else _build_recursive_splitter(chunking_config, tok)
        )

    raw_chunks: list[Document] = splitter.create_documents(
        [d.page_content for d in docs],
        metadatas=[d.metadata for d in docs],
    )

    # Drop chunks that became empty after splitting
    raw_chunks = [c for c in raw_chunks if c.page_content.strip()]

    total = len(raw_chunks)
    enriched: list[Document] = []
    for idx, chunk in enumerate(raw_chunks):
        chunk_id = _make_chunk_id(doc_id, idx, chunk.page_content)
        enriched.append(
            _enrich_metadata(
                chunk,
                chunk_id=chunk_id,
                doc_id=doc_id,
                chunk_index=idx,
                total_chunks=total,
                source_type=source_type,
                filename=filename,
                source_url=source_url,
                strategy=strategy,
                chunk_size_tokens=chunking_config.chunk_size_tokens,
                overlap_tokens=chunking_config.overlap_tokens,
            )
        )

    logger.info(
        "Chunking complete",
        doc_id=doc_id,
        strategy=strategy,
        total_chunks=total,
    )
    return ChunkingResult(
        chunks=enriched,
        strategy=strategy,
        chunk_size_tokens=chunking_config.chunk_size_tokens,
        overlap_tokens=chunking_config.overlap_tokens,
        total_chunks=total,
        model_name=embedding_model_name,
    )
