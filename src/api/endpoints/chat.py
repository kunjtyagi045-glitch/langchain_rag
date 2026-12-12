"""
Chat endpoints — question answering with citations.

POST   /api/v1/chat                           — sync, returns full GenerationResult
POST   /api/v1/chat/stream                    — SSE streaming
GET    /api/v1/chat/conversations/{id}        — conversation history
DELETE /api/v1/chat/conversations/{id}        — clear conversation

SSE event format:
  data: {"type": "token",     "content": "..."}\n\n
  data: {"type": "citations", "citations": [...]}\n\n
  data: {"type": "done",      "conversation_id": "...", "latency_ms": N}\n\n
  data: {"type": "error",     "message": "..."}\n\n

Interview note — why both sync and stream?
  Sync is simpler for batch clients; stream gives perceived-faster responses
  because the first token from DeepSeek arrives in < 1 s even when the full
  answer takes 10 s.
"""

from __future__ import annotations

import json
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.database.models import User
from src.security.dependencies import get_optional_user

from src.core.dependencies import get_settings_dep
from src.core.settings import Settings
from src.database.connection import get_db
from src.observability.logging import get_logger

router = APIRouter()
logger = get_logger(__name__)


# ── request / response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: str | None = None


class CitationOut(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None
    source_url: str | None
    excerpt: str
    is_cited: bool


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    conversation_id: str
    latency_ms: int


class ConversationMessage(BaseModel):
    role: str   # "human" | "ai"
    content: str


class ConversationHistory(BaseModel):
    conversation_id: str
    messages: list[ConversationMessage]


# ── shared service factory ────────────────────────────────────────────────────

def _build_service(settings: Settings):
    """Wire retrieval + cache + memory into a GenerationService."""
    from src.vectorstore.chroma_store import collection_name_for
    from src.retrieval.pipeline import RetrievalPipeline
    from src.generation.rag_pipeline import GenerationService
    from src.cache.redis_client import get_redis_client
    from src.cache.exact_cache import ExactCache
    from src.cache.semantic_cache import SemanticCache
    from src.memory.conversation_store import ConversationStore
    from src.embeddings.factory import get_embeddings

    collection_name = collection_name_for(settings.chunking, settings.embedding.model)
    retrieval_pipeline = RetrievalPipeline(
        collection_name=collection_name,
        retrieval_config=settings.retrieval,
        reranking_config=settings.reranking,
    )

    redis = get_redis_client(settings)
    exact_cache = None
    semantic_cache = None
    memory_store = None

    if redis and settings.cache.enabled:
        if settings.cache.exact_enabled:
            exact_cache = ExactCache(redis)
        if settings.cache.semantic_enabled:
            try:
                semantic_cache = SemanticCache(redis, get_embeddings())
            except Exception as exc:
                logger.warning("Semantic cache init skipped", error=str(exc))
        memory_store = ConversationStore(redis)

    return GenerationService(
        retrieval_pipeline=retrieval_pipeline,
        exact_cache=exact_cache,
        semantic_cache=semantic_cache,
        memory_store=memory_store,
    )


# ── sync endpoint ─────────────────────────────────────────────────────────────

@router.post("", response_model=ChatResponse, summary="Ask a question (sync)")
async def chat(
    request: ChatRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> ChatResponse:
    """
    Ask a question against the indexed document corpus.
    Returns a generated answer with inline [n] citations and source metadata.
    """
    service = _build_service(settings)
    try:
        result = await service.agenerate(
            request.question,
            conversation_id=request.conversation_id,
        )
    except Exception as exc:
        logger.error("Generation failed", error=str(exc))
        raise HTTPException(status_code=503, detail=f"Generation failed: {exc}")

    return ChatResponse(
        answer=result.answer,
        citations=[CitationOut(**c.__dict__) for c in result.citations],
        conversation_id=result.conversation_id,
        latency_ms=result.latency_ms,
    )


# ── streaming endpoint ────────────────────────────────────────────────────────

@router.post("/stream", summary="Ask a question (SSE streaming)")
async def stream_chat(
    request: ChatRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
    current_user: User | None = Depends(get_optional_user),
) -> StreamingResponse:
    """
    Ask a question and receive the answer token-by-token via Server-Sent Events.
    Role is read from the JWT (optional — unauthenticated requests get guest persona).
    """
    user_role = current_user.role if current_user else "guest"
    service = _build_service(settings)

    async def _event_stream() -> AsyncGenerator[str, None]:
        try:
            async for event in service.astream_generate(
                request.question,
                conversation_id=request.conversation_id,
                user_role=user_role,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            logger.error("SSE stream failed", error=str(exc))
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ── conversation endpoints ────────────────────────────────────────────────────

@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationHistory,
    summary="Get conversation history",
)
async def get_conversation(
    conversation_id: str,
    settings: Settings = Depends(get_settings_dep),
) -> ConversationHistory:
    from src.cache.redis_client import get_redis_client
    from src.memory.conversation_store import ConversationStore
    from langchain_core.messages import HumanMessage

    redis = get_redis_client(settings)
    if not redis:
        raise HTTPException(status_code=503, detail="Redis unavailable")

    store = ConversationStore(redis)
    if not store.exists(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")

    messages = store.load_messages(conversation_id)
    return ConversationHistory(
        conversation_id=conversation_id,
        messages=[
            ConversationMessage(
                role="human" if isinstance(m, HumanMessage) else "ai",
                content=m.content,
            )
            for m in messages
        ],
    )


@router.delete(
    "/conversations/{conversation_id}",
    status_code=204,
    summary="Clear conversation history",
)
async def delete_conversation(
    conversation_id: str,
    settings: Settings = Depends(get_settings_dep),
) -> None:
    from src.cache.redis_client import get_redis_client
    from src.memory.conversation_store import ConversationStore

    redis = get_redis_client(settings)
    if not redis:
        raise HTTPException(status_code=503, detail="Redis unavailable")

    ConversationStore(redis).clear(conversation_id)
