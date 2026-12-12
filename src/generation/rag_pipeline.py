"""
RAG generation pipeline — LCEL chain + GenerationService.

Caching and memory layers (all optional / injectable):
  exact_cache    — O(1) hash lookup; skips retrieval + LLM entirely on hit
  semantic_cache — cosine-similarity lookup; catches paraphrases
  memory_store   — Redis-backed ConversationStore; injects prior turns as
                   chat_history into the prompt

Flow on a cache miss:
  1. Load chat_history from ConversationStore (empty list if no memory)
  2. Retrieve source_docs via RetrievalPipeline
  3. Run LCEL chain: context + question + chat_history → LLM → str answer
  4. Build citations from source_docs + answer
  5. Write result to exact + semantic cache
  6. Append Q/A exchange to ConversationStore

LCEL chain (with memory):
  {"context": ..., "question": ..., "chat_history": [...]}
  → RAG_PROMPT_WITH_MEMORY  → LLM  → StrOutputParser()  → str

Interview note — LCEL vs plain Python:
  LCEL makes the data-flow explicit and supports streaming (.stream),
  async (.ainvoke), batching (.batch), and LangSmith tracing transparently.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncGenerator

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from src.generation.citation_builder import Citation, build_citations
from src.generation.prompts import (
    RAG_PROMPT,
    RAG_PROMPT_WITH_MEMORY,
    build_role_prompt,
    build_role_prompt_with_memory,
    format_context,
)
from src.observability.logging import get_logger

logger = get_logger(__name__)


# ── result type ───────────────────────────────────────────────────────────────

@dataclass
class GenerationResult:
    answer: str
    citations: list[Citation]
    source_docs: list[Any]
    conversation_id: str
    latency_ms: int
    tokens_used: int = 0

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "citations": [dataclasses.asdict(c) for c in self.citations],
            "source_docs": [
                {"page_content": d.page_content, "metadata": d.metadata}
                for d in self.source_docs
            ],
            "conversation_id": self.conversation_id,
            "latency_ms": self.latency_ms,
            "tokens_used": self.tokens_used,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GenerationResult":
        return cls(
            answer=data["answer"],
            citations=[Citation(**c) for c in data["citations"]],
            source_docs=[
                Document(page_content=d["page_content"], metadata=d["metadata"])
                for d in data["source_docs"]
            ],
            conversation_id=data["conversation_id"],
            latency_ms=data["latency_ms"],
            tokens_used=data.get("tokens_used", 0),
        )


# ── LCEL chain builder ────────────────────────────────────────────────────────

def build_answer_chain(llm: Any, with_memory: bool = False, role: str | None = None):
    """
    Build a stateless LCEL answer chain.

    Input:  {"question": str, "source_docs": list[Document],
             "chat_history": list[BaseMessage]}   (chat_history only when with_memory)
    Output: str (the generated answer)
    """
    if role:
        prompt = build_role_prompt_with_memory(role) if with_memory else build_role_prompt(role)
    else:
        prompt = RAG_PROMPT_WITH_MEMORY if with_memory else RAG_PROMPT

    input_map: dict[str, Any] = {
        "context": RunnableLambda(lambda x: format_context(x["source_docs"])),
        "question": RunnableLambda(lambda x: x["question"]),
    }
    if with_memory:
        input_map["chat_history"] = RunnableLambda(
            lambda x: x.get("chat_history", [])
        )

    return input_map | prompt | llm | StrOutputParser()


# ── service ───────────────────────────────────────────────────────────────────

class GenerationService:
    """
    Orchestrates: cache check → retrieve → generate → citations → cache write.

    All optional components (cache layers, memory store) can be injected for
    testing.  When None, the corresponding feature is silently skipped.
    """

    def __init__(
        self,
        retrieval_pipeline: Any,
        llm: Any = None,
        exact_cache: Any = None,
        semantic_cache: Any = None,
        memory_store: Any = None,
    ) -> None:
        self._pipeline = retrieval_pipeline
        self._llm = llm
        self._exact_cache = exact_cache
        self._semantic_cache = semantic_cache
        self._memory_store = memory_store

    def _get_llm(self) -> Any:
        if self._llm is not None:
            return self._llm
        from src.generation.llm_factory import get_llm
        return get_llm()

    # ── sync ──────────────────────────────────────────────────────────────────

    def generate(
        self, question: str, conversation_id: str | None = None
    ) -> GenerationResult:
        t0 = time.monotonic()
        conv_id = conversation_id or str(uuid.uuid4())

        # Cache checks (fastest first)
        if self._exact_cache:
            cached = self._exact_cache.get(question)
            if cached:
                cached.conversation_id = conv_id
                return cached

        if self._semantic_cache:
            cached = self._semantic_cache.get(question)
            if cached:
                cached.conversation_id = conv_id
                return cached

        # Memory
        chat_history = []
        if self._memory_store:
            chat_history = self._memory_store.load_messages(conv_id)

        # Retrieve + generate
        source_docs = self._pipeline.retrieve(question)
        logger.info("Context retrieved", doc_count=len(source_docs))

        with_memory = bool(self._memory_store)
        chain = build_answer_chain(self._get_llm(), with_memory=with_memory)
        answer: str = chain.invoke({
            "question": question,
            "source_docs": source_docs,
            "chat_history": chat_history,
        })

        citations = build_citations(source_docs, answer)
        latency = int((time.monotonic() - t0) * 1000)

        result = GenerationResult(
            answer=answer,
            citations=citations,
            source_docs=source_docs,
            conversation_id=conv_id,
            latency_ms=latency,
        )

        if self._exact_cache:
            self._exact_cache.set(question, result)
        if self._semantic_cache:
            self._semantic_cache.set(question, result)
        if self._memory_store:
            self._memory_store.add_exchange(conv_id, question, answer)

        logger.info("Generation complete", latency_ms=latency, citations=len(citations))
        return result

    # ── async ─────────────────────────────────────────────────────────────────

    async def agenerate(
        self, question: str, conversation_id: str | None = None
    ) -> GenerationResult:
        t0 = time.monotonic()
        conv_id = conversation_id or str(uuid.uuid4())

        # Exact cache — O(1), cheap to run inline
        if self._exact_cache:
            cached = self._exact_cache.get(question)
            if cached:
                cached.conversation_id = conv_id
                return cached

        # Semantic cache — involves embedding; run in thread
        if self._semantic_cache:
            cached = await asyncio.to_thread(self._semantic_cache.get, question)
            if cached:
                cached.conversation_id = conv_id
                return cached

        # Memory
        chat_history = []
        if self._memory_store:
            chat_history = await asyncio.to_thread(
                self._memory_store.load_messages, conv_id
            )

        # Retrieve (sync ChromaDB + BM25 — wrap in thread)
        source_docs = await asyncio.to_thread(self._pipeline.retrieve, question)
        logger.info("Context retrieved", doc_count=len(source_docs))

        with_memory = bool(self._memory_store)
        chain = build_answer_chain(self._get_llm(), with_memory=with_memory)
        answer: str = await chain.ainvoke({
            "question": question,
            "source_docs": source_docs,
            "chat_history": chat_history,
        })

        citations = build_citations(source_docs, answer)
        latency = int((time.monotonic() - t0) * 1000)

        result = GenerationResult(
            answer=answer,
            citations=citations,
            source_docs=source_docs,
            conversation_id=conv_id,
            latency_ms=latency,
        )

        if self._exact_cache:
            self._exact_cache.set(question, result)
        if self._semantic_cache:
            await asyncio.to_thread(self._semantic_cache.set, question, result)
        if self._memory_store:
            await asyncio.to_thread(
                self._memory_store.add_exchange, conv_id, question, answer
            )

        logger.info("Generation complete", latency_ms=latency, citations=len(citations))
        return result

    # ── streaming ─────────────────────────────────────────────────────────────

    async def astream_generate(
        self,
        question: str,
        conversation_id: str | None = None,
        user_role: str | None = None,
    ) -> AsyncGenerator[dict, None]:
        """
        Async generator that yields SSE-ready dicts.

        Event types
          {"type": "token",     "content": "..."}  — one per LLM output chunk
          {"type": "citations", "citations": [...]} — full citation list at end
          {"type": "done",      "conversation_id": "...", "latency_ms": 123}
          {"type": "error",     "message": "..."}   — on exception

        Interview note — why stream tokens, send citations at the end?
          Citations require the full answer text (to parse [n] markers).
          Tokens arrive from the LLM one by one.  Collecting the full text
          during streaming and emitting citations as a final event lets the
          frontend render tokens in real-time while still showing source cards.
        """
        t0 = time.monotonic()
        conv_id = conversation_id or str(uuid.uuid4())

        # Cache hit — stream full answer as one token event
        # Cache key includes role so different personas don't share cached answers
        cache_key = f"{user_role or 'guest'}::{question}"
        if self._exact_cache:
            cached = self._exact_cache.get(cache_key)
            if cached:
                cached.conversation_id = conv_id
                yield {"type": "token", "content": cached.answer}
                yield {
                    "type": "citations",
                    "citations": [dataclasses.asdict(c) for c in cached.citations],
                }
                yield {
                    "type": "done",
                    "conversation_id": conv_id,
                    "latency_ms": int((time.monotonic() - t0) * 1000),
                    "cached": True,
                }
                return

        # Memory + retrieval
        chat_history = []
        if self._memory_store:
            chat_history = await asyncio.to_thread(
                self._memory_store.load_messages, conv_id
            )

        source_docs = await asyncio.to_thread(self._pipeline.retrieve, question, user_role)

        # Stream LLM tokens
        with_memory = bool(self._memory_store)
        chain = build_answer_chain(self._get_llm(), with_memory=with_memory, role=user_role)

        full_answer = ""
        try:
            async for chunk in chain.astream({
                "question": question,
                "source_docs": source_docs,
                "chat_history": chat_history,
            }):
                full_answer += chunk
                yield {"type": "token", "content": chunk}
        except Exception as exc:
            logger.error("Streaming generation failed", error=str(exc))
            yield {"type": "error", "message": str(exc)}
            return

        # Post-stream: citations, cache write, memory update
        citations = build_citations(source_docs, full_answer)
        latency = int((time.monotonic() - t0) * 1000)

        yield {
            "type": "citations",
            "citations": [dataclasses.asdict(c) for c in citations],
        }
        yield {"type": "done", "conversation_id": conv_id, "latency_ms": latency, "cached": False}

        stream_result = GenerationResult(
            answer=full_answer,
            citations=citations,
            source_docs=source_docs,
            conversation_id=conv_id,
            latency_ms=latency,
        )
        if self._exact_cache:
            self._exact_cache.set(cache_key, stream_result)
        if self._semantic_cache:
            await asyncio.to_thread(self._semantic_cache.set, cache_key, stream_result)
        if self._memory_store:
            await asyncio.to_thread(
                self._memory_store.add_exchange, conv_id, question, full_answer
            )
