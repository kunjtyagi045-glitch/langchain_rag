"""
Unit tests for GenerationService.astream_generate().

Uses the same _FixedLLM and _mock_pipeline helpers as test_generation.py.
No real Redis, no real LLM, no real ChromaDB.
"""

from __future__ import annotations

import fnmatch
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.generation.rag_pipeline import GenerationService


# ── helpers (mirrors test_generation.py) ─────────────────────────────────────

class _FixedLLM(BaseChatModel):
    response: str = "Answer [1]."

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.response))]
        )

    @property
    def _llm_type(self) -> str:
        return "fixed"


def _doc(content: str) -> Document:
    return Document(
        page_content=content,
        metadata={"chunk_id": "c1", "doc_id": "d1", "filename": "file.pdf"},
    )


def _mock_pipeline(docs: list[Document]):
    from unittest.mock import MagicMock
    p = MagicMock()
    p.retrieve.return_value = docs
    return p


class _DictRedis:
    def __init__(self):
        self._data: dict[str, str] = {}

    def get(self, key):
        return self._data.get(key)

    def setex(self, key, ttl, value):
        self._data[key] = value

    def delete(self, key):
        self._data.pop(key, None)

    def keys(self, pattern):
        return [k for k in self._data if fnmatch.fnmatch(k, pattern)]


# ── helpers for collecting events ────────────────────────────────────────────

async def _collect(service: GenerationService, question: str, **kwargs) -> list[dict]:
    events = []
    async for event in service.astream_generate(question, **kwargs):
        events.append(event)
    return events


# ── basic streaming ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_stream_always_ends_with_done() -> None:
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline([_doc("ctx")]),
        llm=_FixedLLM(response="Answer."),
    )
    events = await _collect(service, "Q?")
    assert events[-1]["type"] == "done"


@pytest.mark.asyncio
async def test_stream_contains_token_events() -> None:
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline([_doc("ctx")]),
        llm=_FixedLLM(response="Hello world."),
    )
    events = await _collect(service, "Q?")
    token_events = [e for e in events if e["type"] == "token"]
    assert token_events
    full_text = "".join(e["content"] for e in token_events)
    assert "Hello world" in full_text


@pytest.mark.asyncio
async def test_stream_contains_citations_event() -> None:
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline([_doc("ctx")]),
        llm=_FixedLLM(response="Answer [1]."),
    )
    events = await _collect(service, "Q?")
    cit_events = [e for e in events if e["type"] == "citations"]
    assert len(cit_events) == 1
    assert isinstance(cit_events[0]["citations"], list)


@pytest.mark.asyncio
async def test_stream_event_order() -> None:
    """token events must all come before citations, done must be last."""
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline([_doc("ctx")]),
        llm=_FixedLLM(response="Answer [1]."),
    )
    events = await _collect(service, "Q?")
    types = [e["type"] for e in events]

    # Find positions
    last_token = max((i for i, t in enumerate(types) if t == "token"), default=-1)
    cit_pos = next((i for i, t in enumerate(types) if t == "citations"), -1)
    done_pos = types.index("done")

    assert last_token < cit_pos < done_pos


@pytest.mark.asyncio
async def test_stream_done_contains_conversation_id() -> None:
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline([]),
        llm=_FixedLLM(response="ok"),
    )
    events = await _collect(service, "Q?", conversation_id="my-cid")
    done = next(e for e in events if e["type"] == "done")
    assert done["conversation_id"] == "my-cid"


@pytest.mark.asyncio
async def test_stream_done_contains_latency() -> None:
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline([]),
        llm=_FixedLLM(response="ok"),
    )
    events = await _collect(service, "Q?")
    done = next(e for e in events if e["type"] == "done")
    assert done["latency_ms"] >= 0


# ── cache hit path ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_stream_cache_hit_skips_pipeline() -> None:
    from src.cache.exact_cache import ExactCache
    from src.generation.citation_builder import Citation
    from src.generation.rag_pipeline import GenerationResult

    redis = _DictRedis()
    cache = ExactCache(redis, ttl=60)
    cached_result = GenerationResult(
        answer="Cached answer [1].",
        citations=[
            Citation(1, "c1", "d1", "file.pdf", None, None, "excerpt", True)
        ],
        source_docs=[_doc("ctx")],
        conversation_id="old",
        latency_ms=50,
    )
    cache.set("What is RAG?", cached_result)

    pipeline = _mock_pipeline([])  # should NOT be called
    service = GenerationService(
        retrieval_pipeline=pipeline,
        llm=_FixedLLM(),
        exact_cache=cache,
    )
    events = await _collect(service, "What is RAG?")

    # Pipeline retrieve must not have been called
    pipeline.retrieve.assert_not_called()

    # First token event must carry the cached answer
    token_events = [e for e in events if e["type"] == "token"]
    assert token_events[0]["content"] == "Cached answer [1]."


@pytest.mark.asyncio
async def test_stream_cache_hit_marked_in_done() -> None:
    from src.cache.exact_cache import ExactCache
    from src.generation.citation_builder import Citation
    from src.generation.rag_pipeline import GenerationResult

    redis = _DictRedis()
    cache = ExactCache(redis, ttl=60)
    cache.set(
        "Q?",
        GenerationResult(
            answer="cached",
            citations=[Citation(1, "", "", "", None, None, "", False)],
            source_docs=[],
            conversation_id="x",
            latency_ms=10,
        ),
    )
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline([]),
        llm=_FixedLLM(),
        exact_cache=cache,
    )
    events = await _collect(service, "Q?")
    done = next(e for e in events if e["type"] == "done")
    assert done.get("cached") is True


# ── cache miss path writes to cache ──────────────────────────────────────────

@pytest.mark.asyncio
async def test_stream_miss_writes_to_exact_cache() -> None:
    from src.cache.exact_cache import ExactCache

    redis = _DictRedis()
    cache = ExactCache(redis, ttl=60)
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline([_doc("ctx")]),
        llm=_FixedLLM(response="new answer"),
        exact_cache=cache,
    )
    await _collect(service, "New question?")

    # Second call must hit the cache (pipeline not called twice)
    second_service = GenerationService(
        retrieval_pipeline=_mock_pipeline([]),
        llm=_FixedLLM(),
        exact_cache=cache,
    )
    events = await _collect(second_service, "New question?")
    done = next(e for e in events if e["type"] == "done")
    assert done.get("cached") is True


# ── memory integration ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_stream_updates_conversation_memory() -> None:
    from src.memory.conversation_store import ConversationStore

    redis = _DictRedis()
    store = ConversationStore(redis, window_size=5, ttl=3600)
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline([_doc("ctx")]),
        llm=_FixedLLM(response="Memory answer."),
        memory_store=store,
    )
    await _collect(service, "Q?", conversation_id="conv-1")

    messages = store.load_messages("conv-1")
    assert len(messages) == 2  # one HumanMessage + one AIMessage
    assert messages[0].content == "Q?"
    assert "Memory answer" in messages[1].content
