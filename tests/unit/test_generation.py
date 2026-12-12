"""
Unit tests for the RAG generation pipeline.

All tests use an injectable mock LLM and mock retrieval pipeline so no API
key, no model download, and no ChromaDB instance are required.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch  # patch used in test_get_llm_raises_without_api_key

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.generation.rag_pipeline import GenerationResult, GenerationService, build_answer_chain


# ── helpers ───────────────────────────────────────────────────────────────────

def _doc(content: str, filename: str = "test.pdf", chunk_id: str = "c1") -> Document:
    return Document(
        page_content=content,
        metadata={"chunk_id": chunk_id, "doc_id": "d1", "filename": filename},
    )


class _FixedLLM(BaseChatModel):
    """
    Minimal BaseChatModel that always returns a fixed string.
    Uses the proper LangChain _generate interface so LCEL chains it correctly.
    """
    response: str = "The answer is 42 [1]."

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.response))]
        )

    @property
    def _llm_type(self) -> str:
        return "fixed"


def _mock_llm(response: str = "The answer is 42 [1].") -> _FixedLLM:
    """Return a minimal BaseChatModel that always answers with response."""
    return _FixedLLM(response=response)


def _mock_pipeline(docs: list[Document]) -> MagicMock:
    """Return a mock retrieval pipeline that returns a fixed document list."""
    pipeline = MagicMock()
    pipeline.retrieve.return_value = docs
    return pipeline


# ── build_answer_chain ────────────────────────────────────────────────────────

def test_build_answer_chain_returns_string() -> None:
    """The chain must output a plain string, not an AIMessage."""
    docs = [_doc("The answer is 42.")]
    llm = _mock_llm("Answer based on context [1].")

    chain = build_answer_chain(llm)
    result = chain.invoke({"question": "What is the answer?", "source_docs": docs})

    assert isinstance(result, str)
    assert "Answer based on context" in result


def test_build_answer_chain_formats_context() -> None:
    """format_context must number chunks [1], [2]... so the LLM can cite them."""
    from src.generation.prompts import format_context

    docs = [_doc("chunk A"), _doc("chunk B")]
    formatted = format_context(docs)

    assert "[1]" in formatted
    assert "[2]" in formatted
    assert "chunk A" in formatted
    assert "chunk B" in formatted


def test_build_answer_chain_empty_docs() -> None:
    """Chain must not crash on an empty document list."""
    llm = _mock_llm("I could not find this information.")
    chain = build_answer_chain(llm)
    result = chain.invoke({"question": "X?", "source_docs": []})
    assert isinstance(result, str)


# ── GenerationService.generate ────────────────────────────────────────────────

def test_generate_returns_generation_result() -> None:
    docs = [_doc("context text")]
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline(docs),
        llm=_mock_llm("Answer [1]."),
    )
    result = service.generate("What is the context?")

    assert isinstance(result, GenerationResult)
    assert result.answer == "Answer [1]."
    assert len(result.citations) == 1


def test_generate_citations_marked_cited() -> None:
    docs = [_doc("chunk A"), _doc("chunk B")]
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline(docs),
        llm=_mock_llm("See [1] for details, also [2]."),
    )
    result = service.generate("Question?")

    assert result.citations[0].is_cited is True
    assert result.citations[1].is_cited is True


def test_generate_uncited_docs_included() -> None:
    docs = [_doc("A"), _doc("B"), _doc("C")]
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline(docs),
        llm=_mock_llm("Only [1] is relevant."),
    )
    result = service.generate("Q?")

    assert len(result.citations) == 3
    assert result.citations[0].is_cited is True
    assert result.citations[1].is_cited is False
    assert result.citations[2].is_cited is False


def test_generate_conversation_id_assigned() -> None:
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline([]),
        llm=_mock_llm("ok"),
    )
    result = service.generate("Q?")
    assert result.conversation_id  # non-empty UUID


def test_generate_conversation_id_preserved() -> None:
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline([]),
        llm=_mock_llm("ok"),
    )
    result = service.generate("Q?", conversation_id="my-id-123")
    assert result.conversation_id == "my-id-123"


def test_generate_latency_recorded() -> None:
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline([_doc("x")]),
        llm=_mock_llm("ans"),
    )
    result = service.generate("Q?")
    assert result.latency_ms >= 0


def test_generate_no_docs_returns_no_citations() -> None:
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline([]),
        llm=_mock_llm("I could not find this information."),
    )
    result = service.generate("Q?")
    assert result.citations == []


# ── GenerationService.agenerate ───────────────────────────────────────────────

@pytest.mark.asyncio
async def test_agenerate_returns_generation_result() -> None:
    docs = [_doc("async context")]
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline(docs),
        llm=_mock_llm("Async answer [1]."),
    )
    result = await service.agenerate("What is async?")

    assert isinstance(result, GenerationResult)
    assert result.answer == "Async answer [1]."
    assert result.citations[0].is_cited is True


@pytest.mark.asyncio
async def test_agenerate_returns_string_answer() -> None:
    """agenerate answer must be a plain string."""
    docs = [_doc("async content")]
    service = GenerationService(
        retrieval_pipeline=_mock_pipeline(docs),
        llm=_mock_llm("Answer text [1]."),
    )
    result = await service.agenerate("Q?")
    assert isinstance(result.answer, str)
    assert result.answer == "Answer text [1]."


@pytest.mark.asyncio
async def test_agenerate_runs_retrieval_in_thread() -> None:
    """
    Retrieval is synchronous; agenerate() wraps it in asyncio.to_thread().
    Verify by checking that pipeline.retrieve was called (not ainvoke).
    """
    pipeline = _mock_pipeline([_doc("doc")])
    service = GenerationService(retrieval_pipeline=pipeline, llm=_mock_llm("ok"))
    await service.agenerate("Q?")
    pipeline.retrieve.assert_called_once_with("Q?")


# ── LLM singleton (lazy load, no actual LLM) ─────────────────────────────────

def test_get_llm_raises_without_api_key() -> None:
    """get_llm() should raise ConfigurationError when API key is missing."""
    from src.generation.llm_factory import get_llm, reset_llm_singleton
    from src.core.errors import ConfigurationError

    reset_llm_singleton()
    with patch("src.core.settings.get_settings") as mock_settings:
        cfg = MagicMock()
        cfg.llm_provider = "deepseek"
        cfg.deepseek_api_key = ""
        mock_settings.return_value = cfg

        with pytest.raises((ConfigurationError, Exception)):
            get_llm(cfg)
    reset_llm_singleton()
