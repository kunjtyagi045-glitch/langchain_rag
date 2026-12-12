"""
LLM factory — returns a LangChain BaseChatModel for the configured provider.

Supported providers
  deepseek  ChatOpenAI pointed at api.deepseek.com (OpenAI-compatible API)
  ollama    ChatOllama for local models (no API key required)

Interview note — why DeepSeek via ChatOpenAI?
  DeepSeek exposes an OpenAI-compatible REST API, so langchain-openai's
  ChatOpenAI works unchanged — just swap base_url and model name.
  This avoids a separate SDK and means every LangChain feature (streaming,
  LCEL, tool calling) works out of the box.

  For local / zero-cost development, set LLM_PROVIDER=ollama in .env and
  pull any GGUF model with `ollama pull llama3`.
"""

from __future__ import annotations

import threading
from typing import Any

from langchain_core.language_models import BaseChatModel

from src.core.errors import ConfigurationError
from src.core.settings import Settings, get_settings
from src.observability.logging import get_logger

logger = get_logger(__name__)

_llm_instance: BaseChatModel | None = None
_llm_lock = threading.Lock()


def get_llm(settings: Settings | None = None) -> BaseChatModel:
    """Return (and lazily create) the application-wide LLM singleton."""
    global _llm_instance
    if _llm_instance is None:
        with _llm_lock:
            if _llm_instance is None:
                _llm_instance = _build_llm(settings or get_settings())
    return _llm_instance


def _build_llm(cfg: Settings) -> BaseChatModel:
    provider = cfg.llm_provider.lower()
    logger.info("Building LLM", provider=provider)

    if provider == "deepseek":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ConfigurationError(
                "langchain-openai is required for DeepSeek. "
                "pip install langchain-openai"
            ) from exc

        if not cfg.deepseek_api_key:
            raise ConfigurationError(
                "DEEPSEEK_API_KEY is not set. Add it to .env or set the env var."
            )

        import httpx
        # verify=False works around Windows SSL-inspection proxies / corporate
        # CAs that are trusted by the Windows store but not by Python's certifi.
        _http_client = httpx.Client(verify=False)
        _async_http_client = httpx.AsyncClient(verify=False)

        return ChatOpenAI(
            model=cfg.deepseek_model,
            api_key=cfg.deepseek_api_key,
            base_url=cfg.deepseek_base_url,
            temperature=cfg.llm.temperature,
            max_tokens=cfg.llm.max_output_tokens,
            timeout=cfg.llm.timeout_seconds,
            max_retries=cfg.llm.max_retries,
            http_client=_http_client,
            http_async_client=_async_http_client,
        )

    if provider == "ollama":
        try:
            from langchain_community.chat_models import ChatOllama
        except ImportError as exc:
            raise ConfigurationError(
                "langchain-community is required for Ollama. "
                "pip install langchain-community"
            ) from exc

        return ChatOllama(
            model="llama3",
            base_url=cfg.ollama_base_url,
            temperature=cfg.llm.temperature,
        )

    raise ConfigurationError(f"Unsupported LLM provider: {provider!r}")


def reset_llm_singleton() -> None:
    """Reset cached instance — for testing only."""
    global _llm_instance
    _llm_instance = None
