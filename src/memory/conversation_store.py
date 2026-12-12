"""
Redis-backed conversation memory using LangChain message types.

Each conversation is stored as a JSON list of {question, answer} pairs under
  rag:memory:{conversation_id}

On load, the last `window_size` pairs are converted to alternating
HumanMessage / AIMessage objects — the format ConversationBufferWindowMemory
and the RAG prompt's MessagesPlaceholder expect.

Interview note — why not RedisChatMessageHistory?
  langchain_community.chat_message_histories.RedisChatMessageHistory works but
  requires the full redis OM stack and serialises BaseMessage subclasses with
  LangChain internals.  This custom store serialises simple dicts and is easier
  to test, easier to extend (e.g. add timestamps), and transparent on the wire.

Interview note — why window over all history?
  Sending the full conversation history to the LLM grows the prompt linearly.
  A fixed window (default 5 Q/A pairs = 10 messages) bounds cost and latency
  while keeping recent context, which is what most follow-up questions need.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from src.observability.logging import get_logger

logger = get_logger(__name__)

_PREFIX = "rag:memory"


class ConversationStore:
    def __init__(
        self,
        redis_client: Any,
        window_size: int = 5,
        ttl: int = 3600,
    ) -> None:
        self._redis = redis_client
        self._window_size = window_size
        self._ttl = ttl

    # ── helpers ───────────────────────────────────────────────────────────────

    def _key(self, conversation_id: str) -> str:
        return f"{_PREFIX}:{conversation_id}"

    # ── public ────────────────────────────────────────────────────────────────

    def load_messages(self, conversation_id: str) -> list[BaseMessage]:
        """Return the last window_size Q/A pairs as alternating message objects."""
        raw = self._redis.get(self._key(conversation_id))
        if not raw:
            return []

        try:
            pairs: list[dict] = json.loads(raw)
        except Exception:
            return []

        # Keep only the most recent window
        pairs = pairs[-self._window_size:]

        messages: list[BaseMessage] = []
        for pair in pairs:
            messages.append(HumanMessage(content=pair["question"]))
            messages.append(AIMessage(content=pair["answer"]))
        return messages

    def add_exchange(
        self,
        conversation_id: str,
        question: str,
        answer: str,
    ) -> None:
        """Append a Q/A turn and refresh the TTL."""
        raw = self._redis.get(self._key(conversation_id))
        pairs: list[dict] = json.loads(raw) if raw else []
        pairs.append({"question": question, "answer": answer})
        # Bound the stored list to 2× window so we never grow unbounded
        pairs = pairs[-(self._window_size * 2):]
        self._redis.setex(self._key(conversation_id), self._ttl, json.dumps(pairs))

    def clear(self, conversation_id: str) -> None:
        self._redis.delete(self._key(conversation_id))

    def exists(self, conversation_id: str) -> bool:
        return bool(self._redis.get(self._key(conversation_id)))
