"""
Unit tests for ConversationStore — using the same _DictRedis stub as test_cache.py.
"""

from __future__ import annotations

import fnmatch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.memory.conversation_store import ConversationStore


# ── in-memory Redis stub ──────────────────────────────────────────────────────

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


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def store() -> ConversationStore:
    return ConversationStore(_DictRedis(), window_size=3, ttl=3600)


# ── tests ─────────────────────────────────────────────────────────────────────

def test_load_messages_new_conversation_returns_empty(store: ConversationStore) -> None:
    assert store.load_messages("new-id") == []


def test_add_exchange_then_load(store: ConversationStore) -> None:
    store.add_exchange("cid", "What is RAG?", "RAG stands for Retrieval Augmented Generation.")
    messages = store.load_messages("cid")

    assert len(messages) == 2
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage)
    assert messages[0].content == "What is RAG?"
    assert messages[1].content == "RAG stands for Retrieval Augmented Generation."


def test_multiple_exchanges_ordered(store: ConversationStore) -> None:
    store.add_exchange("cid", "Q1", "A1")
    store.add_exchange("cid", "Q2", "A2")

    messages = store.load_messages("cid")
    assert len(messages) == 4
    assert messages[0].content == "Q1"
    assert messages[2].content == "Q2"


def test_window_size_limits_returned_messages(store: ConversationStore) -> None:
    # window_size=3: only last 3 exchanges should come back
    for i in range(5):
        store.add_exchange("cid", f"Q{i}", f"A{i}")

    messages = store.load_messages("cid")
    # 3 exchanges × 2 messages = 6
    assert len(messages) == 6
    # The last exchange (Q4/A4) must be present
    assert messages[-2].content == "Q4"
    assert messages[-1].content == "A4"


def test_window_size_excludes_oldest(store: ConversationStore) -> None:
    for i in range(5):
        store.add_exchange("cid", f"Q{i}", f"A{i}")

    messages = store.load_messages("cid")
    contents = [m.content for m in messages]
    # Q0 and A0 should NOT be in the window (window_size=3)
    assert "Q0" not in contents
    assert "A0" not in contents


def test_clear_removes_conversation(store: ConversationStore) -> None:
    store.add_exchange("cid", "Q", "A")
    store.clear("cid")
    assert store.load_messages("cid") == []


def test_exists_returns_false_for_new(store: ConversationStore) -> None:
    assert store.exists("unknown-id") is False


def test_exists_returns_true_after_exchange(store: ConversationStore) -> None:
    store.add_exchange("cid", "Q", "A")
    assert store.exists("cid") is True


def test_exists_returns_false_after_clear(store: ConversationStore) -> None:
    store.add_exchange("cid", "Q", "A")
    store.clear("cid")
    assert store.exists("cid") is False


def test_different_conversations_isolated(store: ConversationStore) -> None:
    store.add_exchange("cid-1", "Q from conv 1", "A from conv 1")
    store.add_exchange("cid-2", "Q from conv 2", "A from conv 2")

    msgs1 = store.load_messages("cid-1")
    msgs2 = store.load_messages("cid-2")

    assert msgs1[0].content == "Q from conv 1"
    assert msgs2[0].content == "Q from conv 2"


def test_messages_alternate_human_ai(store: ConversationStore) -> None:
    store.add_exchange("cid", "question", "answer")
    messages = store.load_messages("cid")

    for i, msg in enumerate(messages):
        if i % 2 == 0:
            assert isinstance(msg, HumanMessage)
        else:
            assert isinstance(msg, AIMessage)
