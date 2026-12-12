import { useCallback, useRef, useState } from "react";
import { v4 as uuidv4 } from "uuid";
import { streamMessage } from "../api/client";
import { ChatWindow } from "../components/ChatWindow";
import { MessageInput } from "../components/MessageInput";
import type { Citation, Message } from "../types";

export function ChatPage() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [streaming, setStreaming] = useState(false);
  const conversationId = useRef<string>(uuidv4());
  const abortRef = useRef<AbortController | null>(null);

  const addMessage = useCallback((msg: Message) => {
    setMessages((prev) => [...prev, msg]);
  }, []);

  const updateAssistant = useCallback(
    (id: string, patch: Partial<Message>) => {
      setMessages((prev) =>
        prev.map((m) => (m.id === id ? { ...m, ...patch } : m))
      );
    },
    []
  );

  function handleSend(text: string) {
    if (streaming) return;

    // Add user message
    addMessage({ id: uuidv4(), role: "user", content: text });

    // Placeholder assistant message (streaming)
    const assistantId = uuidv4();
    addMessage({ id: assistantId, role: "assistant", content: "", streaming: true });
    setStreaming(true);

    let citations: Citation[] = [];

    abortRef.current = streamMessage(text, conversationId.current, {
      onToken: (token) => {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, content: m.content + token }
              : m
          )
        );
      },
      onCitations: (c) => {
        citations = c;
      },
      onDone: (event) => {
        conversationId.current = event.conversation_id;
        updateAssistant(assistantId, {
          streaming: false,
          citations,
          latency_ms: event.latency_ms,
        });
        setStreaming(false);
      },
      onError: (message) => {
        updateAssistant(assistantId, {
          content: `Error: ${message}`,
          streaming: false,
        });
        setStreaming(false);
      },
    });
  }

  function handleNewChat() {
    abortRef.current?.abort();
    conversationId.current = uuidv4();
    setMessages([]);
    setStreaming(false);
  }

  return (
    <div className="chat-page">
      <header className="chat-header">
        <h1 className="app-title">RAG Chat</h1>
        <button className="new-chat-btn" onClick={handleNewChat} disabled={streaming}>
          New chat
        </button>
      </header>

      <ChatWindow messages={messages} />

      <div className="input-area">
        <MessageInput onSend={handleSend} disabled={streaming} />
      </div>
    </div>
  );
}
