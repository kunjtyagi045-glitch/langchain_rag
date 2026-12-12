import { useEffect, useRef } from "react";
import ReactMarkdown from "react-markdown";
import { CitationCard } from "./CitationCard";
import type { Message } from "../types";

interface Props {
  messages: Message[];
}

export function ChatWindow({ messages }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);

  // Auto-scroll to bottom on every new token / message
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  if (messages.length === 0) {
    return (
      <div className="chat-empty">
        <p>Ask a question about your uploaded documents.</p>
      </div>
    );
  }

  return (
    <div className="chat-window">
      {messages.map((msg) => (
        <div key={msg.id} className={`message message-${msg.role}`}>
          <div className="message-bubble">
            {msg.role === "assistant" ? (
              <ReactMarkdown>{msg.content || (!msg.streaming ? "…" : "")}</ReactMarkdown>
            ) : (
              <p>{msg.content}</p>
            )}
            {msg.streaming && <span className="cursor">▌</span>}
          </div>

          {msg.citations && msg.citations.length > 0 && !msg.streaming && (
            <div className="citations">
              <p className="citations-label">Sources</p>
              <div className="citations-grid">
                {msg.citations
                  .filter((c) => c.is_cited)
                  .map((c) => (
                    <CitationCard key={c.chunk_id} citation={c} />
                  ))}
                {msg.citations.some((c) => !c.is_cited) && (
                  <details className="uncited-details">
                    <summary>
                      {msg.citations.filter((c) => !c.is_cited).length} additional
                      sources
                    </summary>
                    <div className="citations-grid">
                      {msg.citations
                        .filter((c) => !c.is_cited)
                        .map((c) => (
                          <CitationCard key={c.chunk_id} citation={c} />
                        ))}
                    </div>
                  </details>
                )}
              </div>
              {msg.latency_ms != null && (
                <p className="latency">{msg.latency_ms} ms</p>
              )}
            </div>
          )}
        </div>
      ))}
      <div ref={bottomRef} />
    </div>
  );
}
