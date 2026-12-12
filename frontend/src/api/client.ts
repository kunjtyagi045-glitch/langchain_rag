import type { ChatResponse, Document, DocumentListResponse, StreamEvent, TokenResponse, User } from "../types";

// Empty string → same-origin → Vite proxy forwards /api to localhost:8001.
// Set VITE_API_URL in .env to override (e.g. production backend URL).
const BASE = import.meta.env.VITE_API_URL ?? "";

// ── token helpers ─────────────────────────────────────────────────────────────

export function getToken(): string | null {
  return localStorage.getItem("rag_token");
}

export function setToken(token: string): void {
  localStorage.setItem("rag_token", token);
}

export function clearToken(): void {
  localStorage.removeItem("rag_token");
}

function authHeaders(): Record<string, string> {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

// ── auth ──────────────────────────────────────────────────────────────────────

export async function login(email: string, password: string): Promise<TokenResponse> {
  const res = await fetch(`${BASE}/api/v1/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function register(email: string, password: string, role = "guest"): Promise<TokenResponse> {
  const res = await fetch(`${BASE}/api/v1/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password, role }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function getMe(): Promise<User> {
  const res = await fetch(`${BASE}/api/v1/auth/me`, {
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function listUsers(): Promise<User[]> {
  const res = await fetch(`${BASE}/api/v1/auth/users`, {
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function changeRole(userId: string, role: string): Promise<User> {
  const res = await fetch(`${BASE}/api/v1/auth/users/${userId}/role`, {
    method: "PUT",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ role }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

// ── documents ─────────────────────────────────────────────────────────────────

export async function listDocuments(): Promise<DocumentListResponse> {
  const res = await fetch(`${BASE}/api/v1/documents`, {
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function uploadDocument(file: File, allowedRoles = "*"): Promise<Document> {
  const form = new FormData();
  form.append("file", file);
  form.append("allowed_roles", allowedRoles);
  const res = await fetch(`${BASE}/api/v1/documents/upload`, {
    method: "POST",
    headers: authHeaders(),
    body: form,
  });
  if (!res.ok) throw new Error(await res.text());
  const body = await res.json();
  return body.document ?? body;
}

export async function deleteDocument(id: string): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/documents/${id}`, {
    method: "DELETE",
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await res.text());
}

export async function reindexDocument(id: string): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/documents/${id}/reindex`, {
    method: "POST",
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await res.text());
}

// ── chat (sync) ───────────────────────────────────────────────────────────────

export async function sendMessage(
  question: string,
  conversation_id?: string,
): Promise<ChatResponse> {
  const res = await fetch(`${BASE}/api/v1/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ question, conversation_id }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

// ── chat (streaming SSE) ──────────────────────────────────────────────────────

export function streamMessage(
  question: string,
  conversation_id: string | undefined,
  handlers: {
    onToken: (token: string) => void;
    onCitations: (citations: import("../types").Citation[]) => void;
    onDone: (event: Extract<StreamEvent, { type: "done" }>) => void;
    onError: (message: string) => void;
  },
): AbortController {
  const controller = new AbortController();

  (async () => {
    try {
      const res = await fetch(`${BASE}/api/v1/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({ question, conversation_id }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        handlers.onError(`HTTP ${res.status}`);
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          try {
            const event: StreamEvent = JSON.parse(line.slice(6));
            if (event.type === "token") handlers.onToken(event.content);
            else if (event.type === "citations") handlers.onCitations(event.citations);
            else if (event.type === "done") handlers.onDone(event);
            else if (event.type === "error") handlers.onError(event.message);
          } catch {
            // malformed line — skip
          }
        }
      }
    } catch (err: unknown) {
      if ((err as Error).name !== "AbortError") {
        handlers.onError(String(err));
      }
    }
  })();

  return controller;
}
