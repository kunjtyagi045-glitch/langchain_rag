// ── API response types (mirror the FastAPI Pydantic models) ──────────────────

export interface Citation {
  index: number;
  chunk_id: string;
  doc_id: string;
  filename: string;
  page: number | null;
  source_url: string | null;
  excerpt: string;
  is_cited: boolean;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  conversation_id: string;
  latency_ms: number;
}

// SSE streaming event union
export type StreamEvent =
  | { type: "token"; content: string }
  | { type: "citations"; citations: Citation[] }
  | { type: "done"; conversation_id: string; latency_ms: number; cached: boolean }
  | { type: "error"; message: string };

// ── Document types ────────────────────────────────────────────────────────────

export type DocumentStatus = "pending" | "processing" | "indexed" | "failed";

export interface Document {
  id: string;
  filename: string;
  source_type: string;
  source_url: string | null;
  chunk_count: number;
  is_indexed: boolean;
  status: DocumentStatus;
  allowed_roles: string;
  created_at: string;
}

export interface DocumentListResponse {
  documents: Document[];
  total: number;
}

// ── Auth types ────────────────────────────────────────────────────────────────

export type Role = "admin" | "manager" | "employee" | "guest";

export interface User {
  id: string;
  email: string;
  role: Role;
  is_active: boolean;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  role: Role;
  email: string;
}

// ── Chat UI types ─────────────────────────────────────────────────────────────

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  latency_ms?: number;
  streaming?: boolean;
}
