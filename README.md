# 🔗 Advanced LangChain RAG System

> A production-grade **Retrieval-Augmented Generation** pipeline with **Role-Based Access Control**, hybrid retrieval, streaming LLM responses, and a full React frontend — built across 12 phases as a portfolio + GenAI interview prep project.

**Stack:** FastAPI · LangChain / LCEL · DeepSeek · ChromaDB · Redis · React + TypeScript · Docker · JWT · Prometheus

---

## Features

### Ingestion
- PDF, DOCX, TXT, CSV, Markdown, Web URLs
- SHA-256 deduplication — same file uploaded twice = one document
- Three chunking strategies: Fixed · Recursive · Semantic (config-driven)
- Background indexing via FastAPI `BackgroundTasks`
- SSRF guard on web URLs

### Retrieval
- **Dense:** ChromaDB vector similarity (HuggingFace `all-MiniLM-L6-v2`)
- **Sparse:** BM25 (Best Match 25) keyword matching
- **Hybrid:** Reciprocal Rank Fusion (RRF) combining both
- **Reranking:** CrossEncoder (`ms-marco-MiniLM-L-6-v2`) for final top-k
- **ACL filtering** at both ChromaDB and BM25 layers

### Generation
- DeepSeek LLM via OpenAI-compatible API
- LCEL chain: `context + question → LLM → StrOutputParser`
- Role-based system prompts (persona per role)
- Inline `[n]` citation markers parsed into source cards
- Conversation memory via Redis (sliding window)

### Caching
- **Exact cache** — SHA-256 hash lookup, O(1), role-scoped
- **Semantic cache** — cosine similarity (threshold 0.95), catches paraphrases
- Both stored in Redis with configurable TTL

### Streaming
- SSE (Server-Sent Events) via `fetch + ReadableStream`
- Events: `token` · `citations` · `done` · `error`
- Tokens rendered in real-time, citations shown after generation

### Observability
- Prometheus metrics at `/prometheus` (request count, latency, active requests, errors)
- Structured JSON logging (`structlog`)
- RAGAS evaluation framework (Phase 10)

---

## Architecture

```
  Document Input (PDF · DOCX · TXT · CSV · URL · Markdown)
        │
        ▼
  ┌─────────────┐    ┌──────────────┐
  │  SSRF Guard │    │ Deduplicator │   ← blocks private IPs / SHA-256 hash check
  └─────────────┘    └──────────────┘
        │
        ▼
  Loader  (trafilatura for URLs · PyPDF · python-docx · csv)
        │
        ▼
  Preprocessor  (clean · normalize · strip noise)
        │
        ▼
  Chunker  (Fixed | Recursive | Semantic — set in config.yaml)
        │
        ▼
  Embedding Model  (all-MiniLM-L6-v2 · 384-dim vectors)
        │
        ├──── Cache HIT? ──→  Redis Embedding Cache  ──→ skip compute
        │
        ▼
  ┌──────────────────┐    ┌──────────────────┐    ┌────────────────────┐
  │   ChromaDB       │    │   BM25 Index     │    │      SQLite        │
  │  (dense vectors) │    │  (sparse tokens) │    │  documents / jobs  │
  │  per collection  │    │  in-memory       │    │  users / roles     │
  └──────────────────┘    └──────────────────┘    └────────────────────┘
        │
        ▼
  IngestionJob → status: indexed
```

```
  User Question  +  JWT Token (role: admin | manager | employee | guest)
        │
        ▼
  ┌──────────────────────────────────────────────┐
  │            FastAPI  (port 8001)              │
  │   Rate limiter · JWT auth · Security headers │
  │   Prometheus /metrics · SSE streaming        │
  └───────────────┬──────────────────────────────┘
                  │
        ┌─────────▼──────────┐
        │    Redis Cache     │
        │  Exact  (SHA-256)  │  ← role-scoped cache key: "employee::question"
        │  Semantic (cosine) │
        └─────────┬──────────┘
                  │  cache miss
        ┌─────────▼──────────────────────────────────┐
        │            RetrievalPipeline                │
        │                                            │
        │  ┌───────────────┐   ┌──────────────────┐  │
        │  │ DenseRetriever│   │  BM25Retriever   │  │
        │  │  ChromaDB     │   │  sparse keyword  │  │
        │  │  ACL filter   │   │  ACL filter      │  │
        │  │role_{name}=1  │   │role_{name}=1     │  │
        │  └───────┬───────┘   └────────┬─────────┘  │
        │          └────────┬───────────┘            │
        │                   ▼                        │
        │          RRF Fusion (k=60)                 │
        │                   │                        │
        │                   ▼                        │
        │        CrossEncoder Reranker               │
        │      (ms-marco-MiniLM-L-6-v2)              │
        └───────────────────┬────────────────────────┘
                            │
                            ▼
              Role-Based Prompt  (persona per role)
                            │
                            ▼
                    DeepSeek LLM
                 (via OpenAI-compat API)
                            │
                            ▼
              Streaming tokens → SSE → Frontend
              Citations built from [n] markers
```

---

## Role-Based Access Control (RBAC)

| Role | Document Access | Answer Style |
|---|---|---|
| **Admin** | All documents | Detailed, technical, comprehensive with full citations |
| **Manager** | Public + manager docs | Structured key points, action items, summaries |
| **Employee** | Public + employee docs | Concise bullet points, max 5 items |
| **Guest** | Public only | 1-2 sentence summary |

- **Document-level ACL** — each document stores `allowed_roles` in SQLite and per-role boolean flags (`role_admin`, `role_manager`, ...) in ChromaDB chunk metadata
- **ACL enforced at retrieval time** — ChromaDB `where` filter + BM25 Python-side filter
- **Role-scoped cache** — cache key = `"{role}::{question}"` so roles never share cached answers
- **JWT auth** — `python-jose` + `passlib[bcrypt]`, 24h expiry


---

## Project Structure

```
langchain_rag/
├── src/
│   ├── api/
│   │   └── endpoints/      # chat.py · documents.py · auth.py
│   ├── ingestion/          # loaders · preprocessing · service
│   ├── chunking/           # splitter_factory (fixed/recursive/semantic)
│   ├── indexing/           # indexer — chunk → embed → store
│   ├── retrieval/          # pipeline · retrievers · reranker
│   ├── generation/         # rag_pipeline · prompts · llm_factory
│   ├── cache/              # exact_cache · semantic_cache · redis_client
│   ├── memory/             # conversation_store (Redis)
│   ├── security/           # jwt · dependencies · rate_limiter · headers
│   ├── database/           # models (SQLite) · repository · connection
│   ├── vectorstore/        # chroma_store
│   ├── embeddings/         # factory (HuggingFace)
│   └── observability/      # logging · metrics
├── frontend/
│   └── src/
│       ├── pages/          # Chat.tsx · Documents.tsx · Login.tsx
│       ├── components/     # ChatWindow · MessageInput · CitationCard
│       ├── context/        # AuthContext.tsx
│       └── api/            # client.ts (JWT-aware fetch)
├── config.yaml             # all tuneable parameters
├── main.py                 # FastAPI app + lifespan
├── Dockerfile
└── docker-compose.yml
```

---

## Getting Started

### Prerequisites

- Docker & Docker Compose
- DeepSeek API key (free tier available at [platform.deepseek.com](https://platform.deepseek.com))

### 1. Clone the repository

```bash
git clone https://github.com/kunjtyagi045-glitch/langchain_rag.git
cd langchain_rag
```

### 2. Create `.env` file

```env
DEEPSEEK_API_KEY=your-deepseek-api-key
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
JWT_SECRET=your-secret-key-here
APP_ENV=development
# DATABASE_URL and REDIS_URL are set automatically by docker-compose
```

Generate a strong secret key:
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

### 3. Start all services

```bash
docker compose up --build
```

### 4. Access the app

| Service | URL |
|---|---|
| Frontend | http://localhost:3000 |
| Backend API | http://localhost:8001 |
| API Docs (Swagger) | http://localhost:8001/docs |
| Prometheus Metrics | http://localhost:8001/prometheus |

**Default admin:** `admin@rag.local` / `admin123`

### Local Development (without Docker)

```bash
# Backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8001

# Frontend (separate terminal)
cd frontend && npm install && npm run dev
```

| Mode | Frontend | Backend |
|---|---|---|
| Docker (`docker compose up`) | http://localhost:3000 | http://localhost:8001 |
| Local dev (`npm run dev`) | http://localhost:5173 | http://localhost:8001 |

---

## Configuration (`config.yaml`)

```yaml
retrieval:
  strategy: hybrid          # dense | sparse | hybrid
  dense_top_k: 15
  sparse_top_k: 15

reranking:
  enabled: true
  top_k: 15

chunking:
  strategy: recursive       # fixed | recursive | semantic
  chunk_size: 512
  chunk_overlap: 64

cache:
  enabled: true
  exact_enabled: true
  semantic_enabled: true
  semantic_threshold: 0.95
```

---

## Docker

```bash
docker-compose up --build
# Backend  → http://localhost:8001
# Frontend → http://localhost:5173
# Prometheus → http://localhost:9090
```

---

## 12 Development Phases

| Phase | Feature |
|---|---|
| 1 | Project foundation — FastAPI, settings, logging |
| 2 | Document ingestion — PDF, DOCX, TXT, CSV, URL |
| 3 | Chunking strategies — Fixed, Recursive, Semantic |
| 4 | Vector store — ChromaDB + HuggingFace embeddings |
| 5 | Hybrid retrieval — BM25 + Dense + RRF fusion |
| 6 | CrossEncoder reranking + LLM generation (DeepSeek) |
| 7 | Redis caching — Exact + Semantic + Conversation memory |
| 8 | SSE streaming + full REST API + SQLite persistence |
| 9 | React TypeScript frontend |
| 10 | RAGAS evaluation framework |
| 11 | Security hardening + Prometheus metrics |
| 12 | Docker + documentation |
| + | RBAC — JWT auth, role personas, document-level ACL |

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/auth/register` | Create account |
| `POST` | `/api/v1/auth/login` | Get JWT token |
| `GET` | `/api/v1/auth/me` | Current user |
| `GET` | `/api/v1/auth/users` | List users (admin) |
| `PUT` | `/api/v1/auth/users/{id}/role` | Change role (admin) |
| `POST` | `/api/v1/documents/upload` | Upload + ingest document |
| `GET` | `/api/v1/documents` | List documents |
| `POST` | `/api/v1/documents/{id}/reindex` | Re-index document |
| `DELETE` | `/api/v1/documents/{id}` | Delete document |
| `POST` | `/api/v1/chat/stream` | SSE streaming chat |
| `POST` | `/api/v1/chat` | Sync chat |
| `GET` | `/prometheus` | Prometheus metrics |

Swagger UI: `http://localhost:8001/docs`

---

## Author

**Kunj Tyagi** — [GitHub](https://github.com/kunjtyagi045-glitch) · [LinkedIn](https://linkedin.com/in/kunj-tyagi)
