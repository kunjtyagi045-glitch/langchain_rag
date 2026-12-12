# Advanced LangChain-First RAG System

A production-grade Retrieval-Augmented Generation (RAG) pipeline built with LangChain as the primary abstraction layer. Designed as a portfolio project demonstrating modern GenAI engineering — from document ingestion through streaming LLM responses to evaluation and observability.

**Stack:** FastAPI · LangChain / LCEL · DeepSeek API · ChromaDB · Redis · React + TypeScript · Docker

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        React / TypeScript UI                        │
│                   SSE streaming · conversation history              │
└──────────────────────────┬──────────────────────────────────────────┘
                           │  POST /api/v1/chat/stream
┌──────────────────────────▼──────────────────────────────────────────┐
│                      FastAPI  (port 8001)                           │
│   Rate limiter · API key auth · Security headers · /prometheus      │
├──────────────┬──────────────────────────────┬───────────────────────┤
│  ExactCache  │      SemanticCache           │  ConversationStore    │
│  SHA-256 key │  cosine similarity (0.95)    │  Redis window memory  │
│  Redis TTL   │  Redis linear scan           │  HumanMsg / AIMsg     │
└──────────────┴──────────────┬───────────────┴───────────────────────┘
                              │  cache miss
         ┌────────────────────▼────────────────────┐
         │          RetrievalPipeline               │
         │  ┌──────────────┐  ┌──────────────────┐  │
         │  │ DenseRetriever│  │ BM25Retriever    │  │
         │  │ HuggingFace   │  │ (sparse / TF-IDF)│  │
         │  │ all-MiniLM-L6 │  │                  │  │
         │  └──────┬───────┘  └──────┬────────────┘  │
         │         └────── RRF ──────┘               │
         │                  │                        │
         │        CrossEncoderReranker               │
         │        ms-marco-MiniLM-L6-v2              │
         └────────────────────┬────────────────────-─┘
                              │  top-k docs
         ┌────────────────────▼────────────────────┐
         │          GenerationService               │
         │   LCEL chain (LCEL Expression Language)  │
         │   format_context | RAG_PROMPT | LLM      │
         │            | StrOutputParser             │
         │                                         │
         │   DeepSeek API  (OpenAI-compatible)      │
         │   Citation extraction  [1] [2] ...       │
         └─────────────────────────────────────────┘
                              │
                     ChromaDB (embedded)
                     ./data/chroma
```

---

## Phases

| Phase | Feature | Key concepts |
|-------|---------|--------------|
| 1 | Foundation | FastAPI, Pydantic settings, structured logging |
| 2 | Document ingestion | PDF/DOCX/CSV/Web loaders, async jobs |
| 3 | Chunking + embeddings | Recursive/semantic splitters, HuggingFace embeddings |
| 4 | ChromaDB vector store | Persistent collection, cosine similarity |
| 5 | Hybrid retrieval + reranking | Dense + BM25 → RRF fusion → cross-encoder |
| 6 | LLM generation | LCEL chains, DeepSeek, citation extraction |
| 7 | Redis caching + memory | Exact cache (SHA-256), semantic cache, conversation window |
| 8 | SSE streaming + REST API | Server-Sent Events, async generator, streaming response |
| 9 | React TypeScript frontend | Vite, fetch + ReadableStream, dark theme |
| 10 | RAGAS evaluation | token-level F1/EM, RAGAS LLM-judge metrics |
| 11 | Security + Prometheus | Rate limiting, API key auth, security headers, /prometheus |
| 12 | Docker + documentation | Multi-stage Dockerfile, docker-compose, this README |

---

## Quick Start (Docker Compose)

```bash
# 1. Clone
git clone <repo-url>
cd langchain_rag

# 2. Configure
cp .env.example .env
# Edit .env — set DEEPSEEK_API_KEY

# 3. Run the full stack
docker compose up --build

# Frontend:         http://localhost:3000
# Swagger UI:       http://localhost:8001/docs
# Prometheus:       http://localhost:8001/prometheus
```

> **First run note:** the embedding model (`all-MiniLM-L6-v2`, ~90 MB) downloads on first start and is cached in the `rag_data` volume. Subsequent starts are fast.

---

## Local Development

**Prerequisites:** Python 3.11+, Node 20+, Redis (optional — app works without it, caching is disabled gracefully)

```bash
# Backend
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
cp .env.example .env           # add DEEPSEEK_API_KEY
uvicorn main:app --reload --port 8001

# Frontend (separate terminal)
cd frontend
npm install
npm run dev                    # http://localhost:5173
```

```bash
# Tests
pytest tests/unit/ -q          # 224 tests, ~5s
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DEEPSEEK_API_KEY` | *(required)* | DeepSeek platform API key |
| `DEEPSEEK_MODEL` | `deepseek-chat` | Model name |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection string |
| `DATABASE_URL` | `sqlite:///./data/rag.db` | SQLite for metadata |
| `SECURITY_API_KEY_ENABLED` | `false` | Enable X-API-Key auth |
| `SECURITY_API_KEY` | *(empty)* | Key value when auth is enabled |
| `LANGSMITH_TRACING` | `false` | Enable LangSmith chain tracing |
| `LANGSMITH_API_KEY` | *(empty)* | LangSmith key |

---

## API Reference

### Chat

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/v1/chat` | Synchronous RAG response |
| `POST` | `/api/v1/chat/stream` | Streaming SSE response (tokens → citations → done) |
| `GET` | `/api/v1/chat/conversations/{id}` | Load conversation history |
| `DELETE` | `/api/v1/chat/conversations/{id}` | Clear conversation |

**Request body:**
```json
{ "question": "What is RAG?", "conversation_id": "optional-uuid" }
```

**SSE event sequence:**
```
data: {"type": "token",     "content": "Retrieval"}
data: {"type": "token",     "content": " Augmented"}
...
data: {"type": "citations", "citations": [...]}
data: {"type": "done",      "conversation_id": "...", "latency_ms": 1240, "cached": false}
```

### Documents

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/v1/documents` | Upload PDF/DOCX/CSV/TXT/MD |
| `POST` | `/api/v1/documents/url` | Ingest from URL |
| `GET` | `/api/v1/documents` | List ingested documents |
| `DELETE` | `/api/v1/documents/{id}` | Remove document |

### Observability

| Path | Description |
|------|-------------|
| `GET /health` | Liveness probe (always 200) |
| `GET /ready` | Readiness probe |
| `GET /metrics` | JSON metrics (requests, latency, cache hit rate) |
| `GET /prometheus` | Prometheus text-format scrape endpoint |

---

## Evaluation

```bash
# Token-level metrics — no API key required
python scripts/evaluate.py --dataset evaluation_data/sample_eval.json

# Full RAGAS LLM-judge evaluation (requires DEEPSEEK_API_KEY)
python scripts/evaluate.py --dataset evaluation_data/sample_eval.json --ragas --out reports/eval.json
```

**Built-in metrics** (always available):

| Metric | Description |
|--------|-------------|
| `answer_f1` | Word-level F1 (SQuAD-style) |
| `answer_em` | Exact match after normalization |
| `context_recall` | Fraction of ground-truth tokens in retrieved chunks |
| `context_length` | Number of retrieved chunks |

**RAGAS metrics** (requires LLM):

| Metric | Description |
|--------|-------------|
| `faithfulness` | Answer contains only context-grounded claims |
| `answer_relevancy` | Answer addresses the question |
| `context_precision` | Retrieved chunks are relevant |
| `context_recall` | Chunks cover ground-truth claims |

---

## Security

- **Rate limiting:** sliding window per IP — 100 req/min global, 30/min for `/api/v1/chat`, 10/min for uploads
- **API key auth:** optional `X-API-Key` header with constant-time comparison (`hmac.compare_digest`)
- **Security headers:** `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, CSP, `Permissions-Policy`
- **SSRF guard:** URL uploads validated against private IP ranges and non-HTTP schemes
- **Non-root Docker:** runtime container runs as `raguser` (not root)
- **Multi-stage build:** build tools not present in the runtime image

---

## Prometheus Metrics

Scrape `/prometheus` from any Prometheus instance. Custom metrics:

```
rag_requests_total              # all API calls
rag_active_requests             # in-flight (Gauge)
rag_errors_total                # unhandled errors
rag_cache_hits_total{type}      # "exact" vs "semantic"
rag_cache_misses_total
rag_documents_ingested_total
rag_retrieval_duration_seconds  # Histogram (P50/P95/P99)
rag_generation_duration_seconds # Histogram (P50/P95/P99)
```

---

## Project Structure

```
langchain_rag/
├── main.py                        # FastAPI app factory + middleware wiring
├── config.yaml                    # Structural config (chunking, retrieval, etc.)
├── Dockerfile / docker-compose.yml
├── src/
│   ├── api/                       # FastAPI routers and schemas
│   ├── cache/                     # ExactCache, SemanticCache
│   ├── chunking/                  # Fixed / recursive / semantic splitters
│   ├── core/                      # Settings, errors, dependencies
│   ├── database/                  # SQLAlchemy models
│   ├── embeddings/                # HuggingFace embedding factory
│   ├── evaluation/                # EvaluationRunner, RAGAS wrapper, metrics
│   ├── generation/                # LCEL chain, LLM factory, citation builder
│   ├── ingestion/                 # PDF/DOCX/CSV/Web loaders
│   ├── memory/                    # ConversationStore (Redis-backed)
│   ├── observability/             # Structured logging, Prometheus metrics
│   ├── prompts/                   # RAG prompts with/without memory
│   ├── retrieval/                 # Dense/BM25/hybrid retrievers, RRF, reranker
│   ├── security/                  # Rate limiter, API key auth, headers
│   └── vectorstore/               # ChromaDB client + collection management
├── frontend/                      # React + TypeScript (Vite)
├── tests/unit/                    # 224 unit tests
├── scripts/evaluate.py            # Evaluation CLI
└── evaluation_data/               # Golden QA dataset
```
