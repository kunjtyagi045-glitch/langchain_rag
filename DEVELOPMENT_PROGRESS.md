# Development Progress — Advanced LangChain-First RAG

> Keep this file up to date. It is the single source of truth for picking up
> development across conversations.

---

## Current State

| Item | Value |
|------|-------|
| **Phase** | 1 — Foundation ✅ |
| **Next** | Phase 2 — Document Ingestion |
| **Python** | 3.14.3 (only version installed; all required packages resolve cleanly) |
| **Venv** | `.venv/` inside `langchain_rag/` |
| **Server port** | 8001 (8000 is used by the existing RAG project) |
| **Tests** | 10 / 10 passing |

---

## Completed Phases

### Phase 1 — Foundation ✅

**Installed packages**
```
fastapi==0.167.0  uvicorn[standard]==0.56.0  pydantic==2.14.4
pydantic-settings==2.16.4  pyyaml==6.0.4  python-dotenv==1.2.4
pytest==9.2.0  pytest-asyncio==1.5.0  httpx==0.29.0
```

**Files created**
```
config.yaml                   — full structural config (all phases)
.env.example                  — credentials template
.gitignore
pyproject.toml                — Ruff + pytest config
requirements.txt              — all phases, annotated
requirements-dev.txt
Makefile
main.py                       — FastAPI app, middleware, exception handlers
src/core/settings.py          — Pydantic Settings + YAML loader singleton
src/core/errors.py            — AppError hierarchy
src/core/dependencies.py      — FastAPI dependency providers
src/core/schemas.py           — BaseResponse, SuccessResponse, PaginatedResponse
src/observability/logging.py  — JSON structured logger (StructuredLogger)
src/observability/metrics.py  — in-process counters (Phase 11 → Prometheus)
src/api/schemas.py            — Health/Readiness/Metrics response models
src/api/routes.py             — central router registry
src/api/endpoints/health.py   — GET /health  /ready  /metrics
tests/unit/test_settings.py   — 5 settings unit tests
tests/unit/test_health.py     — 5 endpoint tests (via TestClient)
DEVELOPMENT_PROGRESS.md
```

**Placeholder `__init__.py` created for all future modules:**
ingestion, chunking, embeddings, indexing, retrieval, chains, llm,
citations, cache, memory, services, database, security, evaluation,
tests/unit, tests/integration, tests/fixtures

**Endpoints verified live** (port 8001):
- `GET /health` → `{"status":"healthy","service":"Advanced RAG",...}`
- `GET /ready`  → all subsystem checks with phase numbers
- `GET /metrics` → uptime, request counts, latency accumulators

**Known issues / notes**
- Port 8000 is occupied by the existing RAG project; use 8001 for this one.
- One pytest-asyncio deprecation warning (`asyncio_default_fixture_loop_scope`)
  — cosmetic only, tests pass. Will be resolved by updating pyproject.toml in
  a later phase when the config is revisited.
- `httpx2` deprecation warning from Starlette TestClient — not actionable yet.

---

## Upcoming Phases

### Phase 2 — Document Ingestion
Install: `langchain-core langchain-community langchain-text-splitters pypdf docx2txt python-multipart aiofiles httpx requests`

Implement:
- `src/ingestion/loaders.py`   — LangChain loaders (PDF, DOCX, CSV, TXT, URL)
- `src/ingestion/preprocessing.py` — unicode norm, whitespace, empty-doc check
- `src/ingestion/service.py`   — orchestrator: validate → load → preprocess → deduplicate
- `src/security/upload.py`     — SSRF guard, file-type validation, size limits
- `src/database/models.py`     — SQLAlchemy Document + IngestionJob models
- `src/database/repository.py` — CRUD helpers
- `src/api/endpoints/documents.py` — POST /upload, POST /url, GET /documents, etc.
- `src/api/endpoints/jobs.py`  — GET /jobs/{id}
- Tests for loaders, preprocessing, deduplication, SSRF guard

### Phase 3 — Chunking and Embeddings
Install: `torch sentence-transformers langchain-huggingface langchain-experimental`

Implement:
- `src/chunking/splitter_factory.py` — fixed (TokenTextSplitter), recursive
  (RecursiveCharacterTextSplitter), semantic (SemanticChunker)
- `src/embeddings/factory.py`        — HuggingFaceEmbeddings singleton, batch embed,
  dimension validation, model-token-limit check

### Phase 4 — Indexing and Vector Storage
Install: `langchain-chroma chromadb`

Implement:
- `src/indexing/chroma_store.py`  — Chroma wrapper (cosine / L2 / IP collections)
- `src/indexing/registry.py`      — SQLAlchemy chunk registry
- `src/indexing/lifecycle.py`     — create / update / delete / rebuild index

### Phase 5 — Retrieval
Install: `rank-bm25`

Implement:
- `src/retrieval/factory.py`     — dense, sparse (BM25Retriever), hybrid (EnsembleRetriever)
- `src/retrieval/reranker.py`    — HuggingFaceCrossEncoder + ContextualCompressionRetriever
- `src/retrieval/filters.py`     — metadata-scoped filter builder
- `src/retrieval/diagnostics.py` — RRF scores, latency, rank table

### Phase 6 — LLM Generation
Install: `langchain langchain-deepseek langchain-openai numpy`

Implement:
- `src/llm/provider_factory.py`  — BaseChatModel factory (DeepSeek / OpenAI / Gemini / Anthropic / Ollama)
- `src/chains/prompts.py`        — ChatPromptTemplate (system + context + history)
- `src/chains/query_rewrite.py`  — LCEL rewrite chain
- `src/chains/context.py`        — token-budget assembler
- `src/chains/rag_chain.py`      — full LCEL pipeline
- `src/citations/validator.py`   — source-ID cross-check
- `src/api/endpoints/chat.py`    — POST /chat, POST /chat/stream

### Phase 7 — Memory and Caching
Install: `redis`

Implement:
- `src/cache/redis_client.py`   — Redis connection with graceful fallback
- `src/cache/exact_cache.py`    — SHA-256 keyed full-response cache
- `src/cache/semantic_cache.py` — cosine-similarity embedding cache
- `src/cache/policy.py`         — invalidation on doc update/delete
- `src/memory/history.py`       — RedisChatMessageHistory + trimming

### Phase 8 — API Completion and Streaming
Implement:
- Streaming SSE via `astream()` + `StreamingResponse`
- Remaining endpoints: sessions, evaluation, config
- Request rate limiting
- Full Pydantic request/response models
- Ingestion job status polling

### Phase 9 — React Frontend
Install (npm): react, vite, tailwind, recharts, lucide-react, react-markdown

Pages: Dashboard, Knowledge Base, Chat, RAG Playground, Retrieval Inspector

### Phase 10 — Evaluation and Benchmarking
Implement golden dataset (30+ QA pairs), Precision@K, Recall@K, MRR, NDCG,
faithfulness, citation validity. Optional RAGAS integration.

### Phase 11 — Security and Observability
Full prompt injection mitigation, Prometheus /metrics endpoint,
LangSmith opt-in, p50/p95 latency reporting.

### Phase 12 — Docker and Documentation
Dockerfile, docker-compose.yml, architecture.md, api_reference.md,
interview_notes.md.
