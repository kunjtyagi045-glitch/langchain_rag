"""
Application entry point.

Run locally:
    .venv\\Scripts\\uvicorn main:app --reload --port 8000   (Windows)
    .venv/bin/uvicorn main:app --reload --port 8000         (Linux/macOS)

Swagger UI:  http://localhost:8000/docs
ReDoc:       http://localhost:8000/redoc
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import router
from src.core.errors import AppError
from src.core.settings import get_settings
from src.observability.logging import get_logger, request_id_var, setup_logging
from src.observability.metrics import dec_active, inc_errors, inc_requests
from src.security.auth import APIKeyMiddleware
from src.security.headers import SecurityHeadersMiddleware
from src.security.rate_limiter import RateLimitMiddleware

# ── Bootstrap logging before anything else runs ───────────────────────────────
settings = get_settings()
setup_logging(settings.log_config.level)
logger = get_logger(__name__)


# ── Lifespan ──────────────────────────────────────────────────────────────────

def _ensure_admin_user() -> None:
    """Create a default admin account on first run if none exists."""
    from src.database.connection import SessionLocal
    from src.database.models import ROLE_ADMIN
    from src.database.repository import UserRepository
    from src.security.jwt import hash_password
    import os

    db = SessionLocal()
    try:
        repo = UserRepository(db)
        admin_email = os.getenv("ADMIN_EMAIL", "admin@rag.local")
        admin_pass = os.getenv("ADMIN_PASSWORD", "admin123")
        if not repo.find_by_email(admin_email):
            repo.create(email=admin_email, hashed_password=hash_password(admin_pass), role=ROLE_ADMIN)
            logger.info("Default admin created", email=admin_email)
    finally:
        db.close()


def _flush_cache_on_startup() -> None:
    """In development, flush Redis on every restart so stale cached answers don't linger."""
    import os
    if os.getenv("APP_ENV", "development") != "production":
        try:
            from src.cache.redis_client import get_redis_client
            from src.core.settings import get_settings
            redis = get_redis_client(get_settings())
            if redis:
                redis.flushall()
                logger.info("Dev cache flushed on startup")
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    from src.database.connection import init_db
    init_db()
    _ensure_admin_user()
    _flush_cache_on_startup()

    logger.info(
        "Advanced RAG starting",
        env=settings.app.environment,
        llm_provider=settings.llm_provider,
        phase=2,
    )
    yield
    logger.info("Advanced RAG shutting down")


# ── App factory ───────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.app.name,
    description=(
        "Advanced LangChain-First RAG System — "
        "hybrid retrieval, cross-encoder reranking, DeepSeek generation, "
        "Redis caching, streaming responses."
    ),
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── Security middlewares (order matters: outermost runs first on request) ─────
# 1. Security headers — added to every response regardless of outcome.
app.add_middleware(SecurityHeadersMiddleware)

# 2. Rate limiting — applied before auth so rejected requests don't waste auth checks.
_sec = settings.security
app.add_middleware(
    RateLimitMiddleware,
    enabled=_sec.rate_limit_enabled,
    global_limit=_sec.rate_limit_per_minute,
    rules=[
        ("/api/v1/chat", _sec.chat_rate_limit_per_minute, 60),
        ("/api/v1/documents", _sec.upload_rate_limit_per_minute, 60),
    ],
)

# 3. Optional API key gate.
app.add_middleware(
    APIKeyMiddleware,
    api_key=_sec.api_key,
    enabled=_sec.api_key_enabled,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
# In production, replace * with explicit origin list.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request tracking middleware ────────────────────────────────────────────────

@app.middleware("http")
async def request_tracking(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:8]
    token = request_id_var.set(request_id)
    start = time.perf_counter()
    inc_requests()

    try:
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 2)

        # Skip logging health pings to reduce noise.
        if request.url.path not in ("/health", "/ready", "/metrics"):
            logger.info(
                "Request",
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                ms=duration_ms,
            )

        response.headers["X-Request-ID"] = request_id
        return response

    except Exception:
        inc_errors()
        raise

    finally:
        dec_active()
        request_id_var.reset(token)


# ── Exception handlers ────────────────────────────────────────────────────────

@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.message, "code": exc.code},
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": "Request validation failed",
            "code": "VALIDATION_ERROR",
            "details": exc.errors(),
        },
    )


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception", exc_info=exc, path=request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "code": "INTERNAL_ERROR"},
    )


# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(router)

# ── Prometheus instrumentation ────────────────────────────────────────────────
# Must come after include_router so the instrumentator sees all routes.
from src.observability.prometheus import setup_prometheus  # noqa: E402
setup_prometheus(app)


# ── Dev entrypoint ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
