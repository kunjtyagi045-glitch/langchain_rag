"""
Health, readiness, and metrics endpoints.

GET /health  — liveness probe (always 200 if the process is alive)
GET /ready   — readiness probe (200 when the app can serve requests)
GET /metrics — internal observability metrics (JSON; Prometheus text in Phase 11)
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from src.api.schemas import ComponentStatus, HealthResponse, MetricsResponse, ReadinessResponse
from src.core.dependencies import get_settings_dep
from src.core.settings import Settings
from src.observability.metrics import get_metrics

router = APIRouter(tags=["Health"])

_CURRENT_PHASE = 1


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health_check(settings: Settings = Depends(get_settings_dep)) -> HealthResponse:
    """Returns 200 as long as the process is running. Used by load balancers."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(timezone.utc).isoformat(),
        service=settings.app.name,
    )


@router.get("/ready", response_model=ReadinessResponse, summary="Readiness probe")
async def readiness_check(settings: Settings = Depends(get_settings_dep)) -> ReadinessResponse:
    """
    Returns the initialisation status of each major subsystem.
    Components are added in their respective development phases.
    """
    checks: dict[str, ComponentStatus] = {
        "configuration": ComponentStatus(status="ok", phase=1),
        "database": ComponentStatus(
            status="not_initialized", phase=8, detail="SQLAlchemy/SQLite — Phase 8"
        ),
        "vector_store": ComponentStatus(
            status="not_initialized", phase=4, detail="ChromaDB — Phase 4"
        ),
        "cache": ComponentStatus(
            status="not_initialized", phase=7, detail="Redis — Phase 7"
        ),
        "embedding_model": ComponentStatus(
            status="not_initialized", phase=3, detail="HuggingFace — Phase 3"
        ),
    }

    all_critical_ok = checks["configuration"].status == "ok"
    status = "ready" if all_critical_ok else "not_ready"

    return ReadinessResponse(
        status=status,
        environment=settings.app.environment,
        phase=_CURRENT_PHASE,
        checks=checks,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@router.get("/metrics", response_model=MetricsResponse, summary="Application metrics")
async def metrics() -> MetricsResponse:
    """In-process counters and latency statistics."""
    m = get_metrics()
    return MetricsResponse(
        uptime_seconds=round(m.uptime_seconds, 2),
        requests_total=m.requests_total,
        requests_active=m.requests_active,
        errors_total=m.errors_total,
        documents_ingested=m.documents_ingested,
        cache_hit_rate=round(m.cache_hit_rate, 4),
        avg_retrieval_latency_ms=round(m.avg_retrieval_latency_ms, 2),
        avg_generation_latency_ms=round(m.avg_generation_latency_ms, 2),
    )
