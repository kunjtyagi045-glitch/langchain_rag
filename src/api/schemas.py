"""API-layer request and response schemas for health / observability endpoints."""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    service: str


class ComponentStatus(BaseModel):
    status: str           # "ok" | "not_initialized" | "degraded" | "error"
    phase: int            # the development phase that initialises this component
    detail: str = ""


class ReadinessResponse(BaseModel):
    status: str
    environment: str
    phase: int
    checks: dict[str, ComponentStatus]
    timestamp: str


class MetricsResponse(BaseModel):
    uptime_seconds: float
    requests_total: int
    requests_active: int
    errors_total: int
    documents_ingested: int
    cache_hit_rate: float
    avg_retrieval_latency_ms: float
    avg_generation_latency_ms: float
