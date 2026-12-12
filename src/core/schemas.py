"""Shared Pydantic response envelope models used across all API endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _short_id() -> str:
    return str(uuid.uuid4())[:8]


class BaseResponse(BaseModel):
    """Every API response carries a request ID and timestamp for traceability."""

    request_id: str = Field(default_factory=_short_id)
    timestamp: str = Field(default_factory=_now_iso)


class SuccessResponse(BaseResponse, Generic[T]):
    data: T
    message: str = "Success"


class ErrorResponse(BaseResponse):
    error: str
    code: str
    details: dict[str, Any] | None = None


class PaginatedResponse(BaseResponse, Generic[T]):
    data: list[T]
    total: int
    page: int
    page_size: int
    has_next: bool
