"""
Structured JSON logging.

Usage:
    from src.observability.logging import get_logger, setup_logging

    setup_logging("INFO")
    log = get_logger(__name__)
    log.info("Document ingested", doc_id="abc123", chunks=42)
    log.error("Retrieval failed", exc_info=exc)

Each log line is a JSON object so it can be parsed by log aggregators
(Datadog, Loki, CloudWatch, etc.) without additional parsing config.
"""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

# Per-request correlation ID, populated by the HTTP middleware.
# Automatically included in every log line emitted during a request.
request_id_var: ContextVar[str] = ContextVar("request_id", default="")

# Attributes that exist on every LogRecord — skip them when collecting extras.
_RECORD_BUILTINS: frozenset[str] = frozenset(
    {
        "args", "created", "exc_info", "exc_text", "filename", "funcName",
        "levelname", "levelno", "lineno", "message", "module", "msecs",
        "msg", "name", "pathname", "process", "processName", "relativeCreated",
        "stack_info", "taskName", "thread", "threadName",
    }
)


class _JSONFormatter(logging.Formatter):
    """Formats each LogRecord as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        # Build the core log object.
        log: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "module": record.module,
            "fn": record.funcName,
            "line": record.lineno,
        }

        # Attach request correlation ID when inside a request context.
        req_id = request_id_var.get("")
        if req_id:
            log["request_id"] = req_id

        # Attach structured fields added via our StructuredLogger wrapper.
        fields: dict[str, Any] = getattr(record, "_fields", {})
        log.update(fields)

        # Attach exception details when present.
        if record.exc_info:
            log["exception"] = self.formatException(record.exc_info)

        return json.dumps(log, default=str)


class StructuredLogger:
    """
    Thin wrapper around stdlib Logger that accepts keyword arguments as
    structured log fields instead of requiring the caller to pass `extra={}`.

    Example
    -------
    log.info("chunk stored", chunk_id="c-001", size_tokens=183)
    # → {"ts":"...", "level":"INFO", "msg":"chunk stored",
    #    "chunk_id":"c-001", "size_tokens":183, ...}
    """

    def __init__(self, name: str) -> None:
        self._log = logging.getLogger(name)

    # stacklevel=3 makes funcName/lineno point at the caller of info/debug/…
    # rather than at _emit or info themselves.
    def _emit(self, level: int, msg: str, exc_info: Any = None, **fields: Any) -> None:
        self._log.log(
            level,
            msg,
            extra={"_fields": fields},
            exc_info=exc_info,
            stacklevel=3,
        )

    def debug(self, msg: str, **fields: Any) -> None:
        self._emit(logging.DEBUG, msg, **fields)

    def info(self, msg: str, **fields: Any) -> None:
        self._emit(logging.INFO, msg, **fields)

    def warning(self, msg: str, **fields: Any) -> None:
        self._emit(logging.WARNING, msg, **fields)

    def error(self, msg: str, exc_info: Any = None, **fields: Any) -> None:
        self._emit(logging.ERROR, msg, exc_info=exc_info, **fields)

    def exception(self, msg: str, **fields: Any) -> None:
        import sys as _sys
        self._emit(logging.ERROR, msg, exc_info=_sys.exc_info(), **fields)


def setup_logging(level: str = "INFO") -> None:
    """
    Configure the root logger to emit JSON to stdout.
    Call once at application startup before the first request is served.
    """
    numeric = getattr(logging, level.upper(), logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JSONFormatter())

    root = logging.getLogger()
    root.setLevel(numeric)
    root.handlers.clear()
    root.addHandler(handler)

    # Suppress chatty third-party loggers at WARNING to keep output readable.
    for noisy in ("uvicorn.access", "httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> StructuredLogger:
    """Return a StructuredLogger for the given module name."""
    return StructuredLogger(name)
