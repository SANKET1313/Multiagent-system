"""Structured JSON logging and correlation ID context."""

from __future__ import annotations

import contextvars
from datetime import datetime, timezone
import json
import logging
import sys
from typing import Any

correlation_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("correlation_id", default="-")
request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_SENSITIVE_SUBSTRINGS = {
    "api_key",
    "authorization",
    "x-api-key",
    "x-admin-key",
    "openai_api_key",
    "anthropic_api_key",
    "admin_api_key",
    "secret",
    "password",
    "access_token",
    "refresh_token",
    "bearer_token",
}
_SENSITIVE_EXACT = {"token", "key", "auth"}


def redact_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Redact sensitive keys from structured log payloads."""
    sanitized: dict[str, Any] = {}
    for key, value in data.items():
        lowered = key.lower()
        if lowered in _SENSITIVE_EXACT or any(s in lowered for s in _SENSITIVE_SUBSTRINGS):
            sanitized[key] = "***REDACTED***"
        elif isinstance(value, dict):
            sanitized[key] = redact_dict(value)
        else:
            sanitized[key] = value
    return sanitized


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with correlation metadata."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": getattr(record, "correlation_id", correlation_id_ctx.get()),
            "request_id": getattr(record, "request_id", request_id_ctx.get()),
        }
        extra_data = getattr(record, "extra_data", None)
        if isinstance(extra_data, dict):
            payload["data"] = redact_dict(extra_data)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger for structured JSON output."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.handlers.clear()
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_event(logger: logging.Logger, level: int, message: str, **data: Any) -> None:
    """Emit a structured log message with extra JSON payload."""
    logger.log(level, message, extra={"extra_data": data})
