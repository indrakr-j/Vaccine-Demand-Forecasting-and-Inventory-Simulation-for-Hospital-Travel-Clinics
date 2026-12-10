"""FastAPI JSON request body parser and structured timing helpers."""

from __future__ import annotations

import json
import time
from typing import Any, Callable, TypeVar

from fastapi import Request

from app.utils.errors import ValidationError
from app.utils.logger import get_logger

logger = get_logger("http")

T = TypeVar("T")


async def parse_json_schema(request: Request, schema_cls: type[T]) -> T:
    """Validate an incoming JSON request body using ``schema_cls.from_payload``."""
    content_type = request.headers.get("content-type", "")
    if "application/json" not in content_type.lower():
        raise ValidationError(
            "Content-Type must be application/json.",
            details={"expected": "application/json"},
        )
    raw = await request.body()
    if not raw:
        raise ValidationError("Request body must be a JSON object.")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError("Request body must be a JSON object.") from exc
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.")
    try:
        return schema_cls.from_payload(payload)  # type: ignore[attr-defined]
    except ValidationError:
        raise
    except (TypeError, ValueError) as exc:
        raise ValidationError(str(exc)) from exc


def json_body_dep(schema_cls: type[T]) -> Callable[[Request], Any]:
    """Create a FastAPI ``Depends(...)`` parser for a dataclass schema."""

    async def dependency(request: Request) -> T:
        return await parse_json_schema(request, schema_cls)

    return dependency


def log_endpoint_timing(method: str, path: str, started: float, status: int = 200) -> None:
    """Emit structured latency log for an API route."""
    duration_ms = (time.perf_counter() - started) * 1000.0
    logger.info(
        "request completed",
        extra={
            "event": "request_completed",
            "method": method,
            "path": path,
            "duration_ms": round(duration_ms, 2),
            "status": status,
        },
    )
