"""Cache-key helpers that include the active dataset fingerprint."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from fastapi import Request

from app.extensions import TTLCache
from app.services import ServiceRegistry


def services(request: Request) -> ServiceRegistry:
    """Return the configured service registry from FastAPI app state."""
    return request.app.state.services


def request_cache_key(registry: ServiceRegistry, prefix: str, payload: Mapping[str, Any]) -> str:
    """Build a deterministic cache key for a validated request.

    The dataset version is part of the key so an admin CSV upload automatically
    bypasses stale forecasts and simulations.
    """
    raw = json.dumps(dict(payload), sort_keys=True, default=str)
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]
    return f"{prefix}:{registry.data.data_version()}:{digest}"


def cached_response(
    request: Request,
    prefix: str,
    payload: Mapping[str, Any],
    producer,
) -> tuple[dict[str, Any], bool]:
    """Return ``(payload, cache_hit)`` using the configured FastAPI TTL cache."""
    registry = services(request)
    cache: TTLCache = request.app.state.cache
    ttl = int(request.app.state.config["CACHE_DEFAULT_TIMEOUT"])

    key = request_cache_key(registry, prefix, payload)
    cached = cache.get(key)
    if cached is not None:
        return cached, True
    result = producer()
    cache.set(key, result, timeout=ttl)
    return result, False
