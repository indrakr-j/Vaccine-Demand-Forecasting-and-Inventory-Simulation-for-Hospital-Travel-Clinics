"""Shared FastAPI runtime extensions (TTL response cache and sliding-window rate limiter)."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Any

from fastapi import Request

from app.utils.errors import AppError


class TTLCache:
    """Thread-safe in-memory TTL cache supporting ``SimpleCache`` and ``NullCache``."""

    def __init__(self, cache_type: str = "SimpleCache", default_timeout: int = 300, threshold: int = 1000) -> None:
        self.cache_type = cache_type
        self.default_timeout = int(default_timeout)
        self.threshold = int(threshold)
        self._lock = threading.Lock()
        self._store: dict[str, tuple[float | None, Any]] = {}

    @property
    def enabled(self) -> bool:
        return self.cache_type.lower() != "nullcache"

    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at is not None and now >= expires_at:
                self._store.pop(key, None)
                return None
            return value

    def set(self, key: str, value: Any, timeout: int | None = None) -> None:
        if not self.enabled:
            return
        ttl = self.default_timeout if timeout is None else int(timeout)
        expires_at = (time.monotonic() + ttl) if ttl > 0 else None
        with self._lock:
            if len(self._store) >= self.threshold and key not in self._store:
                oldest = next(iter(self._store))
                self._store.pop(oldest, None)
            self._store[key] = (expires_at, value)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class RateLimiter:
    """Thread-safe sliding-window rate limiter for FastAPI routes."""

    _PERIODS = {
        "second": 1,
        "minute": 60,
        "hour": 3600,
        "day": 86400,
    }

    def __init__(self, enabled: bool = True, default_limits: str = "600 per hour;120 per minute") -> None:
        self.enabled = bool(enabled)
        self.default_rules = self.parse_rules(default_limits)
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    @classmethod
    def parse_rules(cls, spec: str) -> list[tuple[int, int]]:
        rules: list[tuple[int, int]] = []
        for part in str(spec or "").split(";"):
            tokens = part.strip().lower().split()
            if len(tokens) == 3 and tokens[1] == "per":
                count = int(tokens[0])
                unit = tokens[2].rstrip("s")
                window = cls._PERIODS.get(unit)
                if window:
                    rules.append((count, window))
        return rules

    def check(self, request: Request, rule_spec: str | None = None) -> None:
        if not self.enabled:
            return
        rules = self.parse_rules(rule_spec) if rule_spec else self.default_rules
        if not rules:
            return
        client_ip = request.client.host if request.client else "unknown"
        route_key = f"{client_ip}:{request.method}:{request.url.path}:{rule_spec or 'default'}"
        now = time.monotonic()
        with self._lock:
            bucket = self._buckets[route_key]
            max_window = max(window for _, window in rules)
            while bucket and (now - bucket[0]) > max_window:
                bucket.popleft()
            for limit_count, window in rules:
                cutoff = now - window
                recent = sum(1 for ts in bucket if ts >= cutoff)
                if recent >= limit_count:
                    raise AppError(
                        "Too many requests. Please wait before trying again.",
                        error="rate_limit_exceeded",
                        status_code=429,
                    )
            bucket.append(now)


def rate_limit(rule_spec: str | None = None):
    """FastAPI dependency enforcing per-route or default rate limits."""

    async def dependency(request: Request) -> None:
        limiter: RateLimiter | None = getattr(request.app.state, "limiter", None)
        if limiter is not None:
            limiter.check(request, rule_spec)

    return dependency
