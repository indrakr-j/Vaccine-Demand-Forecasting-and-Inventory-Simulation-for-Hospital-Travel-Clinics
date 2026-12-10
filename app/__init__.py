"""FastAPI application factory for the Vaccine Intelligence Platform.

Architecture: routers (controllers) -> services (domain logic) -> PostgreSQL /
models and utilities. Services and database handles are constructed once at
startup and attached to ``app.state``.
"""

from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from config import load_config_dict
from app.db import check_db_connection, create_db_engine, init_db
from app.extensions import RateLimiter, TTLCache
from app.services import ServiceRegistry, build_services
from app.templating import create_templates, render_template
from app.utils.errors import register_error_handlers
from app.utils.logger import configure_logging, get_logger

logger = get_logger("app")

APP_DIR = Path(__file__).resolve().parent


def create_app(config_object: str | Mapping[str, Any] | None = None) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        config_object: Optional configuration name ("dev", "prod", "test") or a
            mapping of overrides (used by the test suite).

    Returns:
        A configured FastAPI app.
    """
    overrides = dict(config_object) if isinstance(config_object, Mapping) else config_object
    cfg = load_config_dict(overrides)

    configure_logging(
        level=str(cfg.get("LOG_LEVEL", "INFO")),
        json_logs=bool(cfg.get("LOG_JSON", True)),
    )

    os.makedirs(cfg["DATA_DIR"], exist_ok=True)

    app = FastAPI(
        title=cfg["PLATFORM_NAME"],
        description=cfg["RESEARCH_TITLE"],
        version=cfg["APP_VERSION"],
        debug=bool(cfg.get("DEBUG", False)),
    )

    app.state.config = cfg
    app.state.started_at = time.time()
    app.state.started_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    engine = create_db_engine(
        str(cfg["DATABASE_URL"]),
        pool_size=int(cfg.get("DB_POOL_SIZE", 5)),
        max_overflow=int(cfg.get("DB_MAX_OVERFLOW", 10)),
        echo=bool(cfg.get("DB_ECHO", False)),
    )
    init_db(engine)
    app.state.engine = engine

    app.state.cache = TTLCache(
        cache_type=str(cfg.get("CACHE_TYPE", "SimpleCache")),
        default_timeout=int(cfg.get("CACHE_DEFAULT_TIMEOUT", 300)),
        threshold=int(cfg.get("CACHE_THRESHOLD", 1000)),
    )
    app.state.limiter = RateLimiter(
        enabled=bool(cfg.get("RATELIMIT_ENABLED", True)),
        default_limits=str(cfg.get("RATELIMIT_DEFAULT", "600 per hour;120 per minute")),
    )

    services: ServiceRegistry = build_services(cfg, engine=engine)
    app.state.services = services

    app.state.templates = create_templates(APP_DIR / "templates")
    app.state.render_template = render_template

    app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")

    from app.routers import register_routers
    from app.routers.workbench.auth_pages import RedirectException

    register_routers(app)
    register_error_handlers(app)

    @app.exception_handler(RedirectException)
    async def handle_redirect(_request: Request, exc: RedirectException):
        return RedirectResponse(url=exc.url, status_code=exc.status_code)

    _register_middleware(app, cfg)

    logger.info(
        "application created",
        extra={
            "event": "app_created",
            "framework": "fastapi",
            "database_backend": engine.dialect.name,
            "environment": cfg.get("ENV", "production"),
            "monte_carlo_iterations": cfg["MC_ITERATIONS"],
            "debug": cfg.get("DEBUG", False),
        },
    )
    return app


def _register_middleware(app: FastAPI, cfg: dict[str, Any]) -> None:
    """Attach security headers, request IDs, access logging, and signed sessions."""

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        started = time.perf_counter()

        if request.url.path != "/health":
            limiter: RateLimiter | None = getattr(app.state, "limiter", None)
            if limiter is not None:
                try:
                    limiter.check(request)
                except Exception as exc:
                    from app.utils.errors import AppError
                    from fastapi.responses import JSONResponse

                    if isinstance(exc, AppError):
                        return JSONResponse(exc.to_dict(), status_code=exc.status_code)
                    raise

        response = await call_next(request)
        duration_ms = (time.perf_counter() - started) * 1000.0

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "geolocation=(), camera=(), microphone=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src https://fonts.gstatic.com data:; "
            "img-src 'self' data:; "
            "connect-src 'self'; "
            "base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
        )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"

        if request.url.path != "/health":
            logger.info(
                "http_request",
                extra={
                    "event": "http_request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round(duration_ms, 2),
                },
            )
        return response

    # SessionMiddleware is added last so it wraps outermost and runs before
    # request_context_middleware (Starlette executes last-added middleware first).
    app.add_middleware(
        SessionMiddleware,
        secret_key=str(cfg["SECRET_KEY"]),
        session_cookie="session",
        same_site=str(cfg.get("SESSION_COOKIE_SAMESITE", "lax")).lower(),
        https_only=bool(cfg.get("SESSION_COOKIE_SECURE", False)),
    )


def health_payload(app: FastAPI) -> dict[str, Any]:
    """Build the shared health payload used by ``/health`` and tests."""
    services: ServiceRegistry = app.state.services
    cfg: dict[str, Any] = app.state.config
    return {
        "status": "healthy",
        "service": "vaccine-intelligence-platform",
        "framework": "fastapi",
        "version": cfg["APP_VERSION"],
        "environment": cfg.get("ENV", "development"),
        "started_at": app.state.started_iso,
        "uptime_seconds": round(time.time() - app.state.started_at, 2),
        "monte_carlo_iterations": cfg["MC_ITERATIONS"],
        "cache_backend": cfg.get("CACHE_TYPE"),
        "database": check_db_connection(app.state.engine),
        "optional_dependencies": services.optional_dependencies(),
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
