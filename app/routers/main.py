"""Page and health FastAPI routers."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse

from app.db import check_db_connection
from app.templating import render_template
from app.utils.caching import services

router = APIRouter()


@router.get("/")
async def index(request: Request):
    """Render the single-page analytics workspace."""
    registry = services(request)
    return render_template(
        request,
        "index.html",
        page_id="main.index",
        data_meta=registry.data.all_metadata(),
        optional_dependencies=registry.optional_dependencies(),
    )


@router.get("/health")
async def health(request: Request):
    """Container health check and capability probe."""
    registry = services(request)
    cfg = request.app.state.config
    engine = request.app.state.engine
    payload: dict[str, Any] = {
        "status": "healthy",
        "service": "vaccine-intelligence-platform",
        "framework": "fastapi",
        "version": cfg["APP_VERSION"],
        "environment": cfg.get("ENV", "development"),
        "started_at": request.app.state.started_iso,
        "uptime_seconds": round(time.time() - request.app.state.started_at, 2),
        "monte_carlo_iterations": cfg["MC_ITERATIONS"],
        "cache_backend": cfg.get("CACHE_TYPE"),
        "database": check_db_connection(engine),
        "optional_dependencies": registry.optional_dependencies(),
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return JSONResponse(payload)


@router.get("/favicon.ico")
async def favicon():
    """Redirect legacy favicon requests to the SVG mark."""
    return RedirectResponse(url="/static/img/favicon.svg", status_code=302)
