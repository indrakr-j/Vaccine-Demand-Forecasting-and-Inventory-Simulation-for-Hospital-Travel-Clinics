"""Forecast API router (thin: validation + cache + delegation)."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.extensions import rate_limit
from app.models.schemas import ForecastRequest
from app.utils.caching import cached_response, services
from app.utils.decorators import json_body_dep, log_endpoint_timing
from app.utils.json_utils import to_jsonable

router = APIRouter()


@router.post("/api/forecast", dependencies=[Depends(rate_limit("24 per minute"))])
def forecast(
    request: Request,
    payload_req: ForecastRequest = Depends(json_body_dep(ForecastRequest)),
):
    """Train/select a model, recursively forecast H days and report accuracy."""
    started = time.perf_counter()
    registry = services(request)
    payload, hit = cached_response(
        request,
        "forecast",
        payload_req.to_dict(),
        lambda: to_jsonable(
            registry.forecast.forecast(
                payload_req.vaccine,
                horizon=payload_req.horizon,
                model=payload_req.model,
                trials=payload_req.trials,
            )
        ),
    )
    response = JSONResponse({**payload, "cached": hit})
    response.headers["X-Cache"] = "HIT" if hit else "MISS"
    log_endpoint_timing(request.method, request.url.path, started, 200)
    return response
