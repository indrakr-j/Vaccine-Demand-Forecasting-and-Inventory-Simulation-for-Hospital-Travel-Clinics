"""180-day policy replay API router."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.extensions import rate_limit
from app.models.schemas import ReplayRequest
from app.utils.caching import cached_response, services
from app.utils.decorators import json_body_dep, log_endpoint_timing
from app.utils.json_utils import to_jsonable

router = APIRouter()


@router.post("/api/replay", dependencies=[Depends(rate_limit("10 per minute"))])
def replay(
    request: Request,
    payload_req: ReplayRequest = Depends(json_body_dep(ReplayRequest)),
):
    """Replay FIFO inventory dynamics for P50/P95/P99 policies."""
    started = time.perf_counter()
    registry = services(request)
    payload, hit = cached_response(
        request,
        "replay",
        payload_req.to_dict(),
        lambda: to_jsonable(
            registry.simulation.replay(
                payload_req.vaccine,
                percentile=payload_req.percentile,
                horizon=payload_req.horizon,
            )
        ),
    )
    response = JSONResponse({**payload, "cached": hit})
    response.headers["X-Cache"] = "HIT" if hit else "MISS"
    log_endpoint_timing(request.method, request.url.path, started, 200)
    return response
