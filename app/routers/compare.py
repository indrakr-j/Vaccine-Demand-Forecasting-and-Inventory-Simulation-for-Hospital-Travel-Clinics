"""Cross-vaccine comparison API router."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.extensions import rate_limit
from app.models.schemas import CompareRequest
from app.utils.caching import cached_response, services
from app.utils.decorators import json_body_dep, log_endpoint_timing
from app.utils.json_utils import to_jsonable

router = APIRouter()


@router.post("/api/compare", dependencies=[Depends(rate_limit("8 per minute"))])
def compare(
    request: Request,
    payload_req: CompareRequest = Depends(json_body_dep(CompareRequest)),
):
    """Compare forecasting accuracy and inventory KPIs across all vaccines."""
    started = time.perf_counter()
    registry = services(request)
    payload, hit = cached_response(
        request,
        "compare",
        payload_req.to_dict(),
        lambda: to_jsonable(
            registry.compare.compare(
                percentile=payload_req.percentile,
                model=payload_req.model,
                trials=payload_req.trials,
            )
        ),
    )
    response = JSONResponse({**payload, "cached": hit})
    response.headers["X-Cache"] = "HIT" if hit else "MISS"
    log_endpoint_timing(request.method, request.url.path, started, 200)
    return response
