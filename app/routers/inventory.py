"""Inventory policy API router."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.extensions import rate_limit
from app.models.schemas import InventoryRequest
from app.utils.caching import cached_response, services
from app.utils.decorators import json_body_dep, log_endpoint_timing
from app.utils.json_utils import to_jsonable

router = APIRouter()


@router.post("/api/inventory", dependencies=[Depends(rate_limit("20 per minute"))])
def inventory(
    request: Request,
    payload_req: InventoryRequest = Depends(json_body_dep(InventoryRequest)),
):
    """Run dynamic ROP and two-phase Q* optimisation with Monte Carlo."""
    started = time.perf_counter()
    registry = services(request)
    payload, hit = cached_response(
        request,
        "inventory",
        payload_req.to_dict(),
        lambda: to_jsonable(
            registry.inventory.analyze(
                payload_req.vaccine,
                percentile=payload_req.percentile,
                horizon=payload_req.horizon,
                lead_time=payload_req.lead_time,
                target_days=payload_req.target_days,
                dmax=payload_req.dmax,
                theta=payload_req.theta,
                model=payload_req.model,
                trials=payload_req.trials,
            )
        ),
    )
    response = JSONResponse({**payload, "cached": hit})
    response.headers["X-Cache"] = "HIT" if hit else "MISS"
    log_endpoint_timing(request.method, request.url.path, started, 200)
    return response
