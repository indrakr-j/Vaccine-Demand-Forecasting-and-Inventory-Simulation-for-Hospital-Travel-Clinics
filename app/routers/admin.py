"""Admin console router: dataset upload, reset, catalogue and cache management."""

from __future__ import annotations

import hmac
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.extensions import rate_limit
from app.models.vaccine import CATALOGUE, catalogue_payload, get_vaccine
from app.services.data_service import parse_csv_bytes
from app.templating import render_template
from app.utils.caching import services
from app.utils.errors import AppError, ValidationError

router = APIRouter()


async def require_admin(request: Request) -> None:
    """Protect mutating admin endpoints when ``ADMIN_TOKEN`` is configured."""
    expected = str(request.app.state.config.get("ADMIN_TOKEN", "") or "")
    if expected:
        provided = request.headers.get("X-Admin-Token", "") or request.query_params.get("token", "")
        if not hmac.compare_digest(str(provided), expected):
            raise AppError(
                "A valid admin token is required for this operation.",
                error="unauthorized",
                status_code=401,
            )


@router.get("/admin")
async def admin_page(request: Request):
    """Render the dataset administration console."""
    cfg = request.app.state.config
    return render_template(
        request,
        "admin.html",
        page_id="admin.admin_page",
        admin_protected=bool(cfg.get("ADMIN_TOKEN")),
        max_upload_mb=round(cfg["MAX_CONTENT_LENGTH"] / (1024 * 1024), 1),
    )


@router.get("/api/admin/overview", dependencies=[Depends(require_admin)])
async def overview(request: Request):
    """Return dataset metadata, upload audit trail and runtime capabilities."""
    registry = services(request)
    cfg = request.app.state.config
    return JSONResponse(
        {
            "datasets": registry.data.all_metadata(),
            "events": registry.data.recent_events(limit=20),
            "data_version": registry.data.data_version(),
            "upload_directory": str(registry.data.upload_dir),
            "min_upload_rows": registry.data.MIN_UPLOAD_ROWS,
            "optional_dependencies": registry.optional_dependencies(),
            "runtime": {
                "monte_carlo_iterations": cfg["MC_ITERATIONS"],
                "default_horizon": cfg["DEFAULT_HORIZON"],
                "default_trials": cfg["DEFAULT_TRIALS"],
                "lead_time": cfg["LEAD_TIME_DAYS"],
                "theta": cfg["THETA"],
                "cache_ttl": cfg["CACHE_DEFAULT_TIMEOUT"],
                "admin_protected": bool(cfg.get("ADMIN_TOKEN")),
            },
        }
    )


@router.post("/api/admin/upload", dependencies=[Depends(rate_limit("12 per minute")), Depends(require_admin)])
async def upload(request: Request):
    """Replace one vaccine series with an uploaded CSV."""
    form = await request.form()
    code = str(form.get("vaccine", "")).strip().upper()
    if code not in CATALOGUE:
        raise ValidationError(
            "Select a valid vaccine for the upload.",
            details={"field": "vaccine", "allowed": list(CATALOGUE)},
        )
    upload_file = form.get("file")
    filename = getattr(upload_file, "filename", None) if upload_file is not None else None
    if upload_file is None or not filename:
        raise ValidationError("Attach a CSV file in the 'file' field.")
    if not filename.lower().endswith(".csv"):
        raise ValidationError("Only .csv files are accepted.")
    raw = await upload_file.read()
    max_bytes = int(request.app.state.config["MAX_CONTENT_LENGTH"])
    if len(raw) > max_bytes:
        raise ValidationError("Uploaded file exceeds the size limit.")
    frame = parse_csv_bytes(raw)
    registry = services(request)
    meta = registry.data.save_upload(code, frame, filename)
    request.app.state.cache.clear()
    registry.clear_caches()
    return JSONResponse(
        {
            "status": "ok",
            "message": f"{code} dataset replaced with {meta['rows']} daily observations.",
            "dataset": meta,
            "data_version": registry.data.data_version(),
        }
    )


@router.post("/api/admin/reset/{code}", dependencies=[Depends(rate_limit("20 per minute")), Depends(require_admin)])
async def reset(code: str, request: Request):
    """Delete an uploaded series and restore the synthetic baseline."""
    try:
        spec = get_vaccine(code)
    except KeyError as exc:
        raise ValidationError(f"Unknown vaccine '{code}'.") from exc
    registry = services(request)
    meta = registry.data.reset(spec.code)
    request.app.state.cache.clear()
    registry.clear_caches()
    return JSONResponse(
        {
            "status": "ok",
            "message": f"{spec.code} reset to the synthetic baseline.",
            "dataset": meta,
            "removed_upload": bool(meta.get("removed_upload")),
        }
    )


@router.post("/api/admin/cache/clear", dependencies=[Depends(rate_limit("20 per minute")), Depends(require_admin)])
async def clear_cache(request: Request):
    """Clear both HTTP response cache and trained model artefacts."""
    registry = services(request)
    request.app.state.cache.clear()
    registry.clear_caches()
    return JSONResponse({"status": "ok", "message": "Response and model caches cleared."})


@router.get("/api/admin/catalogue", dependencies=[Depends(require_admin)])
async def catalogue():
    """Return the frozen vaccine catalogue with storage notes."""
    return JSONResponse({"vaccines": catalogue_payload(), "count": len(CATALOGUE)})
