"""Jinja2 templating setup and FastAPI template context helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.models.vaccine import catalogue_payload
from app.services.workbench.auth import csrf_token, current_user_id, pop_flashed_messages

_ROUTE_MAP: dict[str, str] = {
    "main.index": "/",
    "main.health": "/health",
    "main.favicon": "/favicon.ico",
    "admin.admin_page": "/admin",
    "workbench_auth.login": "/login",
    "workbench_auth.admin_login": "/admin/login",
    "workbench_auth.user_login": "/user/login",
    "workbench_auth.home": "/workbench/home",
    "workbench_auth.register": "/user/register",
    "workbench_auth.logout": "/logout",
    "workbench_auth.demo_admin": "/demo/admin",
    "workbench_auth.demo_user": "/demo/user",
    "workbench_admin.admin_home": "/admin/",
    "workbench_admin.admin_upload": "/admin/upload",
    "workbench_admin.admin_datasets": "/admin/datasets",
    "workbench_admin.admin_preprocess": "/admin/preprocess",
    "workbench_admin.admin_train": "/admin/train",
    "workbench_admin.admin_test": "/admin/test",
    "workbench_admin.admin_results": "/admin/results",
    "workbench_admin.admin_graphs": "/admin/graphs",
    "workbench_admin.admin_users": "/admin/users",
    "workbench_admin.admin_history": "/admin/history",
    "workbench_admin.admin_predictions": "/admin/predictions",
    "workbench_user.user_home": "/user/",
    "workbench_user.user_predict": "/user/predict",
    "workbench_user.user_results": "/user/results",
    "workbench_user.user_performances_page": "/user/performances",
    "workbench_user.user_graphs": "/user/graphs",
    "workbench_user.user_test": "/user/test",
}


def url_for_helper(endpoint: str, **values: Any) -> str:
    """Resolve named endpoints and static asset paths into relative URLs."""
    if endpoint == "static":
        filename = str(values.pop("filename", "")).lstrip("/")
        base = f"/static/{filename}"
        if values:
            return f"{base}?{urlencode(values)}"
        return base

    if endpoint == "workbench_admin.admin_preprocess" and "dataset_id" in values and values["dataset_id"] is not None:
        dataset_id = values.pop("dataset_id")
        base = f"/admin/preprocess/{dataset_id}"
        return f"{base}?{urlencode(values)}" if values else base

    if endpoint == "workbench_auth.home" and "role" in values and values["role"] is not None:
        role = values.pop("role")
        base = f"/workbench/home/{role}"
        return f"{base}?{urlencode(values)}" if values else base

    base = _ROUTE_MAP.get(endpoint)
    if base is None:
        return f"/{endpoint.replace('.', '/')}"
    filtered = {k: v for k, v in values.items() if v is not None}
    return f"{base}?{urlencode(filtered)}" if filtered else base


def _dose_filter(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{float(value):,.1f}"


def _pct_filter(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.{digits}f}%"


def create_templates(template_dir: str | Path) -> Jinja2Templates:
    """Configure Jinja2Templates with filters and helpers."""
    templates = Jinja2Templates(directory=str(template_dir))
    templates.env.filters["dose"] = _dose_filter
    templates.env.filters["pct"] = _pct_filter
    templates.env.globals["url_for"] = url_for_helper
    return templates


def render_template(
    request: Request,
    template_name: str,
    *,
    status_code: int = 200,
    page_id: str | None = None,
    **context: Any,
) -> HTMLResponse:
    """Render a Jinja2 template with shared platform and workbench globals."""
    templates: Jinja2Templates = request.app.state.templates
    cfg: dict[str, Any] = request.app.state.config
    store = getattr(request.app.state, "workbench_store", None)

    wb_user = None
    wb_csrf = ""
    flashes: list[Any] = []
    if "session" in request.scope:
        user_id = current_user_id(request)
        if user_id and store is not None:
            wb_user = store.get_user(int(user_id))
        wb_csrf = csrf_token(request)
        flashes = pop_flashed_messages(request, with_categories=True)

    def get_flashed_messages(with_categories: bool = False) -> list[Any]:
        if with_categories:
            return flashes
        return [msg for _, msg in flashes]

    payload: dict[str, Any] = {
        "request": request,
        "config": cfg,
        "catalogue": catalogue_payload(),
        "platform": {
            "name": cfg["PLATFORM_NAME"],
            "short": cfg["PLATFORM_SHORT"],
            "research_title": cfg["RESEARCH_TITLE"],
            "doi": cfg["DOI"],
            "rights_notice": cfg["RIGHTS_NOTICE"],
            "mc_iterations": cfg["MC_ITERATIONS"],
            "horizon": cfg["DEFAULT_HORIZON"],
            "lead_time": cfg["LEAD_TIME_DAYS"],
            "target_days": cfg["TARGET_DAYS"],
            "dmax": cfg["DMAX_DAYS"],
            "theta": cfg["THETA"],
            "version": cfg["APP_VERSION"],
        },
        "active_path": request.url.path,
        "page_id": page_id or request.url.path,
        "wb_csrf": wb_csrf,
        "wb_user": wb_user,
        "get_flashed_messages": get_flashed_messages,
        "url_for": url_for_helper,
    }
    payload.update(context)
    return templates.TemplateResponse(
        request=request,
        name=template_name,
        context=payload,
        status_code=status_code,
    )
