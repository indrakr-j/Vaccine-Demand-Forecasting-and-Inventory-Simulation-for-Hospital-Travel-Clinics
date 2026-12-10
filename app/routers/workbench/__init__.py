"""Workbench route registration: auth, admin and user routers."""

from __future__ import annotations

import os

from fastapi import FastAPI, Request

from app.services.workbench.store import WorkbenchStore, load_store


def register_workbench_routers(app: FastAPI) -> None:
    """Attach auth/admin/user routers and initialize the PostgreSQL workbench store."""
    from app.routers.workbench import admin_pages, auth_pages, user_pages

    store = load_store(app)
    app.state.workbench_store = store
    for module in (auth_pages, admin_pages, user_pages):
        app.include_router(module.router)

    seed_admin(
        store,
        email=os.getenv("ADMIN_EMAIL") or "admin@vwplat.local",
        password=os.getenv("ADMIN_PASSWORD") or "ChangeMe@2026",
    )


def seed_admin(store: WorkbenchStore, email: str, password: str) -> bool:
    """Create the platform admin if none exists. Returns True when created."""
    from app.services.workbench.auth import hash_password

    if store.get_user(email=email):
        return False
    store.create_user(email=email, password_hash=hash_password(password), role="admin")
    return True


def wb_store(app_or_request: FastAPI | Request) -> WorkbenchStore:
    """Return the workbench store from a FastAPI app or Request."""
    if isinstance(app_or_request, FastAPI):
        return app_or_request.state.workbench_store
    return app_or_request.app.state.workbench_store
