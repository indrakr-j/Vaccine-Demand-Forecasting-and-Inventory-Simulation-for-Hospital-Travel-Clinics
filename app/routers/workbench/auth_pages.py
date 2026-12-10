"""Auth controllers: Admin Login, User Login, User Register, Logout."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import RedirectResponse

from app.extensions import rate_limit
from app.routers.workbench import wb_store
from app.services.workbench.auth import (
    csrf_token,
    current_user_id,
    flash,
    hash_password,
    login_or_redirect,
    logout_and_redirect,
    register_user,
    require_csrf,
    sign_in,
)
from app.templating import render_template
from app.utils.errors import ValidationError

router = APIRouter()


class RedirectException(Exception):
    """Internal control-flow exception mapped to an HTTP 302 redirect."""

    def __init__(self, url: str, status_code: int = 302) -> None:
        self.url = url
        self.status_code = status_code


def current_user(request: Request) -> dict[str, Any] | None:
    """Return the currently authenticated user row, if signed in."""
    store = wb_store(request)
    user_id = current_user_id(request)
    return store.get_user(user_id) if user_id else None


def require_signed_in(request: Request) -> dict[str, Any]:
    """FastAPI dependency redirecting anonymous visitors to the login page."""
    user = current_user(request)
    if user is None:
        flash(request, "Sign in to continue.", "warn")
        raise RedirectException("/login")
    return user


def require_role(role: str):
    """FastAPI dependency restricting a route to a signed-in user of ``role``."""

    def dependency(request: Request) -> dict[str, Any]:
        user = current_user(request)
        if user is None:
            flash(request, "Sign in to continue.", "warn")
            raise RedirectException("/login")
        if user["role"] != role:
            flash(
                request,
                f"You need {'admin' if role == 'admin' else 'user'} access.",
                "warn",
            )
            raise RedirectException("/admin/" if user["role"] == "admin" else "/user/")
        return user

    return dependency


def _after_login_redirect(role: str) -> RedirectResponse:
    return RedirectResponse(url="/admin/" if role == "admin" else "/user/", status_code=302)


@router.get("/login")
async def login(request: Request):
    """Sign-in screen shared by admins and users."""
    if current_user_id(request):
        user = current_user(request)
        if user:
            return _after_login_redirect(user["role"])
    return render_template(request, "workbench/auth/login.html", csrf_token=csrf_token(request))


@router.get("/admin/login")
async def admin_login(request: Request):
    """Admin-focused sign-in screen."""
    if current_user_id(request):
        return _after_login_redirect("admin")
    return render_template(
        request,
        "workbench/auth/login.html",
        csrf_token=csrf_token(request),
        preferred_role="admin",
    )


@router.get("/user/login")
async def user_login(request: Request):
    """User-focused sign-in screen."""
    if current_user_id(request):
        return _after_login_redirect("user")
    return render_template(
        request,
        "workbench/auth/login.html",
        csrf_token=csrf_token(request),
        preferred_role="user",
    )


@router.get("/workbench/home")
@router.get("/workbench/home/{role}")
async def home(request: Request, role: str | None = None):
    """After-login landing page: admins go to the admin dashboard."""
    user = current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    if role == "admin":
        return RedirectResponse(url="/admin/", status_code=302)
    if role == "user":
        return RedirectResponse(url="/user/", status_code=302)
    return _after_login_redirect(user["role"])


@router.post("/login", dependencies=[Depends(rate_limit("8 per minute"))])
async def login_post(request: Request):
    """Authenticate email + password; redirects by role."""
    form = await request.form()
    require_csrf(request, str(form.get("csrf_token") or ""))
    email = str(form.get("email") or "").strip()
    password = str(form.get("password") or "")
    if not email or not password:
        flash(request, "Enter your email and password.", "warn")
        return RedirectResponse(url="/login", status_code=302)
    return login_or_redirect(request, wb_store(request), email, password)


@router.get("/user/register")
async def register(request: Request):
    """Public account-creation form for end users."""
    if current_user_id(request):
        user = current_user(request)
        return RedirectResponse(url="/user/" if user and user["role"] == "user" else "/admin/", status_code=302)
    return render_template(request, "workbench/auth/register.html", csrf_token=csrf_token(request))


@router.post("/user/register", dependencies=[Depends(rate_limit("5 per minute"))])
async def register_post(request: Request):
    """Create an account; new users land on the user dashboard."""
    form = await request.form()
    require_csrf(request, str(form.get("csrf_token") or ""))
    email = str(form.get("email") or "").strip()
    password = str(form.get("password") or "")
    confirm = str(form.get("confirm_password") or "")
    if not email or not password:
        flash(request, "Enter an email and a password.", "warn")
        return RedirectResponse(url="/user/register", status_code=302)
    if password != confirm:
        flash(request, "Passwords do not match.", "warn")
        return RedirectResponse(url="/user/register", status_code=302)
    store = wb_store(request)
    try:
        user = register_user(store, email, password, role="user")
    except ValidationError as exc:
        flash(request, exc.message, "error")
        return RedirectResponse(url="/user/register", status_code=302)
    sign_in(request, store, user)
    return RedirectResponse(url="/user/", status_code=302)


@router.get("/logout")
async def logout(request: Request):
    """Sign out and return to the login page."""
    return logout_and_redirect(request, wb_store(request))


@router.get("/demo/admin")
async def demo_admin(request: Request):
    """Instant 1-click login as Administrator."""
    store = wb_store(request)
    user = store.get_user(email="admin@vwplat.local")
    if not user:
        user = store.create_user("admin@vwplat.local", hash_password("ChangeMe@2026"), role="admin")
    sign_in(request, store, user)
    flash(request, "Signed in successfully as Administrator (Demo Mode).", "success")
    return RedirectResponse(url="/admin/", status_code=302)


@router.get("/demo/user")
async def demo_user(request: Request):
    """Instant 1-click login as Clinician User."""
    store = wb_store(request)
    user = store.get_user(email="user@hospital.local")
    if not user:
        user = store.create_user("user@hospital.local", hash_password("ChangeMe@2026"), role="user")
    sign_in(request, store, user)
    flash(request, "Signed in successfully as Clinician User (Demo Mode).", "success")
    return RedirectResponse(url="/user/", status_code=302)
