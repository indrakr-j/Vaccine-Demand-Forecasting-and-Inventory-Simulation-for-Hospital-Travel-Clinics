"""Authentication + session handling for the workbench (admin + user roles).

Sessions use Starlette's signed ``SessionMiddleware`` cookie. A CSRF token is
bound to the session and verified on every mutating request. Password hashing
uses PBKDF2-HMAC-SHA256 via Python's standard ``hashlib`` and ``hmac``.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import uuid
from typing import Any

from fastapi import Request
from fastapi.responses import RedirectResponse

from app.services.workbench.store import WorkbenchStore
from app.utils.errors import AppError, ValidationError

PASSWORD_RE = re.compile(r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z\d@#$%^&*_.+-_!]{8,}$")
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")

ADMIN_ROLES = {"admin"}
_PBKDF2_ITERATIONS = 600_000


def flash(request: Request, message: str, category: str = "info") -> None:
    """Queue a flash message into the signed Starlette session."""
    flashes = list(request.session.get("_flashes") or [])
    flashes.append([category, message])
    request.session["_flashes"] = flashes


def pop_flashed_messages(request: Request, with_categories: bool = False) -> list[Any]:
    """Pop and return queued flash messages from the session."""
    flashes = list(request.session.pop("_flashes", []))
    if with_categories:
        return [(item[0], item[1]) for item in flashes]
    return [item[1] for item in flashes]


def is_admin(user: dict[str, Any] | None) -> bool:
    """True when the user is an administrator."""
    return bool(user) and user["role"] in ADMIN_ROLES


def current_user_id(request: Request) -> int | None:
    """Session user id, if signed in."""
    value = request.session.get("wb_user_id")
    return int(value) if value else None


def is_signed_in(request: Request) -> bool:
    """True when a user is authenticated."""
    return current_user_id(request) is not None


def sign_in(request: Request, store: WorkbenchStore, user: dict[str, Any]) -> dict[str, Any]:
    """Store the auth session and refresh login counters."""
    request.session["wb_user_id"] = int(user["id"])
    request.session["wb_role"] = user["role"]
    request.session["wb_csrf"] = request.session.get("wb_csrf") or uuid.uuid4().hex
    request.session["wb_remember"] = bool(request.session.get("wb_remember"))
    store.touch_login(int(user["id"]))
    store.audit(
        int(user["id"]),
        "login",
        detail=f"{user['role']} user logged in",
    )
    return store.get_user(int(user["id"])) or user


def sign_out(request: Request, store: WorkbenchStore, user_id: int | None = None) -> None:
    """Clear the auth session and audit the logout."""
    if user_id is None:
        user_id = current_user_id(request)
    request.session.clear()
    request.session["wb_csrf"] = uuid.uuid4().hex
    if user_id is not None:
        store.audit(int(user_id), "logout", detail="user signed out")


def csrf_token(request: Request) -> str:
    """Return (and lazily create) the CSRF token for this session."""
    if not request.session.get("wb_csrf"):
        request.session["wb_csrf"] = uuid.uuid4().hex
    return str(request.session["wb_csrf"])


def require_csrf(request: Request, value: str | None) -> None:
    """Validate the session CSRF token for mutating requests."""
    expected = request.session.get("wb_csrf")
    if not expected or not hmac.compare_digest(str(value or ""), str(expected)):
        raise ValidationError("Missing or invalid CSRF token.", details={"field": "csrf_token"})


def validate_email(email: str) -> str:
    """Normalise + validate an email address."""
    normalized = str(email or "").strip().lower()
    if not EMAIL_RE.match(normalized):
        raise ValidationError("Enter a valid email address.", details={"field": "email"})
    return normalized


def validate_password(password: str) -> str:
    """Validate password strength and return the raw value."""
    if not PASSWORD_RE.match(str(password or "")):
        raise ValidationError(
            "Password must be 8+ characters and include a letter and a digit.",
            details={"field": "password"},
        )
    return str(password)


def hash_password(password: str) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256."""
    raw = validate_password(password)
    salt = secrets.token_hex(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256", raw.encode("utf-8"), salt.encode("utf-8"), _PBKDF2_ITERATIONS
    ).hex()
    return f"pbkdf2:sha256:{_PBKDF2_ITERATIONS}${salt}${derived}"


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a candidate password against a stored PBKDF2-SHA256 hash."""
    try:
        method, salt, expected_hex = password_hash.split("$", 2)
        parts = method.split(":")
        if len(parts) < 2 or parts[0] != "pbkdf2" or parts[1] != "sha256":
            return False
        iterations = int(parts[2]) if len(parts) == 3 else _PBKDF2_ITERATIONS
        derived = hashlib.pbkdf2_hmac(
            "sha256",
            str(password or "").encode("utf-8"),
            salt.encode("utf-8"),
            iterations,
        ).hex()
        return hmac.compare_digest(derived, expected_hex)
    except Exception:
        return False


def check_credentials(store: WorkbenchStore, email: str, password: str) -> dict[str, Any]:
    """Authenticate, raising ValidationError on mismatch."""
    user = store.get_user(email=email)
    if user is None or not verify_password(password, user["password_hash"]):
        raise ValidationError("Invalid email or password.")
    if not user["is_active"]:
        raise AppError("Account is deactivated.", error="account_inactive", status_code=403)
    return store.get_user(user["id"]) or user


def register_user(store: WorkbenchStore, email: str, password: str, role: str = "user") -> dict[str, Any]:
    """Register a new account without signing it in (explicit sign-in flows)."""
    role = role if role in {"admin", "user"} else "user"
    user = store.create_user(
        email=validate_email(email),
        password_hash=hash_password(password),
        role=role,
    )
    store.audit(user["id"], "register", detail=f"new {role} account created")
    return user


def remember_me(request: Request) -> None:
    """Enable the remember-me flag for this session."""
    request.session["wb_remember"] = True


def _redirect_after_login(request: Request) -> RedirectResponse:
    """Return to the admin dashboard for admins, user home otherwise."""
    role = request.session.get("wb_role", "user")
    target = "/admin/" if role == "admin" else "/user/"
    return RedirectResponse(url=target, status_code=302)


def login_or_redirect(request: Request, store: WorkbenchStore, email: str, password: str) -> RedirectResponse:
    """Authenticate and redirect."""
    user = check_credentials(store, email, password)
    sign_in(request, store, user)
    return _redirect_after_login(request)


def logout_and_redirect(request: Request, store: WorkbenchStore) -> RedirectResponse:
    """Sign out and redirect to the login page."""
    user_id = current_user_id(request)
    sign_out(request, store, user_id)
    return RedirectResponse(url="/login", status_code=302)
