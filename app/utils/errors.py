"""Typed application errors and consistent FastAPI JSON/HTML error handlers."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("vaccine_intelligence.errors")


class AppError(Exception):
    """Base class for expected application errors.

    Attributes:
        message: Human-readable explanation safe to return to clients.
        error: Stable machine-readable code.
        status_code: HTTP status code.
        details: Optional structured context.
    """

    status_code = 500
    error = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        error: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error is not None:
            self.error = error
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        """Serialize the error into the public JSON envelope."""
        payload: dict[str, Any] = {"error": self.error, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


class ValidationError(AppError):
    """Malformed or out-of-range client input (HTTP 400)."""

    status_code = 400
    error = "validation_error"


class DomainError(AppError):
    """Request is well-formed but violates a domain constraint (HTTP 422)."""

    status_code = 422
    error = "domain_error"


class NotFoundError(AppError):
    """Requested research artefact does not exist (HTTP 404)."""

    status_code = 404
    error = "not_found"


def _wants_json(request: Request) -> bool:
    """Return True when the client expects a machine-readable error."""
    content_type = request.headers.get("content-type", "")
    accept = request.headers.get("accept", "")
    return (
        request.url.path.startswith("/api/")
        or "application/json" in content_type.lower()
        or ("application/json" in accept.lower() and "text/html" not in accept.lower())
    )


def _render_error_html(request: Request, *, status_code: int, error: str, message: str):
    """Render ``error.html`` when templates are configured, else fallback HTML."""
    from fastapi.responses import HTMLResponse

    render_fn = getattr(request.app.state, "render_template", None)
    if render_fn is not None:
        return render_fn(
            request,
            "error.html",
            status_code=status_code,
            error=error,
            message=message,
        )
    return HTMLResponse(
        content=f"<html><body><h1>{status_code} {error}</h1><p>{message}</p></body></html>",
        status_code=status_code,
    )


def register_error_handlers(app: FastAPI) -> None:
    """Attach global error handlers to a FastAPI application."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError):
        logger.warning(
            "application error",
            extra={
                "event": "app_error",
                "error_code": exc.error,
                "status": exc.status_code,
                "path": request.url.path,
            },
        )
        if _wants_json(request):
            return JSONResponse(exc.to_dict(), status_code=exc.status_code)
        return _render_error_html(
            request,
            status_code=exc.status_code,
            error=exc.error,
            message=exc.message,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(request: Request, exc: RequestValidationError):
        message = "Request validation failed."
        if exc.errors():
            first = exc.errors()[0]
            loc = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
            msg = first.get("msg", message)
            message = f"'{loc}': {msg}" if loc else msg
        if _wants_json(request):
            return JSONResponse(
                {"error": "validation_error", "message": message},
                status_code=400,
            )
        return _render_error_html(
            request,
            status_code=400,
            error="validation_error",
            message=message,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, exc: StarletteHTTPException):
        code = exc.status_code or 500
        name = "not_found" if code == 404 else f"http_{code}"
        message = str(exc.detail or "The request could not be completed.")
        if _wants_json(request):
            return JSONResponse({"error": name, "message": message}, status_code=code)
        return _render_error_html(
            request,
            status_code=code,
            error=name,
            message=message,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception):
        logger.exception(
            "unhandled exception",
            extra={"event": "unhandled_error", "path": request.url.path},
        )
        cfg = getattr(request.app.state, "config", {})
        if _wants_json(request) or cfg.get("TESTING"):
            return JSONResponse(
                {
                    "error": "internal_error",
                    "message": "An unexpected error occurred while processing the request.",
                },
                status_code=500,
            )
        return _render_error_html(
            request,
            status_code=500,
            error="internal_error",
            message="An unexpected error occurred while processing the request.",
        )
