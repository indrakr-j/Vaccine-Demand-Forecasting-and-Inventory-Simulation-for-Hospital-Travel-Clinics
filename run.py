"""Development and ASGI entry point.

The module-level ``app`` object is the ASGI entry point for Uvicorn
(``uvicorn run:app``) or Gunicorn with ``UvicornWorker``.
"""

from __future__ import annotations

import os
import socket
import sys

import uvicorn

from sqlalchemy.exc import OperationalError

from app import create_app

try:
    app = create_app()
except OperationalError as err:
    print("\n[ERROR] Could not connect to PostgreSQL database.")
    print(f"        Details: {err.orig}")
    print("        Ensure PostgreSQL is running and DATABASE_URL (or POSTGRES_* in .env) is configured.\n")
    sys.exit(1)


def find_available_port(host: str, start_port: int, max_attempts: int = 10) -> int:
    """Find the first available TCP port starting from start_port."""
    for offset in range(max_attempts):
        candidate = start_port + offset
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((host, candidate))
                return candidate
        except OSError:
            continue
    return start_port


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    desired_port = int(os.getenv("PORT", "8000"))

    bind_check_host = "127.0.0.1" if host == "0.0.0.0" else host
    actual_port = find_available_port(bind_check_host, desired_port)

    if actual_port != desired_port:
        print(f"[NOTE] Port {desired_port} is currently in use. Auto-switching to port {actual_port}.")

    use_reload = os.getenv("UVICORN_RELOAD", "false").lower() in ("1", "true")
    debug_mode = bool(app.state.config.get("DEBUG", False))

    print("\n=======================================================")
    print(" Vaccine Intelligence Platform (FastAPI + PostgreSQL)")
    print(f" Open your browser: http://127.0.0.1:{actual_port}")
    print(f" OpenAPI Docs:      http://127.0.0.1:{actual_port}/docs")
    print("=======================================================\n")

    try:
        uvicorn.run(
            "run:app" if use_reload else app,
            host=host,
            port=actual_port,
            reload=use_reload,
            log_level="debug" if debug_mode else "info",
        )
    except OSError as err:
        print(f"[ERROR] Could not start server on {host}:{actual_port}: {err}")
        sys.exit(1)
