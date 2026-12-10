"""FastAPI router registration for the web application."""

from __future__ import annotations

from fastapi import FastAPI


def register_routers(app: FastAPI) -> None:
    """Attach every HTTP router to the FastAPI application."""
    from app.routers.admin import router as admin_router
    from app.routers.compare import router as compare_router
    from app.routers.forecast import router as forecast_router
    from app.routers.inventory import router as inventory_router
    from app.routers.main import router as main_router
    from app.routers.replay import router as replay_router
    from app.routers.workbench import register_workbench_routers

    app.include_router(main_router)
    app.include_router(forecast_router)
    app.include_router(inventory_router)
    app.include_router(compare_router)
    app.include_router(replay_router)
    app.include_router(admin_router)
    register_workbench_routers(app)
