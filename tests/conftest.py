"""Shared pytest fixtures for the FastAPI + PostgreSQL test suite.

The suite runs against a temporary data directory so it never touches the
developer's ``data/`` artefacts. When ``TEST_DATABASE_URL`` is set, tests run
directly against that PostgreSQL database; otherwise an isolated temporary
SQLAlchemy database file is used inside the pytest temp directory.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAST_CONFIG = {
    "ENV": "testing",
    "TESTING": True,
    "DEBUG": False,
    "SECRET_KEY": "test-secret",
    "DATA_DAYS": 900,
    "DATA_START": "2022-01-01",
    "MC_ITERATIONS": 200,
    "DEFAULT_HORIZON": 30,
    "DEFAULT_TRIALS": 1,
    "MAX_TRIALS": 4,
    "REPLAY_DAYS": 180,
    "CACHE_TYPE": "NullCache",
    "CACHE_DEFAULT_TIMEOUT": 0,
    "RATELIMIT_ENABLED": False,
    "N_JOBS": 1,
    "LOG_LEVEL": "WARNING",
    "LOG_JSON": False,
    "ADMIN_TOKEN": "",
}


def make_app(data_dir: Path, **overrides):
    """Create a FastAPI app with the fast, deterministic test configuration."""
    from app import create_app

    db_url = overrides.pop("DATABASE_URL", None) or os.getenv("TEST_DATABASE_URL", "").strip()
    if not db_url:
        db_url = f"sqlite+pysqlite:///{(data_dir / 'test_harness.db').as_posix()}"

    config = {
        **FAST_CONFIG,
        "DATA_DIR": str(data_dir),
        "DATABASE_URL": db_url,
        **overrides,
    }
    return create_app(config)


@pytest.fixture(scope="session")
def app(tmp_path_factory):
    return make_app(tmp_path_factory.mktemp("vaccine-data"))


class SyncASGITestClient:
    """Synchronous wrapper over ``httpx.AsyncClient`` + ``ASGITransport``."""

    def __init__(self, app, *, raise_server_exceptions: bool = True) -> None:
        self._runner = asyncio.Runner()
        self._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=app,
                raise_app_exceptions=raise_server_exceptions,
            ),
            base_url="http://testserver",
            follow_redirects=True,
        )

    def __enter__(self) -> "SyncASGITestClient":
        self._runner.__enter__()
        self._runner.run(self._client.__aenter__())
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._runner.run(self._client.__aexit__(exc_type, exc, tb))
        self._runner.__exit__(exc_type, exc, tb)

    @property
    def cookies(self):
        return self._client.cookies

    def get(self, url: str, **kwargs) -> httpx.Response:
        return self._runner.run(self._client.get(url, **kwargs))

    def post(self, url: str, **kwargs) -> httpx.Response:
        return self._runner.run(self._client.post(url, **kwargs))


def make_client(app, *, raise_server_exceptions: bool = True) -> SyncASGITestClient:
    """Create a synchronous ASGI test client compatible with httpx 0.27+ / 0.28+."""
    return SyncASGITestClient(app, raise_server_exceptions=raise_server_exceptions)


@pytest.fixture(scope="session")
def client(app):
    with make_client(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def services(app):
    return app.state.services


# --------------------------------------------------------------------- payloads


@pytest.fixture(scope="session")
def forecast_params():
    return {"vaccine": "DPT", "horizon": 14, "model": "lightgbm", "trials": 1}


@pytest.fixture(scope="session")
def forecast_payload(services, forecast_params):
    return services.forecast.forecast(
        forecast_params["vaccine"],
        horizon=forecast_params["horizon"],
        model=forecast_params["model"],
        trials=forecast_params["trials"],
    )


@pytest.fixture(scope="session")
def inventory_params():
    return {
        "vaccine": "FLU",
        "percentile": 95,
        "horizon": 30,
        "lead_time": 5,
        "target_days": 45,
        "dmax": 60,
        "theta": 0.05,
        "model": "lightgbm",
        "trials": 1,
    }


@pytest.fixture(scope="session")
def inventory_payload(services, inventory_params):
    return services.inventory.analyze(
        inventory_params["vaccine"],
        percentile=inventory_params["percentile"],
        horizon=inventory_params["horizon"],
        lead_time=inventory_params["lead_time"],
        target_days=inventory_params["target_days"],
        dmax=inventory_params["dmax"],
        theta=inventory_params["theta"],
        model=inventory_params["model"],
        trials=inventory_params["trials"],
    )


@pytest.fixture(scope="session")
def replay_payload(services):
    return services.simulation.replay("DPT", percentile=95, horizon=60)


# ------------------------------------------------------------- workbench store

WORKBENCH_USER_EMAIL = "http-test-admin@example.com"


@pytest.fixture(scope="session")
def workbench_store(app):
    store = app.state.workbench_store
    user = store.get_user(email=WORKBENCH_USER_EMAIL)
    if user is None:
        from app.services.workbench.auth import hash_password

        user = store.create_user(
            email=WORKBENCH_USER_EMAIL,
            password_hash=hash_password("Test123456!"),
            role="admin",
        )
    if not user["is_active"]:
        store.update_user(user["id"], is_active=1)
    return store


@pytest.fixture(scope="session")
def wb_user_id(workbench_store):
    user = workbench_store.get_user(email=WORKBENCH_USER_EMAIL)
    return user["id"]


def _sample_frame(rows: int = 120, seed: int = 7):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 70, size=rows).astype(float),
            "visits": rng.integers(0, 8, size=rows).astype(float),
            "region": np.random.choice(["north", "south"], size=rows),
            "target": rng.integers(0, 2, size=rows).astype(int),
        }
    )


@pytest.fixture(scope="session")
def sample_csv():
    return _sample_frame().to_csv(index=False).encode("utf-8")
