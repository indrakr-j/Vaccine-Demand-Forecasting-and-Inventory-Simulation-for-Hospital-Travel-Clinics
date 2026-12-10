"""HTTP contract tests: pages, health, validation, error envelopes and APIs."""

from __future__ import annotations

import pytest
from fastapi import FastAPI

from app.utils.errors import DomainError, register_error_handlers
from config import build_postgres_url
from conftest import make_app, make_client

# Built at runtime so the retired working name never appears in the repository.
FORBIDDEN_BRAND = "Vax" + "Sim"


# ------------------------------------------------------------------- config


def test_default_database_url_targets_postgresql(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("POSTGRES_HOST", "db.internal")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_DB", "vaccine_intelligence")
    monkeypatch.setenv("POSTGRES_USER", "vaccine")
    monkeypatch.setenv("POSTGRES_PASSWORD", "secret")
    assert (
        build_postgres_url()
        == "postgresql+psycopg2://vaccine:secret@db.internal:5432/vaccine_intelligence"
    )


# ------------------------------------------------------------------- pages


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["service"] == "vaccine-intelligence-platform"
    assert payload["framework"] == "fastapi"
    assert payload["database"]["connected"] is True
    assert payload["monte_carlo_iterations"] == 200
    assert set(payload["optional_dependencies"]) >= {"xgboost", "lightgbm", "optuna"}


def test_openapi_docs_available(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert "/api/forecast" in schema["paths"]
    assert "/api/inventory" in schema["paths"]


def test_index_page_renders_workspace(client):
    response = client.get("/")
    assert response.status_code == 200
    html = response.text
    assert "Vaccine Intelligence Platform" in html
    assert (
        "A Data-Driven Framework for Vaccine Demand Forecasting and Inventory "
        "Simulation in a Hospital Travel Clinic"
    ) in html
    assert "SCS104" in html
    assert "Certified site-specific safety review required." in html
    assert "forecastForm" in html
    assert "inventoryForm" in html
    assert "compareForm" in html
    assert "replayForm" in html
    assert "js/main.js" in html
    assert FORBIDDEN_BRAND not in html
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "Content-Security-Policy" in response.headers


def test_admin_page_renders(client):
    response = client.get("/admin")
    assert response.status_code == 200
    html = response.text
    assert "Admin" in html
    assert "uploadForm" in html
    assert "datasetBody" in html
    assert 'data-page="admin.admin_page"' in html
    assert FORBIDDEN_BRAND not in html


def test_static_module_entry(client):
    response = client.get("/static/js/main.js")
    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    assert "initIndexModules" in response.text


def test_favicon_redirects_to_svg(client):
    response = client.get("/favicon.ico", follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/static/img/favicon.svg")


def test_unknown_api_path_returns_json_404(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    payload = response.json()
    assert payload["error"] == "not_found"
    assert payload["message"]


def test_unknown_page_returns_html_404(client):
    response = client.get("/does-not-exist")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("text/html")
    assert "not_found" in response.text


# -------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"vaccine": "MMR"},
        {"vaccine": "DPT", "horizon": 3},
        {"vaccine": "DPT", "model": "prophet"},
        {"vaccine": "DPT", "trials": 0},
    ],
)
def test_forecast_validation_returns_400(client, payload):
    response = client.post("/api/forecast", json=payload)
    assert response.status_code == 400
    body = response.json()
    assert body["error"] == "validation_error"
    assert body["message"]


def test_forecast_requires_json_content_type(client):
    response = client.post(
        "/api/forecast",
        content="vaccine=DPT",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert response.status_code == 400
    assert response.json()["error"] == "validation_error"


def test_inventory_band_validation(client):
    response = client.post(
        "/api/inventory",
        json={"vaccine": "DPT", "target_days": 60, "dmax": 60},
    )
    assert response.status_code == 400
    assert "dmax" in response.json()["message"]


def test_replay_validation(client):
    response = client.post("/api/replay", json={"vaccine": "DPT", "horizon": 30})
    assert response.status_code == 400
    assert response.json()["error"] == "validation_error"


def test_compare_validation(client):
    response = client.post("/api/compare", json={"model": "prophet"})
    assert response.status_code == 400
    assert response.json()["error"] == "validation_error"


# --------------------------------------------------------------------- APIs


def test_forecast_api_contract(client, forecast_params, forecast_payload):
    response = client.post("/api/forecast", json=forecast_params)
    assert response.status_code == 200
    assert response.headers["X-Cache"] in {"HIT", "MISS"}
    payload = response.json()
    assert payload["vaccine"]["code"] == forecast_params["vaccine"]
    assert payload["request"]["horizon"] == forecast_params["horizon"]
    assert "cached" in payload
    assert payload["chart"]["split_index"] == len(payload["chart"]["labels"]) - forecast_params["horizon"]
    assert payload["metrics"]["mae"] == pytest.approx(forecast_payload["metrics"]["mae"])
    assert len(payload["benchmark"]) >= 2
    assert payload["features"]["rows"] > 100


def test_inventory_api_contract(client, inventory_params):
    response = client.post("/api/inventory", json=inventory_params)
    assert response.status_code == 200
    payload = response.json()
    assert payload["request"]["percentile"] == 95
    assert payload["iterations"] == 200
    assert payload["q_star"] >= 1
    assert len(payload["rop_curve"]) == inventory_params["horizon"]
    assert len(payload["forecast_curve"]) == inventory_params["horizon"]
    assert payload["constraints"]["theta"] == pytest.approx(0.05)
    assert payload["dos_distribution"]["histogram"]["counts"]


def test_replay_api_contract(client):
    response = client.post(
        "/api/replay", json={"vaccine": "DPT", "percentile": 95, "horizon": 60}
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["horizon"] == 60
    assert len(payload["labels"]) == 60
    assert [item["percentile"] for item in payload["series"]] == [50, 95, 99]
    assert len(payload["summary"]) == 3
    assert payload["selected"]["percentile"] == 95


def test_compare_api_contract(client):
    response = client.post(
        "/api/compare",
        json={"percentile": 95, "model": "lightgbm", "trials": 1},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["percentile"] == 95
    assert len(payload["results"]) == 4
    assert payload["aggregate"]["vaccines"] == 4
    assert payload["aggregate"]["successful"] >= 1
    assert len(payload["chart"]["labels"]) == 4
    assert isinstance(payload["notes"], list) and payload["notes"]


def test_response_cache_ttl_and_headers(tmp_path):
    cached_app = make_app(
        tmp_path,
        CACHE_TYPE="SimpleCache",
        CACHE_DEFAULT_TIMEOUT=300,
    )
    with make_client(cached_app) as local_client:
        params = {"vaccine": "JEC", "horizon": 7, "model": "lightgbm", "trials": 1}

        first = local_client.post("/api/forecast", json=params)
        assert first.status_code == 200
        assert first.headers["X-Cache"] == "MISS"
        assert first.json()["cached"] is False
        assert first.headers["Cache-Control"] == "no-store"

        second = local_client.post("/api/forecast", json=params)
        assert second.status_code == 200
        assert second.headers["X-Cache"] == "HIT"
        assert second.json()["cached"] is True
        assert second.json()["metrics"]["mae"] == first.json()["metrics"]["mae"]


# --------------------------------------------------------------------- admin


def test_admin_overview_without_token(client):
    response = client.get("/api/admin/overview")
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["datasets"]) == 4
    assert payload["runtime"]["monte_carlo_iterations"] == 200
    assert payload["runtime"]["admin_protected"] is False
    assert payload["data_version"]
    assert isinstance(payload["events"], list)


def test_admin_token_guard(tmp_path):
    protected = make_app(tmp_path, ADMIN_TOKEN="test-token")
    with make_client(protected) as local_client:
        denied = local_client.get("/api/admin/overview")
        assert denied.status_code == 401
        assert denied.json()["error"] == "unauthorized"

        allowed = local_client.get(
            "/api/admin/overview", headers={"X-Admin-Token": "test-token"}
        )
        assert allowed.status_code == 200
        assert allowed.json()["runtime"]["admin_protected"] is True

        catalogue = local_client.get(
            "/api/admin/catalogue", headers={"X-Admin-Token": "test-token"}
        )
        assert catalogue.status_code == 200
        assert catalogue.json()["count"] == 4


def test_admin_upload_and_reset_round_trip(client):
    import pandas as pd

    dates = [stamp.date().isoformat() for stamp in pd.date_range("2022-01-01", periods=400)]
    rows = ["date,demand,advance_bookings"]
    rows += [
        f"{date},{(index % 9) + 3},{(index % 4) + 1}"
        for index, date in enumerate(dates)
    ]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    upload = client.post(
        "/api/admin/upload",
        data={"vaccine": "VER"},
        files={"file": ("ver.csv", csv_bytes, "text/csv")},
    )
    assert upload.status_code == 200
    body = upload.json()
    assert body["status"] == "ok"
    assert body["dataset"]["source"] == "Uploaded CSV"
    assert body["dataset"]["rows"] == len(dates)

    reset = client.post("/api/admin/reset/VER")
    assert reset.status_code == 200
    assert reset.json()["dataset"]["source"] == "Synthetic generator"
    assert reset.json()["removed_upload"] is True


def test_admin_upload_rejects_short_series(client):
    csv_bytes = b"date,demand\n2022-01-01,10\n2022-01-02,11\n"
    response = client.post(
        "/api/admin/upload",
        data={"vaccine": "DPT"},
        files={"file": ("short.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 400
    assert response.json()["error"] == "validation_error"


def test_admin_upload_rejects_covid_disruption_window(client):
    import pandas as pd

    dates = [stamp.date().isoformat() for stamp in pd.date_range("2020-01-01", periods=400)]
    rows = ["date,demand"] + [f"{date},{5 + index % 7}" for index, date in enumerate(dates)]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    response = client.post(
        "/api/admin/upload",
        data={"vaccine": "DPT"},
        files={"file": ("covid.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["error"] == "validation_error"
    assert "2022" in body["message"]


def test_admin_cache_clear(client):
    response = client.post("/api/admin/cache/clear")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# ------------------------------------------------------------ error handler


def _error_app() -> FastAPI:
    mini = FastAPI()
    register_error_handlers(mini)

    @mini.get("/api/domain")
    def domain():
        raise DomainError("Days-of-supply band is invalid.")

    @mini.get("/api/boom")
    def boom():
        raise RuntimeError("secret internals")

    return mini


def test_domain_error_envelope():
    with make_client(_error_app(), raise_server_exceptions=False) as local_client:
        response = local_client.get("/api/domain")
        assert response.status_code == 422
        payload = response.json()
        assert payload["error"] == "domain_error"
        assert payload["message"] == "Days-of-supply band is invalid."


def test_internal_error_envelope_hides_details():
    with make_client(_error_app(), raise_server_exceptions=False) as local_client:
        response = local_client.get("/api/boom")
        assert response.status_code == 500
        payload = response.json()
        assert payload["error"] == "internal_error"
        assert "secret internals" not in payload["message"]
