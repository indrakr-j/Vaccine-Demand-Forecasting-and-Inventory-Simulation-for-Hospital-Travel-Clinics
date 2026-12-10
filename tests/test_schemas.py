"""Validation tests for API request schemas (HTTP 400 boundary)."""

from __future__ import annotations

import pytest

from app.models.schemas import (
    CompareRequest,
    ForecastRequest,
    InventoryRequest,
    ReplayRequest,
)
from app.utils.errors import ValidationError


def test_forecast_defaults_and_normalisation():
    request = ForecastRequest.from_payload({"vaccine": " dpt "})
    assert request.vaccine == "DPT"
    assert request.horizon == 90
    assert request.model == "auto"
    assert request.trials == 3
    assert request.to_dict()["vaccine"] == "DPT"


def test_forecast_accepts_numeric_strings():
    request = ForecastRequest.from_payload(
        {"vaccine": "FLU", "horizon": "30", "trials": "2", "model": "XGBoost"}
    )
    assert request.horizon == 30
    assert request.trials == 2
    assert request.model == "xgboost"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"vaccine": "UNKNOWN"},
        {"vaccine": "DPT", "horizon": 6},
        {"vaccine": "DPT", "horizon": 181},
        {"vaccine": "DPT", "horizon": 10.5},
        {"vaccine": "DPT", "horizon": True},
        {"vaccine": "DPT", "model": "prophet"},
        {"vaccine": "DPT", "trials": 0},
        {"vaccine": "DPT", "trials": 21},
    ],
)
def test_forecast_rejects_invalid_payloads(payload):
    with pytest.raises(ValidationError):
        ForecastRequest.from_payload(payload)


def test_forecast_rejects_non_mapping():
    with pytest.raises(ValidationError):
        ForecastRequest.from_payload(["vaccine", "DPT"])  # type: ignore[arg-type]


def test_inventory_defaults():
    request = InventoryRequest.from_payload({"vaccine": "JEC"})
    assert request.percentile == 95
    assert request.lead_time == 5
    assert request.target_days == 45
    assert request.dmax == 60
    assert request.theta == pytest.approx(0.05)


def test_inventory_requires_dmax_above_target():
    with pytest.raises(ValidationError):
        InventoryRequest.from_payload({"vaccine": "JEC", "target_days": 60, "dmax": 60})
    with pytest.raises(ValidationError):
        InventoryRequest.from_payload({"vaccine": "JEC", "target_days": 70, "dmax": 60})


@pytest.mark.parametrize(
    "payload",
    [
        {"vaccine": "JEC", "percentile": 90},
        {"vaccine": "JEC", "percentile": 100},
        {"vaccine": "JEC", "theta": 0.0},
        {"vaccine": "JEC", "theta": 0.51},
        {"vaccine": "JEC", "lead_time": 0},
        {"vaccine": "JEC", "lead_time": 31},
        {"vaccine": "JEC", "dmax": 9},
        {"vaccine": "JEC", "target_days": 6},
        {"vaccine": "JEC", "horizon": 181},
    ],
)
def test_inventory_rejects_invalid_payloads(payload):
    with pytest.raises(ValidationError):
        InventoryRequest.from_payload(payload)


def test_compare_defaults_to_lightgbm():
    request = CompareRequest.from_payload({})
    assert request.model == "lightgbm"
    assert request.percentile == 95
    assert request.trials == 2


def test_compare_rejects_unknown_model():
    with pytest.raises(ValidationError):
        CompareRequest.from_payload({"model": "autogluon"})


def test_replay_defaults_and_bounds():
    request = ReplayRequest.from_payload({"vaccine": "VER"})
    assert request.percentile == 95
    assert request.horizon == 180
    with pytest.raises(ValidationError):
        ReplayRequest.from_payload({"vaccine": "VER", "horizon": 59})
    with pytest.raises(ValidationError):
        ReplayRequest.from_payload({"vaccine": "VER", "horizon": 366})
