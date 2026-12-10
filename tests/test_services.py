"""Service-level tests: synthetic data, causality, forecasting, inventory, replay."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.models.vaccine import get_vaccine
from app.services.data_service import generate_synthetic_series, stable_seed
from app.services.feature_engine import FeatureEngine
from app.services.metrics_service import histogram
from app.services.residual_service import ResidualService
from app.utils.errors import DomainError


# ------------------------------------------------------------------- data


def test_stable_seed_is_deterministic_and_bounded():
    assert stable_seed("DPT", 2022) == stable_seed("DPT", 2022)
    assert stable_seed("DPT") != stable_seed("FLU")
    for value in (stable_seed("DPT"), stable_seed(1, 2, 3), stable_seed()):
        assert 0 <= value < 2**32


def test_synthetic_series_is_reproducible():
    first = generate_synthetic_series(get_vaccine("DPT"), days=400, start="2022-01-01")
    second = generate_synthetic_series(get_vaccine("DPT"), days=400, start="2022-01-01")
    pd.testing.assert_frame_equal(first, second)
    assert list(first.columns) == ["date", "demand", "advance_bookings"]
    assert len(first) == 400
    assert first["date"].is_monotonic_increasing
    assert first["demand"].notna().all()
    assert (first["demand"] >= 0).all()
    assert (first["advance_bookings"] >= 0).all()
    assert first["advance_bookings"].sum() > 0
    assert first["demand"].mean() == pytest.approx(42.0, rel=0.35)


def test_data_service_metadata(services):
    frame = services.data.series("DPT")
    assert len(frame) == 900
    meta = services.data.metadata("DPT")
    assert meta["rows"] == 900
    assert meta["source"] == "Synthetic generator"
    assert meta["start_date"] == "2022-01-01"
    assert meta["mean_demand"] > 0
    assert 0 <= meta["zero_rate"] < 0.5
    assert len(services.data.all_metadata()) == 4


def test_data_service_rejects_unknown_vaccine(services):
    with pytest.raises(KeyError):
        services.data.series("MMR")


# --------------------------------------------------------------- features


def test_feature_build_is_finite_and_aligned(services):
    frame = services.data.series("FLU").head(500)
    feature_set = services.features.build(frame)
    assert len(feature_set.X) == len(feature_set.y) == len(feature_set.dates)
    assert len(feature_set.X) > 100
    assert np.isfinite(feature_set.X.to_numpy()).all()
    assert "advance_bookings" in feature_set.feature_names
    assert "day_of_week" in feature_set.feature_names
    assert "month" in feature_set.feature_names
    assert all(f"lag_{lag}" in feature_set.feature_names for lag in feature_set.lag_orders)
    assert feature_set.metadata["dropped_warmup_rows"] > 0


def test_features_are_causal_under_future_edits():
    """Changing future demand must not alter past feature rows."""
    engine = FeatureEngine()
    rng = np.random.default_rng(7)
    demand = np.abs(rng.normal(40, 8, size=420))
    dates = pd.date_range("2022-01-01", periods=420, freq="D")
    bookings = demand * 0.2
    original = pd.DataFrame({"date": dates, "demand": demand, "advance_bookings": bookings})

    edited = original.copy()
    edited.loc[350:, "demand"] = edited.loc[350:, "demand"] + 500.0

    first = engine.build(original, lag_orders=(1, 7, 14))
    second = engine.build(edited, lag_orders=(1, 7, 14))

    cutoff = dates[348]
    mask_first = first.dates <= cutoff
    mask_second = second.dates <= cutoff
    assert mask_first.sum() > 100
    assert mask_first.tolist() == mask_second.tolist()
    np.testing.assert_allclose(
        first.X.loc[mask_first].to_numpy(),
        second.X.loc[mask_second].to_numpy(),
        rtol=0,
        atol=0,
    )


def test_feature_engine_rejects_short_series():
    engine = FeatureEngine()
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=60, freq="D"),
            "demand": np.ones(60),
            "advance_bookings": np.zeros(60),
        }
    )
    with pytest.raises(DomainError):
        engine.build(frame)


# -------------------------------------------------------------- residuals


def test_rolling_residuals_shape_and_reproducibility(services):
    frame = services.data.series("DPT").head(600)
    feature_set = services.features.build(frame)

    class MeanModel:
        def fit(self, X, y):  # noqa: N803 - sklearn signature
            self.value = float(np.mean(y))

        def predict(self, X):  # noqa: N803
            return np.full(len(X), self.value)

    first = services.residuals.rolling_residuals(
        feature_set.X, feature_set.y, MeanModel, n_splits=3, test_size=60
    )
    second = services.residuals.rolling_residuals(
        feature_set.X, feature_set.y, MeanModel, n_splits=3, test_size=60
    )
    assert first.size >= 30
    assert np.isfinite(first).all()
    np.testing.assert_allclose(first, second)


def test_bootstrap_scenarios_are_non_negative_and_seeded():
    forecast = np.full(20, 30.0)
    residuals = np.array([-5.0, 0.0, 3.0, 8.0])
    first = ResidualService.bootstrap_scenarios(forecast, residuals, 50, 20, seed=11)
    second = ResidualService.bootstrap_scenarios(forecast, residuals, 50, 20, seed=11)
    other = ResidualService.bootstrap_scenarios(forecast, residuals, 50, 20, seed=12)
    assert first.shape == (50, 20)
    assert (first >= 0).all()
    np.testing.assert_allclose(first, second)
    assert not np.allclose(first, other)


def test_shortfall_percentile_is_positive():
    residuals = np.linspace(-20, 20, 401)
    assert ResidualService.shortfall_percentile(residuals, 95) == pytest.approx(
        np.percentile(residuals, 95)
    )
    assert ResidualService.shortfall_percentile(np.full(10, -3.0), 95) == 0.0
    assert ResidualService.shortfall_percentile([], 95) == 0.0


# --------------------------------------------------------------- forecast


def test_forecast_payload_shape(forecast_payload, forecast_params):
    payload = forecast_payload
    horizon = forecast_params["horizon"]
    chart = payload["chart"]
    metrics = payload["metrics"]

    assert payload["vaccine"]["code"] == "DPT"
    assert payload["request"]["horizon"] == horizon
    assert payload["model"]["key"] in {"xgboost", "lightgbm"}
    assert payload["best_model"] in {"xgboost", "lightgbm"}
    assert payload["best_model_label"] in {"XGBoost", "LightGBM"}
    assert len(chart["labels"]) == len(chart["actual"]) == len(chart["predicted"])
    assert len(chart["predicted"]) == len(chart["lower"]) == len(chart["upper"])
    assert 0 < chart["split_index"] < len(chart["labels"])
    assert sum(value is not None for value in chart["actual"]) >= horizon

    predicted = np.asarray(chart["predicted"], dtype=float)
    lower = np.asarray(chart["lower"], dtype=float)
    upper = np.asarray(chart["upper"], dtype=float)
    valid = np.isfinite(predicted)
    assert valid.sum() == horizon
    assert np.isfinite(lower[valid]).all()
    assert np.isfinite(upper[valid]).all()
    assert (predicted[valid] >= 0).all()
    assert (lower[valid] <= predicted[valid] + 1e-6).all()
    assert (predicted[valid] <= upper[valid] + 1e-6).all()

    for key in ("mae", "rmse", "mcape", "mape", "evaluation_window"):
        assert key in metrics
    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= metrics["mae"]
    assert metrics["evaluation_window"] == 5
    assert metrics["mcape"] is None or metrics["mcape"] >= 0

    assert len(payload["residuals"]["values"]) >= 30
    residual_hist = payload["residuals"]["histogram"]
    assert len(residual_hist["counts"]) == len(residual_hist["bin_edges"]) - 1
    assert sum(residual_hist["counts"]) == len(payload["residuals"]["values"])

    models = {row["model"] for row in payload["benchmark"]}
    assert {"XGBoost", "LightGBM"} <= models
    assert sum(bool(row["selected"]) for row in payload["benchmark"]) == 1

    assert payload["features"]["rows"] > 100
    assert payload["features"]["rolling_windows"] == [7, 14, 90, 365]
    assert payload["tuning"]["trials"] == 1
    assert payload["notes"]


def test_forecast_is_reproducible(services, forecast_params, forecast_payload):
    # The service caches artefacts; clear the cache and verify determinism.
    services.forecast.clear_cache()
    again = services.forecast.forecast(
        forecast_params["vaccine"],
        horizon=forecast_params["horizon"],
        model=forecast_params["model"],
        trials=forecast_params["trials"],
    )
    first_predicted = [
        value for value in forecast_payload["chart"]["predicted"] if value is not None
    ]
    second_predicted = [
        value for value in again["chart"]["predicted"] if value is not None
    ]
    np.testing.assert_allclose(first_predicted, second_predicted)
    assert forecast_payload["metrics"]["mae"] == pytest.approx(again["metrics"]["mae"])


def test_forecast_rejects_bad_domain_input(services):
    with pytest.raises(DomainError):
        services.forecast.forecast("DPT", horizon=3, model="auto", trials=1)


# -------------------------------------------------------------- inventory


def test_inventory_payload_invariants(inventory_payload, inventory_params):
    payload = inventory_payload
    request = payload["request"]
    assert request["lead_time"] == inventory_params["lead_time"]
    assert request["percentile"] == inventory_params["percentile"]
    assert payload["iterations"] == 200
    assert 0 <= payload["stockout_prob"] <= 1
    assert payload["q_star"] >= 1
    assert payload["dlt"] > 0
    assert payload["rop"] == pytest.approx(
        payload["dlt"] + payload["ss"], abs=0.01
    )
    assert payload["ss"] == pytest.approx(
        payload["e_p"] * request["lead_time"], abs=0.01
    )
    assert payload["e_p"] >= 0
    assert len(payload["rop_curve"]) == request["horizon"]
    assert len(payload["forecast_curve"]) == request["horizon"]
    assert all(row["rop"] == pytest.approx(row["dlt"] + row["ss"], abs=0.01) for row in payload["rop_curve"])
    assert payload["phase1_trace"], "phase-1 expansion trace must not be empty"

    distribution = payload["dos_distribution"]
    histogram_payload = distribution["histogram"]
    assert sum(histogram_payload["counts"]) == payload["iterations"]
    assert distribution["var_5"] <= distribution["mean"] <= distribution["var_95"]
    assert distribution["min"] <= distribution["var_5"]
    assert distribution["max"] >= distribution["var_95"]

    constraints = payload["constraints"]
    assert payload["feasible"] == (
        constraints["stockout_ok"] and constraints["duration_ok"]
    )
    if constraints["stockout_ok"]:
        assert payload["stockout_prob"] <= constraints["theta"] + 1e-6
    if constraints["duration_ok"]:
        assert (
            constraints["target_days"]
            <= payload["mean_days_of_supply"]
            <= constraints["dmax"]
        )


def test_inventory_percentiles_raise_reorder_points(services):
    low = services.inventory.analyze(
        "JEC", percentile=50, horizon=30, lead_time=5, model="lightgbm", trials=1
    )
    high = services.inventory.analyze(
        "JEC", percentile=99, horizon=30, lead_time=5, model="lightgbm", trials=1
    )
    assert high["ss"] >= low["ss"]
    assert high["rop"] >= low["rop"]
    assert low["q_star"] >= 1 and high["q_star"] >= 1
    assert high["e_p"] >= low["e_p"]


def test_inventory_rejects_impossible_band(services):
    with pytest.raises(DomainError):
        services.inventory.analyze(
            "DPT", percentile=95, horizon=30, lead_time=5,
            target_days=60, dmax=60, model="lightgbm", trials=1,
        )


# ----------------------------------------------------------------- replay


def test_replay_payload_shape(replay_payload):
    payload = replay_payload
    horizon = payload["horizon"]
    assert horizon == 60
    assert len(payload["labels"]) == horizon
    assert [item["percentile"] for item in payload["series"]] == [50, 95, 99]
    assert [row["percentile"] for row in payload["summary"]] == [50, 95, 99]
    for item in payload["series"]:
        assert len(item["on_hand"]) == horizon
        assert len(item["rop"]) == horizon
        assert all(0 <= index < horizon for index in item["stockout_indices"])
        assert item["q_star"] >= 1

    summaries = {row["percentile"]: row for row in payload["summary"]}
    assert summaries[50]["q_star"] <= summaries[95]["q_star"] <= summaries[99]["q_star"]
    for row in payload["summary"]:
        assert 0 <= row["stockout_days"] <= horizon
        assert row["orders_placed"] >= 0

    selected = payload["selected"]
    assert selected["percentile"] == 95
    assert selected["stockout_days"] == summaries[95]["stockout_days"]
    assert len(selected["stockouts"]) == selected["stockout_days"]
    assert all(
        batch["days_to_deplete"] == batch["depleted_day"] - batch["arrival_day"] + 1
        for batch in selected["batch_table"]
    )


def test_replay_rejects_short_horizon(services):
    with pytest.raises(DomainError):
        services.simulation.replay("DPT", percentile=95, horizon=30)


def test_residual_histogram_matches_shared_helper():
    residuals = np.linspace(-4, 4, 50)
    expected = histogram(residuals, bins=8)
    actual = ResidualService().histogram(residuals, bins=8)
    assert actual == expected
