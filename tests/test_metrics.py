"""Unit tests for the pure forecasting metrics (paper Eq. 4-5)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.services.metrics_service import (
    describe,
    histogram,
    mae,
    mape,
    mcape,
    rmse,
    vaR,
)
from app.utils.errors import DomainError


def test_mae_and_rmse_known_values():
    truth = [1.0, 2.0, 3.0]
    pred = [1.0, 1.0, 1.0]
    assert mae(truth, pred) == pytest.approx(1.0)
    assert rmse(truth, pred) == pytest.approx(math.sqrt(5.0 / 3.0))


def test_mae_empty_is_zero():
    assert mae([], []) == 0.0
    assert rmse([], []) == 0.0


def test_error_metrics_require_aligned_inputs():
    with pytest.raises(DomainError):
        mae([1, 2, 3], [1, 2])
    with pytest.raises(DomainError):
        rmse([1, 2, 3], [1, 2])
    with pytest.raises(DomainError):
        mcape([1, 2, 3], [1, 2], window=2)


def test_mape_skips_zero_demand():
    assert mape([0.0, 10.0], [5.0, 12.0]) == pytest.approx(20.0)
    assert mape([0.0, 0.0], [1.0, 2.0]) is None


def test_mcape_sliding_windows_skip_zero_windows():
    # Window sums: truth [0, 10, 20], pred [0, 12, 22].
    # Errors: 20% and 10% -> mean 15%, one zero window skipped.
    result = mcape([0, 0, 10, 10], [0, 0, 12, 10], window=2)
    assert result["mean"] == pytest.approx(15.0)
    assert result["windows"] == 2
    assert result["skipped"] == 1
    assert result["window"] == 2
    assert len(result["values"]) == 2


def test_mcape_all_zero_windows_returns_none():
    result = mcape([0, 0, 0, 0], [1, 1, 1, 1], window=2)
    assert result["mean"] is None
    assert result["sd"] is None
    assert result["windows"] == 0
    assert result["skipped"] == 3


def test_mcape_shorter_than_window():
    result = mcape([1, 2], [1, 2], window=5)
    assert result["mean"] is None
    assert result["windows"] == 0


def test_mcape_rejects_invalid_window():
    with pytest.raises(DomainError):
        mcape([1, 2, 3], [1, 2, 3], window=0)


def test_histogram_is_consistent():
    values = np.linspace(-3, 3, 200)
    payload = histogram(values, bins=12)
    assert len(payload["counts"]) == 12
    assert len(payload["bin_edges"]) == 13
    assert len(payload["centers"]) == 12
    assert sum(payload["counts"]) == 200
    assert payload["bin_edges"][0] <= values.min()
    assert payload["bin_edges"][-1] >= values.max()


def test_histogram_empty_and_constant():
    empty = histogram([])
    assert empty == {"bin_edges": [], "counts": [], "centers": []}
    constant = histogram([5, 5, 5], bins=4)
    assert sum(constant["counts"]) == 3
    assert constant["bin_edges"][0] < 5 < constant["bin_edges"][-1]


def test_describe_reports_ordered_quantiles():
    payload = describe(np.arange(1, 101))
    assert payload["min"] == 1
    assert payload["max"] == 100
    assert payload["p5"] <= payload["p50"] <= payload["p95"]
    assert payload["mean"] == pytest.approx(50.5)


def test_var_ordering_and_empty_input():
    payload = vaR(np.linspace(1, 10, 100), lower=5, upper=95)
    assert payload["var_low"] <= payload["mean"] <= payload["var_high"]
    empty = vaR([])
    assert empty == {"var_low": 0.0, "mean": 0.0, "var_high": 0.0}
