"""Forecast accuracy and distribution metrics (paper Section IV-A, Eq. 4-5).

All functions are pure NumPy and can be tested without Flask, a database or the
synthetic data generator.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from app.utils.errors import DomainError


def _as_array(values: Iterable[float] | Sequence[float]) -> np.ndarray:
    array = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float)
    return array[np.isfinite(array)]


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean absolute error (paper Eq. 4).

    Args:
        y_true: Observed demand values.
        y_pred: One-step or multi-step forecasts aligned with ``y_true``.

    Returns:
        Mean absolute error in doses, or ``0.0`` for an empty input.
    """
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if truth.size == 0 or pred.size == 0:
        return 0.0
    if truth.shape != pred.shape:
        raise DomainError("y_true and y_pred must have the same length.")
    return float(np.mean(np.abs(truth - pred)))


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Root mean squared error in doses."""
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if truth.size == 0:
        return 0.0
    if truth.shape != pred.shape:
        raise DomainError("y_true and y_pred must have the same length.")
    return float(np.sqrt(np.mean((truth - pred) ** 2)))


def mape(y_true: Sequence[float], y_pred: Sequence[float]) -> float | None:
    """Mean absolute percentage error, skipping zero-demand observations."""
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    mask = truth > 0
    if not np.any(mask):
        return None
    return float(np.mean(np.abs(truth[mask] - pred[mask]) / truth[mask]) * 100.0)


def mcape(
    y_true: Sequence[float], y_pred: Sequence[float], window: int
) -> dict[str, Any]:
    """Mean cumulative absolute percentage error over sliding windows.

    Implements paper Eq. (5):

    ``MCAPE = (1/K) * sum_k |sum(y) - sum(y_hat)| / sum(y) * 100``

    Windows whose observed total is zero are skipped, as required by the paper.
    The standard deviation across evaluated windows is reported alongside the
    mean so the UI can display ``mean ± SD``.

    Args:
        y_true: Observed demand over the evaluation span.
        y_pred: Forecast demand over the same span.
        window: Sliding window length (defaults to the procurement lead time).

    Returns:
        Dictionary with ``mean``, ``sd``, ``windows``, ``skipped`` and the
        individual percentage errors.  ``mean``/``sd`` are ``None`` when every
        window sums to zero.
    """
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if truth.shape != pred.shape:
        raise DomainError("y_true and y_pred must have the same length.")
    if window < 1:
        raise DomainError("window must be at least 1 day.")
    if truth.size < window:
        return {
            "mean": None,
            "sd": None,
            "windows": 0,
            "skipped": 0,
            "values": [],
            "window": window,
        }

    windows_true = np.lib.stride_tricks.sliding_window_view(truth, window).sum(axis=1)
    windows_pred = np.lib.stride_tricks.sliding_window_view(pred, window).sum(axis=1)
    mask = windows_true > 0
    skipped = int((~mask).sum())
    if not np.any(mask):
        return {
            "mean": None,
            "sd": None,
            "windows": 0,
            "skipped": skipped,
            "values": [],
            "window": window,
        }

    errors = (
        np.abs(windows_true[mask] - windows_pred[mask]) / windows_true[mask] * 100.0
    )
    sd = float(np.std(errors, ddof=1)) if errors.size > 1 else 0.0
    return {
        "mean": float(np.mean(errors)),
        "sd": sd,
        "windows": int(errors.size),
        "skipped": skipped,
        "values": [float(value) for value in errors],
        "window": int(window),
    }


def histogram(values: Sequence[float], bins: int = 24) -> dict[str, Any]:
    """Build a JSON-friendly histogram for residual/DoS visualisations."""
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"bin_edges": [], "counts": [], "centers": []}
    low, high = float(array.min()), float(array.max())
    if np.isclose(low, high):
        low -= 0.5
        high += 0.5
    counts, edges = np.histogram(array, bins=bins, range=(low, high))
    centers = (edges[:-1] + edges[1:]) / 2.0
    return {
        "bin_edges": [float(edge) for edge in edges],
        "counts": [int(count) for count in counts],
        "centers": [float(center) for center in centers],
    }


def describe(values: Sequence[float]) -> dict[str, float | None]:
    """Return a compact five-number + moments summary."""
    array = _as_array(values)
    if array.size == 0:
        return {
            "min": None,
            "p5": None,
            "p50": None,
            "mean": None,
            "p95": None,
            "max": None,
            "sd": None,
        }
    return {
        "min": float(np.min(array)),
        "p5": float(np.percentile(array, 5)),
        "p50": float(np.percentile(array, 50)),
        "mean": float(np.mean(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
        "sd": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
    }


def vaR(values: Sequence[float], lower: float = 5.0, upper: float = 95.0) -> dict[str, float]:
    """Return value-at-risk quantiles and the mean of a distribution.

    The lower percentile is the operational VaR (short duration / stock-out
    risk); the upper percentile is the surplus / wastage tail.  Ordering is
    guaranteed by construction: ``var_low <= mean <= var_high`` only when the
    distribution is not heavily skewed, therefore callers should still display
    the raw quantiles.
    """
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {"var_low": 0.0, "mean": 0.0, "var_high": 0.0}
    return {
        "var_low": float(np.percentile(array, lower)),
        "mean": float(np.mean(array)),
        "var_high": float(np.percentile(array, upper)),
    }
