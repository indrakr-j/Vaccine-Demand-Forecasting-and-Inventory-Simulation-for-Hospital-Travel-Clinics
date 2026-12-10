"""Residual bootstrapping for demand scenarios (paper Section IV-A, Eq. 3).

Out-of-fold residuals are collected with an expanding, rolling-origin
TimeSeriesSplit.  Each validation block is predicted one step ahead using only
information available before the block, so the empirical residual distribution
reflects genuine forecast error rather than in-sample fit.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from app.utils.errors import DomainError

ModelFactory = Callable[[], object]


class ResidualService:
    """Create out-of-fold residuals and non-parametric bootstrap scenarios."""

    def rolling_residuals(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_factory: ModelFactory,
        n_splits: int = 4,
        test_size: int = 60,
    ) -> np.ndarray:
        """Collect rolling-origin one-step-ahead residuals.

        Args:
            X: Training features (already causal).
            y: Aligned observed demand.
            model_factory: Callable returning a fresh, unfitted estimator.
            n_splits: Maximum number of expanding-window folds.
            test_size: Validation block length per fold.

        Returns:
            One-dimensional array of ``y - y_hat`` residuals.

        Raises:
            DomainError: If fewer than 30 residuals can be produced.
        """
        if len(X) != len(y):
            raise DomainError("Features and target must be aligned.")
        count = len(X)
        if count < 120:
            raise DomainError("At least 120 training rows are required for residuals.")
        splits = max(1, min(n_splits, max(1, (count - 80) // max(test_size, 20))))
        block = min(test_size, max(20, (count - 80) // max(splits, 1)))
        splitter = TimeSeriesSplit(n_splits=splits, test_size=block)

        residuals: list[float] = []
        for train_index, test_index in splitter.split(X):
            if len(train_index) < 60:
                continue
            model = model_factory()
            model.fit(X.iloc[train_index], y.iloc[train_index])  # type: ignore[attr-defined]
            prediction = np.asarray(
                model.predict(X.iloc[test_index]), dtype=float  # type: ignore[attr-defined]
            )
            prediction = np.maximum(0.0, prediction)
            residuals.extend((y.iloc[test_index].to_numpy() - prediction).tolist())

        if len(residuals) < 30:
            # Very short series: use a single chronological hold-out instead.
            cut = max(60, int(count * 0.8))
            model = model_factory()
            model.fit(X.iloc[:cut], y.iloc[:cut])  # type: ignore[attr-defined]
            prediction = np.maximum(
                0.0,
                np.asarray(model.predict(X.iloc[cut:]), dtype=float),  # type: ignore[attr-defined]
            )
            residuals = (y.iloc[cut:].to_numpy() - prediction).tolist()

        array = np.asarray(residuals, dtype=float)
        array = array[np.isfinite(array)]
        if array.size < 10:
            raise DomainError("Unable to produce a usable residual distribution.")
        return array

    @staticmethod
    def shortfall_percentile(
        residuals: Sequence[float], percentile: int | float
    ) -> float:
        """Return the positive p-th percentile of forecast errors.

        Paper Eq. (8) uses ``e_p x LT`` as safety stock.  Error percentiles can
        be negative for biased forecasts; safety stock is floored at zero so the
        reorder point never falls below expected lead-time demand.
        """
        values = np.asarray(residuals, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return 0.0
        return float(max(0.0, np.percentile(values, float(percentile))))

    @staticmethod
    def bootstrap_scenarios(
        forecast: Sequence[float],
        residuals: Sequence[float],
        iterations: int,
        horizon: int,
        seed: int,
    ) -> np.ndarray:
        """Build a vectorised demand-scenario matrix via residual resampling.

        Args:
            forecast: Point forecast for each day of the horizon.
            residuals: Empirical forecast errors.
            iterations: Monte Carlo replications.
            horizon: Evaluation horizon in days.
            seed: Stable seed for reproducibility.

        Returns:
            Array of shape ``(iterations, horizon)`` with non-negative demand.
        """
        point = np.asarray(forecast, dtype=float)[:horizon]
        errors = np.asarray(residuals, dtype=float)
        errors = errors[np.isfinite(errors)]
        if point.size < horizon:
            point = np.pad(point, (0, horizon - point.size), mode="edge")
        if errors.size == 0:
            raise DomainError("Residual distribution is empty.")
        rng = np.random.default_rng(seed)
        draws = rng.choice(errors, size=(int(iterations), int(horizon)), replace=True)
        scenarios = point[np.newaxis, :] + draws
        return np.maximum(0.0, scenarios)

    def histogram(self, residuals: Sequence[float], bins: int = 24) -> dict:
        """Build a residual histogram using the shared metrics helper."""
        from app.services.metrics_service import histogram

        return histogram(residuals, bins=bins)
