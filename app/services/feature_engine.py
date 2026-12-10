"""Causal feature engineering for vaccine demand (paper Section IV-A).

Key guarantees:

* All lag and rolling features are causal (no future demand leaks backwards).
* Lag orders are selected from a PACF computed on the training window only.
* Outlier winsorisation uses a trailing median/MAD band, never a centred filter.
* The exact same feature order is used in fit and recursive forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from app.utils.errors import DomainError

DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (7, 14, 90, 365)
_ROLLING_MIN_PERIODS = {7: 3, 14: 5, 90: 21, 365: 120}


@dataclass(frozen=True)
class FeatureSet:
    """Container for a leakage-free design matrix."""

    X: pd.DataFrame
    y: pd.Series
    dates: pd.Series
    lag_orders: tuple[int, ...]
    feature_names: tuple[str, ...]
    rolling_windows: tuple[int, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


class FeatureEngine:
    """Build lag, rolling and calendar features for daily demand."""

    def __init__(
        self,
        rolling_windows: Iterable[int] = DEFAULT_ROLLING_WINDOWS,
        max_lag: int = 28,
        min_training_rows: int = 45,
    ) -> None:
        self.rolling_windows = tuple(int(window) for window in rolling_windows)
        self.max_lag = int(max_lag)
        self.min_training_rows = int(min_training_rows)

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _causal_winsorize(demand: np.ndarray) -> np.ndarray:
        """Clip spikes using a trailing median + 5 x MAD band.

        At row ``t`` the band is estimated only from rows ``< t``.  This is the
        "outlier smoothing" step of Section IV-A and is safe for time-ordered
        validation.
        """
        series = pd.Series(np.asarray(demand, dtype=float))
        median = series.rolling(28, min_periods=7).median().shift(1)
        deviation = (series - median).abs().rolling(28, min_periods=7).median().shift(1)
        upper = median + 5.0 * 1.4826 * deviation
        clipped = np.minimum(series.to_numpy(), upper.fillna(np.inf).to_numpy())
        return np.asarray(clipped, dtype=float)

    def select_lags(self, demand: Sequence[float]) -> tuple[tuple[int, ...], dict[str, Any]]:
        """Select significant PACF lags, always retaining lags 1 and 7."""
        values = np.asarray(demand, dtype=float)
        values = values[np.isfinite(values)]
        selected: set[int] = {1, 7}
        method = "fallback"
        threshold = 1.96 / np.sqrt(max(len(values), 1))
        pacf_values: list[float] = []
        if len(values) > self.max_lag * 4:
            try:
                from statsmodels.tsa.stattools import pacf

                result = pacf(values, nlags=self.max_lag, method="ywm")
                pacf_values = [float(item) for item in result]
                threshold = 1.96 / np.sqrt(len(values))
                for lag in range(1, self.max_lag + 1):
                    if abs(float(result[lag])) > threshold:
                        selected.add(lag)
                method = "statsmodels_pacf"
            except Exception:  # pragma: no cover - optional dependency guard
                selected.update({14})
        else:
            selected.update({14})
        lags = tuple(sorted(selected)[:10])
        return lags, {
            "method": method,
            "max_lag": self.max_lag,
            "threshold": round(float(threshold), 5),
            "selected": list(lags),
            "pacf": [round(value, 5) for value in pacf_values],
        }

    # --------------------------------------------------------------- build
    def build(
        self,
        frame: pd.DataFrame,
        lag_orders: Sequence[int] | None = None,
    ) -> FeatureSet:
        """Create a leakage-free feature matrix from a canonical daily frame.

        Args:
            frame: DataFrame with ``date``, ``demand`` and optional
                ``advance_bookings`` columns.
            lag_orders: Optional fixed lag set (used by tests and by recursive
                forecasting to keep columns stable).

        Returns:
            A :class:`FeatureSet` containing finite features only.
        """
        data = frame.copy()
        data.columns = [str(column).lower() for column in data.columns]
        if not {"date", "demand"}.issubset(data.columns):
            raise DomainError("Feature engineering requires 'date' and 'demand'.")
        if "advance_bookings" not in data.columns:
            data["advance_bookings"] = 0.0
        data = data.dropna(subset=["date", "demand"]).sort_values("date").reset_index(drop=True)
        data["demand"] = pd.to_numeric(data["demand"], errors="coerce").fillna(0.0)
        data["advance_bookings"] = (
            pd.to_numeric(data["advance_bookings"], errors="coerce").fillna(0.0)
        )
        if len(data) < 120:
            raise DomainError("At least 120 daily observations are required.")

        demand = data["demand"].to_numpy(dtype=float)
        smoothed = self._causal_winsorize(demand)
        if lag_orders is None:
            lag_orders, lag_meta = self.select_lags(demand)
        else:
            lag_meta = {"method": "fixed", "selected": list(lag_orders)}

        dates = pd.to_datetime(data["date"])
        features = pd.DataFrame(index=data.index)
        for lag in lag_orders:
            features[f"lag_{lag}"] = pd.Series(smoothed, index=data.index).shift(lag)

        shifted = pd.Series(smoothed, index=data.index).shift(1)
        for window in self.rolling_windows:
            minimum = _ROLLING_MIN_PERIODS.get(window, max(2, window // 7))
            features[f"rolling_mean_{window}"] = shifted.rolling(
                window, min_periods=minimum
            ).mean()

        features["day_of_week"] = dates.dt.dayofweek.astype(float)
        features["month"] = dates.dt.month.astype(float)
        features["is_weekend"] = (dates.dt.dayofweek >= 5).astype(float)
        features["sin_doy"] = np.sin(2.0 * np.pi * dates.dt.dayofyear / 365.25)
        features["cos_doy"] = np.cos(2.0 * np.pi * dates.dt.dayofyear / 365.25)
        features["advance_bookings"] = data["advance_bookings"].to_numpy(dtype=float)

        features = features.replace([np.inf, -np.inf], np.nan)
        target = data["demand"].astype(float)
        valid = features.notna().all(axis=1) & target.notna()
        X = features.loc[valid].astype(float).reset_index(drop=True)
        y = target.loc[valid].reset_index(drop=True)
        valid_dates = dates.loc[valid].reset_index(drop=True)

        if len(X) < self.min_training_rows:
            raise DomainError(
                "Not enough complete feature rows after warm-up; supply at least "
                f"{self.min_training_rows + 120} daily observations."
            )
        if not np.isfinite(X.to_numpy()).all():
            raise DomainError("Feature matrix contains non-finite values.")

        metadata = {
            "rows": int(len(X)),
            "dropped_warmup_rows": int(len(features) - len(X)),
            "rolling_windows": list(self.rolling_windows),
            "lags": lag_meta,
        }
        return FeatureSet(
            X=X,
            y=y,
            dates=valid_dates,
            lag_orders=tuple(int(lag) for lag in lag_orders),
            feature_names=tuple(X.columns),
            rolling_windows=self.rolling_windows,
            metadata=metadata,
        )

    def build_row(
        self,
        history: Sequence[float],
        date: pd.Timestamp | str,
        advance_bookings: float,
        lag_orders: Sequence[int],
        feature_names: Sequence[str],
    ) -> dict[str, float]:
        """Build one feature row for recursive multi-step forecasting.

        ``history`` ends at the most recent observed/predicted day.  The next
        day's features are computed with the same shifts and windows as
        :meth:`build` (paper Eq. 1-2).
        """
        values = np.asarray(history, dtype=float)
        if values.size < 30:
            raise DomainError("Recursive forecasting needs at least 30 history points.")
        smoothed = self._causal_winsorize(values)
        timestamp = pd.Timestamp(date)
        row: dict[str, float] = {}

        for lag in lag_orders:
            row[f"lag_{lag}"] = float(smoothed[-lag]) if values.size >= lag else 0.0

        for window in self.rolling_windows:
            minimum = _ROLLING_MIN_PERIODS.get(window, max(2, window // 7))
            tail = smoothed[-window:]
            value = float(np.mean(tail)) if tail.size >= minimum else float(np.mean(tail)) if tail.size else 0.0
            row[f"rolling_mean_{window}"] = value

        row["day_of_week"] = float(timestamp.dayofweek)
        row["month"] = float(timestamp.month)
        row["is_weekend"] = float(timestamp.dayofweek >= 5)
        day_of_year = float(timestamp.dayofyear)
        row["sin_doy"] = float(np.sin(2.0 * np.pi * day_of_year / 365.25))
        row["cos_doy"] = float(np.cos(2.0 * np.pi * day_of_year / 365.25))
        row["advance_bookings"] = float(advance_bookings)

        # Guarantee an identical column order and no missing values.
        return {name: float(row.get(name, 0.0)) for name in feature_names}
