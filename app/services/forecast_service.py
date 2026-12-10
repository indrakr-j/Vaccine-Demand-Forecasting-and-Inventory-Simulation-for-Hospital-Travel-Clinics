"""Demand forecasting service (paper Section IV-A, Eq. 1-5).

The service is framework-free: blueprints construct it with configuration
values and receive plain dictionaries that are safe to cache and serialize.
"""

from __future__ import annotations

import importlib.util
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from app.models.vaccine import VaccineSpec, get_vaccine
from app.services.data_service import DataService, stable_seed
from app.services.feature_engine import FeatureEngine, FeatureSet
from app.services.metrics_service import histogram, mae, mape, mcape, rmse
from app.services.residual_service import ResidualService
from app.utils.errors import DomainError
from app.utils.logger import get_logger

logger = get_logger("forecast")

MODEL_LABELS = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}


def optional_dependency_status() -> dict[str, bool]:
    """Report availability of optional benchmark libraries without importing them."""
    return {
        name: importlib.util.find_spec(name) is not None
        for name in (
            "xgboost",
            "lightgbm",
            "optuna",
            "catboost",
            "prophet",
            "torch",
            "tensorflow",
        )
    }


@dataclass
class ForecastArtifact:
    """Internal, reusable result of one tuned forecasting experiment."""

    spec: VaccineSpec
    model_name: str
    horizon: int
    split_index: int
    train_frame: pd.DataFrame
    test_frame: pd.DataFrame
    feature_set: FeatureSet
    forecast: np.ndarray
    residuals: np.ndarray
    params: dict[str, Any]
    tuning: dict[str, Any]
    cv_scores: dict[str, float]
    metrics: dict[str, Any]
    benchmark: list[dict[str, Any]]
    lower: np.ndarray
    upper: np.ndarray
    notes: list[str] = field(default_factory=list)


class ForecastService:
    """Train, tune and recursively forecast vaccine demand."""

    def __init__(
        self,
        data_service: DataService,
        feature_engine: FeatureEngine,
        residual_service: ResidualService,
        *,
        default_trials: int = 6,
        max_trials: int = 20,
        default_horizon: int = 90,
        lead_time: int = 5,
        n_jobs: int = 2,
    ) -> None:
        self.data = data_service
        self.features = feature_engine
        self.residuals = residual_service
        self.default_trials = int(default_trials)
        self.max_trials = int(max_trials)
        self.default_horizon = int(default_horizon)
        self.lead_time = int(lead_time)
        self.n_jobs = int(n_jobs)
        self._cache: "OrderedDict[tuple[str, str, int, int, str], ForecastArtifact]" = OrderedDict()
        self._lock = Lock()

    # ------------------------------------------------------------- cache
    def clear_cache(self) -> None:
        """Drop cached model artefacts (used by the admin console)."""
        with self._lock:
            self._cache.clear()

    def _cache_key(self, code: str, model: str, trials: int, horizon: int) -> tuple[str, str, int, int, str]:
        return (code, model, trials, horizon, self.data.data_version())

    def get_artifact(
        self,
        code: str,
        horizon: int | None = None,
        model: str = "auto",
        trials: int | None = None,
    ) -> ForecastArtifact:
        """Return a cached artefact, training it on first use."""
        spec = get_vaccine(code)
        horizon = int(horizon or self.default_horizon)
        trials = int(trials or self.default_trials)
        if horizon < 7 or horizon > 180:
            raise DomainError("horizon must be between 7 and 180 days.")
        if trials < 1 or trials > self.max_trials:
            raise DomainError(f"trials must be between 1 and {self.max_trials}.")
        if model not in {"auto", "xgboost", "lightgbm"}:
            raise DomainError("Unsupported forecasting model.")

        key = self._cache_key(spec.code, model, trials, horizon)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached

        artifact = self._train(spec, horizon, model, trials)
        with self._lock:
            self._cache[key] = artifact
            while len(self._cache) > 24:
                self._cache.popitem(last=False)
        return artifact

    # ------------------------------------------------------------- models
    @staticmethod
    def _default_params(model_name: str) -> dict[str, Any]:
        if model_name == "xgboost":
            return {
                "n_estimators": 240,
                "max_depth": 5,
                "learning_rate": 0.06,
                "subsample": 0.9,
                "colsample_bytree": 0.8,
                "gamma": 0.0,
            }
        return {
            "n_estimators": 240,
            "num_leaves": 31,
            "learning_rate": 0.06,
            "subsample": 0.9,
            "colsample_bytree": 0.8,
            "min_child_samples": 15,
        }

    def _make_model(
        self, model_name: str, params: dict[str, Any], seed: int
    ) -> Any:
        """Instantiate a gradient-boosted estimator with shared parameters."""
        if model_name == "xgboost":
            try:
                from xgboost import XGBRegressor
            except Exception as exc:  # pragma: no cover - dependency guard
                raise DomainError(
                    "XGBoost is not available. Install the 'xgboost' package."
                ) from exc
            return XGBRegressor(
                **params,
                objective="reg:squarederror",
                tree_method="hist",
                max_bin=32,
                random_state=seed,
                n_jobs=self.n_jobs,
                verbosity=0,
            )
        if model_name == "lightgbm":
            try:
                from lightgbm import LGBMRegressor
            except Exception as exc:  # pragma: no cover - dependency guard
                raise DomainError(
                    "LightGBM is not available. Install the 'lightgbm' package."
                ) from exc
            return LGBMRegressor(
                **params,
                subsample_freq=1,
                random_state=seed,
                n_jobs=self.n_jobs,
                verbose=-1,
                deterministic=True,
                force_col_wise=True,
            )
        raise DomainError(f"Unsupported model '{model_name}'.")

    def _cv_score(
        self,
        model_name: str,
        params: dict[str, Any],
        X: pd.DataFrame,
        y: pd.Series,
        seed: int,
        *,
        collect_residuals: bool = False,
    ) -> tuple[float, list[float], np.ndarray]:
        """Three-fold time-series CV MAE plus optional OOF residuals.

        Folds are strictly chronological.  When ``collect_residuals`` is true the
        validation predictions double as the rolling-origin residual sample used
        by the inventory model, avoiding a second round of model fits.
        """
        test_size = min(50, max(15, len(X) // 8))
        splitter = TimeSeriesSplit(n_splits=3, test_size=test_size)
        scores: list[float] = []
        residuals: list[float] = []
        for train_index, valid_index in splitter.split(X):
            if len(train_index) < 30:
                continue
            model = self._make_model(model_name, params, seed)
            model.fit(X.iloc[train_index], y.iloc[train_index])
            prediction = np.maximum(0.0, np.asarray(model.predict(X.iloc[valid_index])))
            scores.append(mae(y.iloc[valid_index].to_numpy(), prediction))
            if collect_residuals:
                residuals.extend(
                    (y.iloc[valid_index].to_numpy() - prediction).tolist()
                )
        if not scores:
            raise DomainError("Not enough rows for time-series cross-validation.")
        return (
            float(np.mean(scores)),
            [float(score) for score in scores],
            np.asarray(residuals, dtype=float),
        )

    def _sample_params(self, trial: Any, model_name: str) -> dict[str, Any]:
        """Optuna search space: five shared parameters + one model-specific."""
        params: dict[str, Any] = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 280, step=20),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.02, 0.18, log=True
            ),
            "subsample": trial.suggest_float("subsample", 0.70, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.60, 1.0
            ),
        }
        if model_name == "xgboost":
            params["max_depth"] = trial.suggest_int("max_depth", 3, 6)
            params["gamma"] = trial.suggest_float("gamma", 0.0, 0.5)
        else:
            params["num_leaves"] = trial.suggest_int("num_leaves", 15, 55)
            params["min_child_samples"] = trial.suggest_int(
                "min_child_samples", 5, 30
            )
        return params

    def _tune(
        self,
        model_name: str,
        X: pd.DataFrame,
        y: pd.Series,
        trials: int,
        seed: int,
    ) -> dict[str, Any]:
        """Tune hyperparameters with Optuna (TPE), or a seeded random search.

        Returns:
            Dictionary with ``params``, ``cv_mae``, ``fold_scores``, ``engine``
            and the trial count.
        """
        trials = max(1, min(int(trials), self.max_trials))
        try:
            import optuna

            optuna.logging.set_verbosity(optuna.logging.WARNING)

            def objective(trial: Any) -> float:
                params = self._sample_params(trial, model_name)
                score, _, _ = self._cv_score(model_name, params, X, y, seed)
                return score

            study = optuna.create_study(
                direction="minimize",
                sampler=optuna.samplers.TPESampler(seed=seed),
            )
            study.optimize(objective, n_trials=trials, show_progress_bar=False)
            best_score, folds, residuals = self._cv_score(
                model_name, study.best_params, X, y, seed, collect_residuals=True
            )
            return {
                "params": study.best_params,
                "cv_mae": float(best_score),
                "fold_scores": folds,
                "engine": "optuna-tpe",
                "trials": trials,
                "best_trial": int(study.best_trial.number),
                "residuals": residuals,
            }
        except Exception as exc:  # pragma: no cover - optional dependency guard
            logger.warning(
                "Optuna unavailable, using seeded random search",
                extra={"event": "tuning_fallback", "error": str(exc)},
            )
            rng = np.random.default_rng(seed)
            best_params = self._default_params(model_name)
            best_score, best_folds, _ = self._cv_score(
                model_name, best_params, X, y, seed
            )
            for _ in range(max(1, trials - 1)):
                params: dict[str, Any] = {
                    "n_estimators": int(rng.integers(120, 301, endpoint=True) // 20 * 20),
                    "learning_rate": float(rng.uniform(0.02, 0.18)),
                    "subsample": float(rng.uniform(0.70, 1.0)),
                    "colsample_bytree": float(rng.uniform(0.60, 1.0)),
                }
                if model_name == "xgboost":
                    params["max_depth"] = int(rng.integers(3, 8))
                    params["gamma"] = float(rng.uniform(0.0, 0.5))
                else:
                    params["num_leaves"] = int(rng.integers(15, 56))
                    params["min_child_samples"] = int(rng.integers(5, 31))
                score, folds, _ = self._cv_score(model_name, params, X, y, seed)
                if score < best_score:
                    best_params, best_score, best_folds = params, score, folds
            _, _, residuals = self._cv_score(
                model_name, best_params, X, y, seed, collect_residuals=True
            )
            return {
                "params": best_params,
                "cv_mae": float(best_score),
                "fold_scores": best_folds,
                "engine": "seeded-random-search",
                "trials": trials,
                "best_trial": 0,
                "residuals": residuals,
            }

    # ---------------------------------------------------------- forecasting
    def _recursive_forecast(
        self,
        model: Any,
        history: Sequence[float],
        future_dates: Sequence[pd.Timestamp],
        bookings: Sequence[float],
        feature_set: FeatureSet,
    ) -> np.ndarray:
        """Recursively predict H days, recomputing every lag/rolling feature.

        Paper Eq. (2): each one-step prediction is appended to history before the
        next feature row is constructed.
        """
        values = list(np.asarray(history, dtype=float))
        ceiling = max(10.0, float(np.max(values)) * 3.0 + 5.0)
        predictions: list[float] = []
        for date, booking in zip(future_dates, bookings):
            row = self.features.build_row(
                values,
                date,
                float(booking),
                feature_set.lag_orders,
                feature_set.feature_names,
            )
            features = pd.DataFrame([row], columns=list(feature_set.feature_names))
            raw = float(np.asarray(model.predict(features)).ravel()[0])
            prediction = float(np.clip(raw, 0.0, ceiling))
            predictions.append(prediction)
            values.append(prediction)
        return np.asarray(predictions, dtype=float)

    def _fit_model(
        self, model_name: str, params: dict[str, Any], X: pd.DataFrame, y: pd.Series, seed: int
    ) -> Any:
        model = self._make_model(model_name, params, seed)
        model.fit(X, y)
        return model

    # ------------------------------------------------------------- pipeline
    def _train(
        self,
        spec: VaccineSpec,
        horizon: int,
        requested_model: str,
        trials: int,
    ) -> ForecastArtifact:
        frame = self.data.series(spec.code)
        if len(frame) - horizon < 200:
            raise DomainError(
                "Not enough history for this horizon. Supply at least "
                f"{horizon + 200} daily observations."
            )
        split_index = len(frame) - horizon
        train = frame.iloc[:split_index].reset_index(drop=True)
        test = frame.iloc[split_index:].reset_index(drop=True)
        feature_set = self.features.build(train)
        X, y = feature_set.X, feature_set.y
        seed = int(stable_seed("forecast", spec.code, requested_model))

        tuning_results: dict[str, dict[str, Any]] = {}
        candidates: list[str] = []
        # Hyperparameter search uses the most recent 600 training observations.
        # This keeps the interactive default responsive while the final model is
        # still fitted on the complete training window.
        tune_slice = min(600, len(X))
        tune_X = X.tail(tune_slice).reset_index(drop=True)
        tune_y = y.tail(tune_slice).reset_index(drop=True)
        if requested_model == "auto":
            for name in ("xgboost", "lightgbm"):
                try:
                    tuning_results[name] = self._tune(
                        name, tune_X, tune_y, trials, seed
                    )
                    candidates.append(name)
                except Exception as exc:  # pragma: no cover - dependency guard
                    logger.warning(
                        "Model tuning failed",
                        extra={"event": "model_failed", "model": name, "error": str(exc)},
                    )
            if not candidates:
                raise DomainError("No gradient-boosting backend is available.")
            model_name = min(candidates, key=lambda item: tuning_results[item]["cv_mae"])
        else:
            tuning_results[requested_model] = self._tune(
                requested_model, tune_X, tune_y, trials, seed
            )
            candidates = [requested_model]
            model_name = requested_model

        params = tuning_results[model_name]["params"]
        model = self._fit_model(model_name, params, X, y, seed)
        forecast = self._recursive_forecast(
            model,
            train["demand"].to_numpy(dtype=float),
            test["date"].to_list(),
            test["advance_bookings"].to_numpy(dtype=float),
            feature_set,
        )
        actual = test["demand"].to_numpy(dtype=float)

        residuals = tuning_results[model_name].get("residuals")
        if residuals is None or len(residuals) < 20:
            residuals = self.residuals.rolling_residuals(
                X,
                y,
                lambda: self._make_model(model_name, params, seed),
                n_splits=3,
                test_size=45,
            )
        residuals = np.asarray(residuals, dtype=float)
        q_low, q_high = np.percentile(residuals, [5, 95])
        lower = np.maximum(0.0, forecast + q_low)
        upper = np.maximum(lower, forecast + q_high)

        window = max(1, min(self.lead_time, horizon))
        mcape_result = mcape(actual, forecast, window)
        metrics = {
            "mae": round(mae(actual, forecast), 4),
            "rmse": round(rmse(actual, forecast), 4),
            "mape": round(mape(actual, forecast), 4) if mape(actual, forecast) is not None else None,
            "mcape": round(mcape_result["mean"], 4) if mcape_result["mean"] is not None else None,
            "mcape_sd": round(mcape_result["sd"], 4) if mcape_result["sd"] is not None else None,
            "mcape_windows": mcape_result["windows"],
            "mcape_skipped": mcape_result["skipped"],
            "evaluation_window": window,
            "residual_mean": round(float(np.mean(residuals)), 4),
            "residual_sd": round(float(np.std(residuals, ddof=1)), 4),
        }

        benchmark = self._build_benchmark(
            spec,
            train,
            test,
            feature_set,
            model_name,
            tuning_results,
            horizon,
            seed,
            forecast,
        )
        cv_scores = {
            name: round(float(result["cv_mae"]), 4)
            for name, result in tuning_results.items()
        }
        tuning = {
            "engine": tuning_results[model_name]["engine"],
            "trials": tuning_results[model_name]["trials"],
            "best_cv_mae": round(float(tuning_results[model_name]["cv_mae"]), 4),
            "fold_scores": [
                round(float(value), 4)
                for value in tuning_results[model_name]["fold_scores"]
            ],
            "best_trial": tuning_results[model_name].get("best_trial", 0),
            "search_space": {
                "common": [
                    "n_estimators [120, 280]",
                    "learning_rate [0.02, 0.18] (log)",
                    "subsample [0.70, 1.00]",
                    "colsample_bytree [0.60, 1.00]",
                ],
                "xgboost": ["max_depth [3, 6]", "gamma [0.0, 0.5]"],
                "lightgbm": ["num_leaves [15, 55]", "min_child_samples [5, 30]"],
            },
            "cv": "TimeSeriesSplit(n_splits=3)",
            "objective": "MAE",
        }
        notes = [
            "The last horizon days are held out chronologically; no shuffling is used.",
            "Lags and rolling means are recomputed after every recursive prediction.",
            "Residuals are out-of-fold rolling-origin one-step errors.",
        ]
        return ForecastArtifact(
            spec=spec,
            model_name=model_name,
            horizon=horizon,
            split_index=split_index,
            train_frame=train,
            test_frame=test,
            feature_set=feature_set,
            forecast=forecast,
            residuals=residuals,
            params=params,
            tuning=tuning,
            cv_scores=cv_scores,
            metrics=metrics,
            benchmark=benchmark,
            lower=lower,
            upper=upper,
            notes=notes,
        )

    def _build_benchmark(
        self,
        spec: VaccineSpec,
        train: pd.DataFrame,
        test: pd.DataFrame,
        feature_set: FeatureSet,
        selected_model: str,
        tuning_results: dict[str, dict[str, Any]],
        horizon: int,
        seed: int,
        primary_forecast: np.ndarray,
    ) -> list[dict[str, Any]]:
        """Evaluate available model families on the same hold-out span."""
        rows: list[dict[str, Any]] = []
        window = max(1, min(self.lead_time, horizon))
        for name in ("xgboost", "lightgbm"):
            tuned = tuning_results.get(name)
            if tuned is None:
                params = self._default_params(name)
            else:
                params = tuned["params"]
            try:
                if name == selected_model:
                    prediction = primary_forecast
                else:
                    model = self._fit_model(
                        name, params, feature_set.X, feature_set.y, seed
                    )
                    prediction = self._recursive_forecast(
                        model,
                        train["demand"].to_numpy(dtype=float),
                        test["date"].to_list(),
                        test["advance_bookings"].to_numpy(dtype=float),
                        feature_set,
                    )
                score = mcape(test["demand"].to_numpy(), prediction, window)
                rows.append(
                    {
                        "key": name,
                        "model": MODEL_LABELS[name],
                        "mae": round(mae(test["demand"].to_numpy(), prediction), 4),
                        "mcape": round(score["mean"], 4) if score["mean"] is not None else None,
                        "status": "ok",
                        "tuned": tuned is not None,
                        "selected": name == selected_model,
                        "note": "Optuna-tuned" if tuned is not None else "Default parameters",
                    }
                )
            except Exception as exc:  # pragma: no cover - dependency guard
                rows.append(
                    {
                        "key": name,
                        "model": MODEL_LABELS[name],
                        "mae": None,
                        "mcape": None,
                        "status": "unavailable",
                        "tuned": False,
                        "selected": name == selected_model,
                        "note": str(exc),
                    }
                )

        # Seasonal-naive reference: the value observed seven days earlier.
        history = list(train["demand"].to_numpy(dtype=float))
        naive_pred: list[float] = []
        for date in test["date"]:
            naive_pred.append(history[-7] if len(history) >= 7 else floatsafe_mean(history))
            history.append(naive_pred[-1])
        score = mcape(test["demand"].to_numpy(), naive_pred, window)
        rows.append(
            {
                "key": "seasonal_naive",
                "model": "Seasonal naive (t-7)",
                "mae": round(mae(test["demand"].to_numpy(), naive_pred), 4),
                "mcape": round(score["mean"], 4) if score["mean"] is not None else None,
                "status": "ok",
                "tuned": False,
                "selected": False,
                "note": "Univariate weekly benchmark",
            }
        )

        deps = optional_dependency_status()
        if deps.get("catboost"):
            try:
                from catboost import CatBoostRegressor

                model = CatBoostRegressor(
                    iterations=320,
                    depth=5,
                    learning_rate=0.06,
                    verbose=False,
                    random_seed=seed,
                    thread_count=self.n_jobs,
                )
                model.fit(feature_set.X, feature_set.y)
                prediction = self._recursive_forecast(
                    model,
                    train["demand"].to_numpy(dtype=float),
                    test["date"].to_list(),
                    test["advance_bookings"].to_numpy(dtype=float),
                    feature_set,
                )
                rows.append(
                    {
                        "key": "catboost",
                        "model": "CatBoost",
                        "mae": round(mae(test["demand"].to_numpy(), prediction), 4),
                        "mcape": _round_mcape(
                            mcape(test["demand"].to_numpy(), prediction, window)["mean"]
                        ),
                        "status": "ok",
                        "tuned": False,
                        "selected": False,
                        "note": "Optional benchmark · default parameters",
                    }
                )
            except Exception:  # pragma: no cover - optional dependency guard
                rows.append(_unavailable_row("catboost", "CatBoost", "CatBoost runtime failed."))
        else:
            rows.append(
                _unavailable_row(
                    "catboost",
                    "CatBoost",
                    "Optional dependency not installed (pip install catboost).",
                )
            )

        if deps.get("prophet"):
            try:
                from prophet import Prophet

                prophet_train = pd.DataFrame(
                    {"ds": train["date"], "y": train["demand"]}
                )
                prophet = Prophet(
                    yearly_seasonality=True,
                    weekly_seasonality=True,
                    daily_seasonality=False,
                )
                prophet.fit(prophet_train)
                future = pd.DataFrame({"ds": test["date"]})
                prediction = np.maximum(
                    0.0, prophet.predict(future)["yhat"].to_numpy(dtype=float)
                )
                rows.append(
                    {
                        "key": "prophet",
                        "model": "Prophet",
                        "mae": round(mae(test["demand"].to_numpy(), prediction), 4),
                        "mcape": _round_mcape(
                            mcape(test["demand"].to_numpy(), prediction, window)["mean"]
                        ),
                        "status": "ok",
                        "tuned": False,
                        "selected": False,
                        "note": "Optional benchmark · automatic seasonality",
                    }
                )
            except Exception:  # pragma: no cover - optional dependency guard
                rows.append(_unavailable_row("prophet", "Prophet", "Prophet runtime failed."))
        else:
            rows.append(
                _unavailable_row(
                    "prophet",
                    "Prophet",
                    "Optional dependency not installed (pip install prophet).",
                )
            )

        rows.append(
            _unavailable_row(
                "lstm",
                "LSTM",
                "Optional deep-learning extra not installed; the tabular GBDT path remains fully functional.",
            )
        )
        return rows

    # ------------------------------------------------------------- response
    def forecast(
        self,
        code: str,
        horizon: int | None = None,
        model: str = "auto",
        trials: int | None = None,
    ) -> dict[str, Any]:
        """Run the full forecasting pipeline and build the API response."""
        artifact = self.get_artifact(code, horizon, model, trials)
        train = artifact.train_frame
        test = artifact.test_frame
        feature_set = artifact.feature_set
        context = train.tail(60)
        context_demand = context["demand"].astype(float).tolist()
        test_dates = [pd.Timestamp(date) for date in test["date"]]
        context_dates = [pd.Timestamp(date) for date in context["date"]]

        labels = [date.date().isoformat() for date in context_dates + test_dates]
        actual_chart = context_demand + test["demand"].astype(float).tolist()
        forecast_chart = [None] * len(context_dates) + artifact.forecast.tolist()
        lower_chart = [None] * len(context_dates) + artifact.lower.tolist()
        upper_chart = [None] * len(context_dates) + artifact.upper.tolist()

        residuals = artifact.residuals
        forecast_rows = [
            {
                "date": date.date().isoformat(),
                "demand": round(float(value), 3),
                "lower": round(float(low), 3),
                "upper": round(float(high), 3),
            }
            for date, value, low, high in zip(
                test_dates, artifact.forecast, artifact.lower, artifact.upper
            )
        ]

        from app.services.metrics_service import describe

        return {
            "vaccine": artifact.spec.to_dict(),
            "request": {
                "vaccine": artifact.spec.code,
                "horizon": artifact.horizon,
                "model": model,
                "trials": trials or self.default_trials,
            },
            "model": {
                "key": artifact.model_name,
                "label": MODEL_LABELS[artifact.model_name],
                "params": artifact.params,
                "tuning": artifact.tuning,
            },
            "best_model": artifact.model_name,
            "best_model_label": MODEL_LABELS[artifact.model_name],
            "cv_scores": artifact.cv_scores,
            "split_date": test_dates[0].date().isoformat(),
            "train_start": pd.Timestamp(train["date"].iloc[0]).date().isoformat(),
            "train_end": pd.Timestamp(train["date"].iloc[-1]).date().isoformat(),
            "historical": [
                {
                    "date": pd.Timestamp(row.date).date().isoformat(),
                    "demand": round(float(row.demand), 3),
                }
                for row in train.tail(120).itertuples()
            ],
            "actual": [
                {
                    "date": date.date().isoformat(),
                    "demand": round(float(value), 3),
                }
                for date, value in zip(test_dates, test["demand"].to_numpy())
            ],
            "forecast": forecast_rows,
            "chart": {
                "labels": labels,
                "actual": [round(float(value), 3) for value in actual_chart],
                "predicted": forecast_chart,
                "lower": lower_chart,
                "upper": upper_chart,
                "split_index": len(context_dates),
                "split_label": test_dates[0].date().isoformat(),
            },
            "metrics": artifact.metrics,
            "residuals": {
                "values": [round(float(value), 4) for value in residuals.tolist()],
                "histogram": histogram(residuals, bins=24),
                "summary": describe(residuals),
            },
            "benchmark": artifact.benchmark,
            "features": {
                "names": list(feature_set.feature_names),
                "lags": list(feature_set.lag_orders),
                "rolling_windows": list(feature_set.rolling_windows),
                "pacf": feature_set.metadata.get("lags", {}),
                "rows": feature_set.metadata.get("rows", 0),
                "dropped_warmup_rows": feature_set.metadata.get("dropped_warmup_rows", 0),
            },
            "tuning": artifact.tuning,
            "notes": artifact.notes,
        }


def floatsafe_mean(values: Sequence[float]) -> float:
    """Return a safe mean for tiny bootstrap histories."""
    array = np.asarray(values, dtype=float)
    return float(np.mean(array)) if array.size else 0.0


def _round_mcape(value: float | None) -> float | None:
    """Round MCAPE while preserving undefined (all-zero window) results."""
    return round(float(value), 4) if value is not None else None


def _unavailable_row(key: str, label: str, note: str) -> dict[str, Any]:
    return {
        "key": key,
        "model": label,
        "mae": None,
        "mcape": None,
        "status": "unavailable",
        "tuned": False,
        "selected": False,
        "note": note,
    }
