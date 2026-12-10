"""Dynamic reorder-point and order-quantity optimisation (paper Section IV-B).

The implementation follows the paper's two-phase heuristic:

1. Start from a demand-scaled ``Q_base`` and expand outward in ``delta`` steps
   until a policy satisfies both the stock-out target and the days-of-supply
   band.
2. Walk downward one unit at a time while the policy remains feasible, returning
   the smallest feasible order quantity.

Every candidate is evaluated with a vectorised Monte Carlo replay (8,000
iterations by default) so the browser receives a fully simulated result.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from app.models.vaccine import get_vaccine
from app.services.data_service import stable_seed
from app.services.forecast_service import ForecastService
from app.services.metrics_service import histogram, vaR
from app.services.residual_service import ResidualService
from app.utils.errors import DomainError


def compute_rop_curve(
    forecast: Sequence[float],
    residuals: Sequence[float],
    percentile: float,
    lead_time: int,
) -> dict[str, np.ndarray | float]:
    """Compute daily reorder points from rolling forecasts.

    Paper equations:

    * Eq. (6): ``ROP = D_LT + SS``
    * Eq. (7): ``D_LT = sum_{k=0}^{LT-1} y_hat_{t+k}``
    * Eq. (8): ``SS = e_p x LT`` where ``e_p`` is the p-th residual percentile.

    The reorder point is recalculated for every day, while the percentile
    shortfall is estimated once from the rolling-origin residual sample.
    """
    values = np.asarray(forecast, dtype=float)
    if values.size == 0:
        raise DomainError("Forecast curve is empty.")
    lead_time = int(lead_time)
    if lead_time < 1:
        raise DomainError("Lead time must be at least one day.")
    horizon = values.size
    cumulative = np.concatenate([[0.0], np.cumsum(values)])
    tail_mean = float(np.mean(values[-max(1, lead_time):]))
    dlt = np.empty(horizon, dtype=float)
    for day in range(horizon):
        end = min(horizon, day + lead_time)
        shortfall = max(0, day + lead_time - horizon)
        dlt[day] = (cumulative[end] - cumulative[day]) + shortfall * tail_mean
    e_p = ResidualService.shortfall_percentile(residuals, percentile)
    safety_stock = e_p * lead_time
    return {
        "dlt": dlt,
        "ss": float(safety_stock),
        "e_p": float(e_p),
        "rop": dlt + safety_stock,
    }


def days_of_supply_distribution(order_quantity: float, scenarios: np.ndarray) -> np.ndarray:
    """Simulate days until ``order_quantity`` units are consumed.

    The result is the empirical distribution of inventory duration used for
    value-at-risk reporting (paper Eq. 10).
    """
    quantity = float(max(order_quantity, 0.0))
    if quantity <= 0:
        return np.zeros(scenarios.shape[0], dtype=float)
    cumulative = np.cumsum(scenarios, axis=1)
    reached = cumulative >= quantity
    first = np.where(reached.any(axis=1), reached.argmax(axis=1), scenarios.shape[1] - 1)
    previous = np.where(first > 0, np.take_along_axis(cumulative, np.maximum(first - 1, 0)[:, None], axis=1).ravel(), 0.0)
    day_demand = np.take_along_axis(scenarios, first[:, None], axis=1).ravel()
    fraction = np.clip((quantity - previous) / np.maximum(day_demand, 1e-9), 0.0, 1.0)
    dos = first + fraction
    dos = np.where(reached.any(axis=1), dos, float(scenarios.shape[1]))
    return np.clip(dos, 0.0, float(scenarios.shape[1]))


def simulate_policy_stockout(
    order_quantity: float,
    scenarios: np.ndarray,
    rop_curve: np.ndarray,
    lead_time: int,
) -> float:
    """Vectorised continuous-review simulation of stock-out days.

    Inventory starts at ``Q``.  A replenishment of ``Q`` is triggered whenever
    the inventory position reaches the current reorder point, provided no order
    is already in transit.  Orders arrive after the fixed lead time.

    Args:
        order_quantity: Candidate order size ``Q``.
        scenarios: ``(iterations, horizon)`` demand scenarios.
        rop_curve: Reorder point for each horizon day.
        lead_time: Fixed procurement lead time in days.

    Returns:
        Expected fraction of days with at least one stock-out.
    """
    iterations, horizon = scenarios.shape
    quantity = float(max(order_quantity, 0.0))
    on_hand = np.full(iterations, quantity, dtype=float)
    pipeline = np.zeros((iterations, horizon + lead_time + 2), dtype=float)
    stockout_days = np.zeros(iterations, dtype=float)
    rop = np.asarray(rop_curve, dtype=float)

    for day in range(horizon):
        on_hand += pipeline[:, day]
        demand = scenarios[:, day]
        sales = np.minimum(on_hand, demand)
        stockout_days += (demand > on_hand + 1e-9).astype(float)
        on_hand -= sales
        outstanding = pipeline[:, day + 1 : day + 1 + lead_time].sum(axis=1)
        position = on_hand + outstanding
        place = (position <= rop[day]) & (outstanding <= 1e-9)
        if np.any(place):
            pipeline[np.nonzero(place)[0], day + lead_time] += quantity

    return float(np.mean(stockout_days) / max(horizon, 1))


class InventoryService:
    """Run ROP/Q* optimisation and expose simulation traces."""

    def __init__(
        self,
        forecast_service: ForecastService,
        residual_service: ResidualService,
        *,
        mc_iterations: int = 8000,
        default_horizon: int = 90,
        default_lead_time: int = 5,
        n_jobs: int = 2,
    ) -> None:
        self.forecast = forecast_service
        self.residuals = residual_service
        self.mc_iterations = int(mc_iterations)
        self.default_horizon = int(default_horizon)
        self.default_lead_time = int(default_lead_time)
        self.n_jobs = int(n_jobs)

    def analyze(
        self,
        code: str,
        percentile: int = 95,
        horizon: int | None = None,
        lead_time: int | None = None,
        target_days: int = 45,
        dmax: int = 60,
        theta: float = 0.05,
        model: str = "auto",
        trials: int | None = None,
    ) -> dict[str, Any]:
        """Optimise ``Q*`` and return the full inventory dashboard payload."""
        spec = get_vaccine(code)
        horizon = int(horizon or self.default_horizon)
        lead_time = int(lead_time or self.default_lead_time)
        if int(percentile) not in (50, 95, 99):
            raise DomainError("percentile must be one of 50, 95 or 99.")
        if lead_time < 1:
            raise DomainError("lead_time must be at least one day.")
        if target_days <= 0 or dmax <= target_days:
            raise DomainError("Days-of-supply band is invalid.")
        if not (0.0 < theta < 1.0):
            raise DomainError("theta must be a fraction between 0 and 1.")

        artifact = self.forecast.get_artifact(
            spec.code, horizon=horizon, model=model, trials=trials
        )
        forecast = artifact.forecast
        if len(forecast) != horizon:
            horizon = len(forecast)
        target_mid = (float(target_days) + float(dmax)) / 2.0
        seed = int(
            stable_seed("inventory", spec.code, percentile, horizon, lead_time)
        )
        scenarios = self.residuals.bootstrap_scenarios(
            forecast,
            artifact.residuals,
            iterations=self.mc_iterations,
            horizon=horizon,
            seed=seed,
        )
        # Candidate screening uses the first 1,500 replications (the same random
        # draws as the full run).  The selected policy is then re-evaluated with
        # all 8,000 replications for the reported KPIs.  This keeps the two-phase
        # search interactive without weakening the final Monte Carlo evidence.
        screening_iterations = min(self.mc_iterations, 1500)
        screening_scenarios = scenarios[:screening_iterations]
        rop_data = compute_rop_curve(
            forecast, artifact.residuals, percentile, lead_time
        )
        rop_curve = np.asarray(rop_data["rop"], dtype=float)

        memo: dict[int, dict[str, Any]] = {}

        def evaluate(quantity: int) -> dict[str, Any]:
            quantity = int(quantity)
            if quantity in memo:
                return memo[quantity]
            dos_distribution = days_of_supply_distribution(
                quantity, screening_scenarios
            )
            stockout = simulate_policy_stockout(
                quantity, screening_scenarios, rop_curve, lead_time
            )
            mean_dos = float(np.mean(dos_distribution))
            var_low = float(np.percentile(dos_distribution, 5))
            var_high = float(np.percentile(dos_distribution, 95))
            # A small screening margin protects the final 8,000-replication
            # duration estimate from sampling noise between screening and final
            # Monte Carlo runs.
            feasible = (
                stockout <= theta
                and (target_days + 0.25) <= mean_dos <= dmax
            )
            result = {
                "q": quantity,
                "stockout_prob": stockout,
                "mean_dos": mean_dos,
                "var_5": var_low,
                "var_95": var_high,
                "feasible": bool(feasible),
            }
            memo[quantity] = result
            return result

        mean_forecast = max(1e-6, float(np.mean(forecast)))
        q_base = max(1, int(round(mean_forecast * target_mid)))
        delta = max(1, int(round(q_base * 0.035)))
        max_k = 40
        phase1_trace: list[dict[str, Any]] = []
        q_phase1: int | None = None

        for k in range(0, max_k + 1):
            if k == 0:
                candidates = [q_base]
            else:
                candidates = [q_base - k * delta, q_base + k * delta]
            for candidate in candidates:
                if candidate <= 0 or candidate in memo:
                    continue
                result = evaluate(candidate)
                result["stage"] = "phase1"
                result["step"] = k
                phase1_trace.append(result)
                if result["feasible"]:
                    q_phase1 = candidate
                    break
            if q_phase1 is not None:
                break

        feasible_policy = q_phase1 is not None
        if q_phase1 is None:
            # No policy satisfies both constraints (common for the 50th
            # percentile, where safety stock intentionally allows stock-outs).
            # Return the least-violating evaluated quantity as a diagnostic.
            def violation(item: dict[str, Any]) -> float:
                dos = item["mean_dos"]
                band = max(1.0, target_mid)
                dos_error = abs(dos - target_mid) / band
                stock_error = max(0.0, item["stockout_prob"] - theta) * 100.0
                upper_error = max(0.0, dos - dmax) / band
                lower_error = max(0.0, target_days - dos) / band
                return float(dos_error + stock_error + upper_error + lower_error)

            q_star = min(memo.values(), key=violation)["q"]
            q_phase1 = q_star
        else:
            q_star = q_phase1

        phase2_trace: list[dict[str, Any]] = []
        if feasible_policy and q_phase1 is not None:
            q_candidate = q_phase1
            for _ in range(400):
                next_quantity = q_candidate - 1
                if next_quantity <= 0:
                    break
                result = evaluate(next_quantity)
                result["stage"] = "phase2"
                phase2_trace.append(result)
                if not result["feasible"]:
                    break
                q_candidate = next_quantity
            q_star = q_candidate

        # Final KPIs use every Monte Carlo replication.
        dos_distribution = days_of_supply_distribution(q_star, scenarios)
        final_stockout = simulate_policy_stockout(
            q_star, scenarios, rop_curve, lead_time
        )
        risk = vaR(dos_distribution, 5, 95)
        final_feasible = bool(
            final_stockout <= theta and target_days <= risk["mean"] <= dmax
        )
        # Reconcile the screening result with the full Monte Carlo estimate.
        # A unit or two of adjustment is normally sufficient because one unit of
        # Q changes days-of-supply by less than a day.
        adjustments = 0
        while not final_feasible and adjustments < 200:
            if risk["mean"] < target_days:
                q_star += 1
            elif risk["mean"] > dmax:
                q_star = max(1, q_star - 1)
            else:
                break
            dos_distribution = days_of_supply_distribution(q_star, scenarios)
            final_stockout = simulate_policy_stockout(
                q_star, scenarios, rop_curve, lead_time
            )
            risk = vaR(dos_distribution, 5, 95)
            final_feasible = bool(
                final_stockout <= theta and target_days <= risk["mean"] <= dmax
            )
            adjustments += 1
        if adjustments:
            phase2_trace.append(
                {
                    "q": int(q_star),
                    "stockout_prob": float(final_stockout),
                    "mean_dos": float(risk["mean"]),
                    "var_5": float(risk["var_low"]),
                    "var_95": float(risk["var_high"]),
                    "feasible": bool(final_feasible),
                    "stage": "reconcile",
                    "step": None,
                }
            )

        dates = [pd_timestamp.date().isoformat() for pd_timestamp in artifact.test_frame["date"]]
        rop_payload = [
            {
                "day": day,
                "date": dates[day],
                "dlt": round(float(rop_data["dlt"][day]), 3),
                "ss": round(float(rop_data["ss"]), 3),
                "rop": round(float(rop_curve[day]), 3),
            }
            for day in range(horizon)
        ]
        forecast_payload = [
            {
                "day": day,
                "date": dates[day],
                "forecast": round(float(forecast[day]), 3),
                "lower": round(float(artifact.lower[day]), 3),
                "upper": round(float(artifact.upper[day]), 3),
            }
            for day in range(horizon)
        ]

        return {
            "vaccine": spec.to_dict(),
            "request": {
                "vaccine": spec.code,
                "percentile": int(percentile),
                "horizon": horizon,
                "lead_time": lead_time,
                "target_days": int(target_days),
                "dmax": int(dmax),
                "theta": float(theta),
                "model": model,
                "trials": trials,
            },
            "model": {
                "key": artifact.model_name,
                "label": "XGBoost" if artifact.model_name == "xgboost" else "LightGBM",
            },
            "rop": round(float(rop_data["rop"][0]), 3),
            "dlt": round(float(rop_data["dlt"][0]), 3),
            "ss": round(float(rop_data["ss"]), 3),
            "e_p": round(float(rop_data["e_p"]), 4),
            "q_star": int(q_star),
            "q_base": int(q_base),
            "delta": int(delta),
            "iterations": int(self.mc_iterations),
            "screening_iterations": int(screening_iterations),
            "stockout_prob": round(float(final_stockout), 6),
            "mean_days_of_supply": round(float(risk["mean"]), 3),
            "var_5": round(float(risk["var_low"]), 3),
            "var_95": round(float(risk["var_high"]), 3),
            "feasible": final_feasible,
            "constraints": {
                "theta": float(theta),
                "target_days": int(target_days),
                "dmax": int(dmax),
                "stockout_ok": bool(final_stockout <= theta),
                "duration_ok": bool(target_days <= risk["mean"] <= dmax),
            },
            "rop_curve": rop_payload,
            "forecast_curve": forecast_payload,
            "dos_distribution": {
                "histogram": histogram(dos_distribution, bins=24),
                "mean": round(float(risk["mean"]), 3),
                "var_5": round(float(risk["var_low"]), 3),
                "var_95": round(float(risk["var_high"]), 3),
                "min": round(float(np.min(dos_distribution)), 3),
                "max": round(float(np.max(dos_distribution)), 3),
            },
            "phase1_trace": [_round_trace(item) for item in phase1_trace],
            "phase2_trace": [_round_trace(item) for item in phase2_trace[-40:]],
            "policy": {
                "review": "continuous",
                "trigger": "inventory position <= daily ROP",
                "lead_time_days": lead_time,
                "expected_orders": "arrival after lead time",
            },
            "notes": [
                "ROP is recalculated daily from the rolling recursive forecast.",
                "Safety stock uses the positive p-th percentile of OOF residuals.",
                "Stock-out probability is the simulated fraction of days with unmet demand.",
                "The 95th percentile is the recommended default policy.",
            ],
        }


def _round_trace(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "q": int(item["q"]),
        "stockout_prob": round(float(item["stockout_prob"]), 5),
        "mean_dos": round(float(item["mean_dos"]), 2),
        "var_5": round(float(item["var_5"]), 2),
        "var_95": round(float(item["var_95"]), 2),
        "feasible": bool(item["feasible"]),
        "stage": item.get("stage"),
        "step": item.get("step"),
    }
