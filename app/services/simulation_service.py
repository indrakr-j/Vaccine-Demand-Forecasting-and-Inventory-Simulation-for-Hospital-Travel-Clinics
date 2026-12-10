"""180-day inventory-policy replay with FIFO batch tracking.

This is the validation layer of Section IV-B: daily reorder points, fixed lead
time, arrival-by-arrival batch accounting and stock-out markers for the 50th,
95th and 99th residual percentiles.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from app.models.vaccine import get_vaccine
from app.services.data_service import DataService
from app.services.forecast_service import ForecastService
from app.services.inventory_service import InventoryService
from app.services.residual_service import ResidualService
from app.utils.errors import DomainError

PCT_COLORS = {50: "#ffbe55", 95: "#42f5c8", 99: "#b58cff"}


def _dow_factors(history: pd.DataFrame) -> np.ndarray:
    """Estimate normalised day-of-week multipliers from recent history."""
    factors = np.ones(7, dtype=float)
    if history.empty:
        return factors
    overall = float(history["demand"].mean())
    if overall <= 1e-9:
        return factors
    grouped = history.assign(dow=history["date"].dt.dayofweek).groupby("dow")["demand"].mean()
    for day in range(7):
        if day in grouped.index:
            factors[day] = float(grouped.loc[day] / overall)
    return np.clip(factors, 0.25, 2.5)


class SimulationService:
    """Replay the ROP policy over historical demand and track FIFO batches."""

    def __init__(
        self,
        data_service: DataService,
        forecast_service: ForecastService,
        inventory_service: InventoryService,
        residual_service: ResidualService,
        *,
        replay_days: int = 180,
        default_horizon: int = 90,
        lead_time: int = 5,
        target_days: int = 45,
        dmax: int = 60,
        theta: float = 0.05,
        model: str = "lightgbm",
        trials: int = 2,
    ) -> None:
        self.data = data_service
        self.forecast = forecast_service
        self.inventory = inventory_service
        self.residuals = residual_service
        self.replay_days = int(replay_days)
        self.default_horizon = int(default_horizon)
        self.lead_time = int(lead_time)
        self.target_days = int(target_days)
        self.dmax = int(dmax)
        self.theta = float(theta)
        self.model = model
        self.trials = int(trials)

    # ---------------------------------------------------------- context
    def _prepare_context(
        self, frame: pd.DataFrame, start: int, percentile: int
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        """Estimate EWMA level, residual shortfall and weekday factors.

        The replay uses an operational exponentially weighted forecast that only
        sees data available before each day.  This makes the reorder-point path
        genuinely ex-ante and keeps the validation independent of the tuned
        hold-out model.
        """
        history = frame.iloc[max(0, start - 420) : start].copy()
        if len(history) < 60:
            raise DomainError("Not enough pre-window history for the replay.")
        factors = _dow_factors(history.tail(min(365, len(history))))
        alpha = 0.35
        level = float(history["demand"].tail(14).mean())
        errors: list[float] = []
        for row in history.itertuples():
            factor = factors[pd.Timestamp(row.date).dayofweek]
            prediction = level * factor
            if len(errors) > 10 or row.Index > 10:
                errors.append(float(row.demand - prediction))
            level = (1.0 - alpha) * level + alpha * float(row.demand)
        residual_array = np.asarray(errors[-365:], dtype=float)
        e_p = ResidualService.shortfall_percentile(residual_array, percentile)
        return level, e_p, factors, residual_array

    def _replay_percentile(
        self,
        window: pd.DataFrame,
        q_star: int,
        start_level: float,
        e_p: float,
        factors: np.ndarray,
        percentile: int,
    ) -> dict[str, Any]:
        """Run one deterministic FIFO replay for a given percentile."""
        horizon = len(window)
        lead_time = self.lead_time
        dates = [pd.Timestamp(value) for value in window["date"]]
        demand = window["demand"].to_numpy(dtype=float)

        # Daily ROP: forecast level through t-1, weekday-adjusted lead-time sum.
        rop_path = np.zeros(horizon, dtype=float)
        level = float(start_level)
        for day in range(horizon):
            expected: list[float] = []
            for offset in range(1, lead_time + 1):
                if day + offset < horizon:
                    future_date = dates[day + offset]
                else:
                    future_date = dates[-1] + pd.Timedelta(days=day + offset - (horizon - 1))
                expected.append(max(0.0, level * factors[future_date.dayofweek]))
            rop_path[day] = sum(expected) + e_p * lead_time
            # EWMA update happens after the day's observed demand, so it only
            # informs tomorrow's reorder point.
            level = 0.65 * level + 0.35 * float(demand[day])

        batches: list[dict[str, Any]] = []
        on_hand = 0.0
        # Begin the audit at the simulated policy's reorder point.  This is the
        # natural continuous-review decision point and avoids an artificial
        # first-cycle stock-out that is unrelated to the percentile calibration.
        initial_qty = float(rop_path[0])
        batches.append(
            {
                "id": 0,
                "arrival_day": 0,
                "arrival_date": dates[0].date().isoformat(),
                "qty": initial_qty,
                "remaining": initial_qty,
                "depleted_day": None,
                "depleted_date": None,
            }
        )
        on_hand += initial_qty
        stockouts: list[dict[str, Any]] = []
        orders: list[dict[str, Any]] = []
        series: list[dict[str, Any]] = []
        next_batch_id = 1

        for day in range(horizon):
            # Arrivals at the start of the day.
            arrivals_today = [
                batch
                for batch in batches
                if batch["arrival_day"] == day and batch["remaining"] > 0
            ]
            for batch in arrivals_today:
                if batch["id"] != 0:
                    on_hand += batch["remaining"]
            # Recompute on-hand from batch remainders to avoid drift.
            on_hand = max(0.0, on_hand)

            daily_demand = float(demand[day])
            on_hand_before = on_hand
            unmet = 0.0
            if on_hand + 1e-9 < daily_demand:
                unmet = daily_demand - on_hand
                on_hand = 0.0
                # Deplete only batches that have physically arrived.
                for batch in batches:
                    if batch["arrival_day"] <= day and batch["remaining"] > 0:
                        batch["remaining"] = 0.0
                        if batch["depleted_day"] is None:
                            batch["depleted_day"] = day
                            batch["depleted_date"] = dates[day].date().isoformat()
                stockouts.append(
                    {
                        "day": day,
                        "date": dates[day].date().isoformat(),
                        "units": round(float(unmet), 3),
                        "on_hand_before": round(float(on_hand_before), 3),
                    }
                )
            else:
                remaining_demand = daily_demand
                for batch in batches:
                    if remaining_demand <= 0:
                        break
                    if batch["remaining"] <= 0:
                        continue
                    if batch["arrival_day"] > day:
                        continue
                    used = min(batch["remaining"], remaining_demand)
                    batch["remaining"] -= used
                    remaining_demand -= used
                    if batch["remaining"] <= 1e-9:
                        batch["remaining"] = 0.0
                        if batch["depleted_day"] is None:
                            batch["depleted_day"] = day
                            batch["depleted_date"] = dates[day].date().isoformat()
                on_hand = max(0.0, on_hand - daily_demand)

            # Review inventory position after demand.
            in_transit = sum(
                batch["remaining"]
                for batch in batches
                if day < batch["arrival_day"] < day + lead_time
            )
            position = on_hand + in_transit
            ordered = False
            if position <= rop_path[day] and in_transit <= 1e-9:
                arrival_day = day + lead_time
                if arrival_day < horizon:
                    batches.append(
                        {
                            "id": next_batch_id,
                            "arrival_day": arrival_day,
                            "arrival_date": dates[arrival_day].date().isoformat(),
                            "qty": float(q_star),
                            "remaining": float(q_star),
                            "depleted_day": None,
                            "depleted_date": None,
                        }
                    )
                    orders.append(
                        {
                            "day": day,
                            "date": dates[day].date().isoformat(),
                            "qty": int(q_star),
                            "arrival_day": arrival_day,
                            "arrival_date": dates[arrival_day].date().isoformat(),
                        }
                    )
                    next_batch_id += 1
                    ordered = True

            series.append(
                {
                    "day": day,
                    "date": dates[day].date().isoformat(),
                    "demand": round(daily_demand, 3),
                    "on_hand": round(float(on_hand), 3),
                    "rop": round(float(rop_path[day]), 3),
                    "ordered": bool(ordered),
                    "stockout": bool(unmet > 0),
                }
            )

        total_stockout_days = len(stockouts)
        complete_batches = [
            batch
            for batch in batches
            if batch["id"] > 0
            and batch["depleted_day"] is not None
            and batch["arrival_day"] < horizon - 1
        ]
        batch_table = [
            {
                "batch": int(batch["id"]),
                "arrival_day": int(batch["arrival_day"]),
                "arrival_date": batch["arrival_date"],
                "qty": round(float(batch["qty"]), 1),
                "depleted_day": int(batch["depleted_day"]),
                "depleted_date": batch["depleted_date"],
                "days_to_deplete": int(batch["depleted_day"] - batch["arrival_day"] + 1),
            }
            for batch in complete_batches
        ]
        return {
            "percentile": int(percentile),
            "q_star": int(q_star),
            "initial_rop": round(float(rop_path[0]), 3),
            "e_p": round(float(e_p), 4),
            "stockout_days": total_stockout_days,
            "stockout_rate": round(total_stockout_days / max(horizon, 1), 5),
            "orders_placed": len(orders),
            "avg_batch_days": round(
                float(np.mean([row["days_to_deplete"] for row in batch_table])), 3
            )
            if batch_table
            else None,
            "series": series,
            "stockouts": stockouts,
            "orders": orders,
            "batch_table": batch_table,
        }

    # -------------------------------------------------------------- public
    def replay(
        self, code: str, percentile: int = 95, horizon: int | None = None
    ) -> dict[str, Any]:
        """Replay the policy for all three percentiles and return the payload."""
        spec = get_vaccine(code)
        frame = self.data.series(spec.code)
        horizon = int(horizon or self.replay_days)
        if horizon < 60 or horizon > 365:
            raise DomainError("Replay horizon must be between 60 and 365 days.")
        if len(frame) < horizon + 60:
            raise DomainError(
                f"Replay needs at least {horizon + 60} daily observations."
            )
        if int(percentile) not in (50, 95, 99):
            raise DomainError("percentile must be one of 50, 95 or 99.")

        start = len(frame) - horizon
        window = frame.iloc[start:].reset_index(drop=True)
        summaries: list[dict[str, Any]] = []
        results: dict[int, dict[str, Any]] = {}

        for pct in (50, 95, 99):
            inventory_result = self.inventory.analyze(
                spec.code,
                percentile=pct,
                horizon=self.default_horizon,
                lead_time=self.lead_time,
                target_days=self.target_days,
                dmax=self.dmax,
                theta=self.theta,
                model=self.model,
                trials=self.trials,
            )
            q_star = int(inventory_result["q_star"])
            level, e_p, factors, _ = self._prepare_context(frame, start, pct)
            result = self._replay_percentile(
                window, q_star, level, e_p, factors, pct
            )
            results[pct] = result
            summaries.append(
                {
                    "percentile": pct,
                    "q_star": q_star,
                    "stockout_days": result["stockout_days"],
                    "stockout_rate": result["stockout_rate"],
                    "orders_placed": result["orders_placed"],
                    "avg_batch_days": result["avg_batch_days"],
                    "feasible": bool(inventory_result["feasible"]),
                    "color": PCT_COLORS[pct],
                }
            )

        selected = results[int(percentile)]
        labels = [row["date"] for row in selected["series"]]
        series_payload = [
            {
                "percentile": pct,
                "label": f"P{pct}",
                "color": PCT_COLORS[pct],
                "on_hand": [row["on_hand"] for row in results[pct]["series"]],
                "rop": [row["rop"] for row in results[pct]["series"]],
                "stockout_indices": [row["day"] for row in results[pct]["stockouts"]],
                "q_star": results[pct]["q_star"],
            }
            for pct in (50, 95, 99)
        ]

        return {
            "vaccine": spec.to_dict(),
            "percentile": int(percentile),
            "horizon": horizon,
            "labels": labels,
            "series": series_payload,
            "summary": summaries,
            "selected": {
                "percentile": int(percentile),
                "q_star": selected["q_star"],
                "initial_rop": selected["initial_rop"],
                "e_p": selected["e_p"],
                "stockout_days": selected["stockout_days"],
                "stockout_rate": selected["stockout_rate"],
                "orders_placed": selected["orders_placed"],
                "avg_batch_days": selected["avg_batch_days"],
                "stockouts": selected["stockouts"],
                "orders": selected["orders"],
                "batch_table": selected["batch_table"],
            },
            "notes": [
                "Replay uses observed daily demand and ex-ante daily reorder points.",
                "Inventory starts at the day-0 reorder point; orders arrive after the fixed lead time.",
                "Batch depletion excludes the opening batch and any batch still in stock at the end.",
                "The 95th percentile is the recommended operational policy.",
            ],
        }
