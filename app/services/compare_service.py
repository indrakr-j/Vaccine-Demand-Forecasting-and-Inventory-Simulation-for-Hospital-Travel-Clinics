"""Cross-vaccine policy comparison (paper Section V, comparison study)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.models.vaccine import VACCINES, VaccineSpec
from app.services.forecast_service import ForecastService
from app.services.inventory_service import InventoryService
from app.utils.logger import get_logger

logger = get_logger("compare")


class CompareService:
    """Run the full pipeline for all four vaccines and align the KPIs."""

    def __init__(
        self,
        forecast_service: ForecastService,
        inventory_service: InventoryService,
        *,
        default_horizon: int = 90,
        lead_time: int = 5,
        target_days: int = 45,
        dmax: int = 60,
        theta: float = 0.05,
    ) -> None:
        self.forecast = forecast_service
        self.inventory = inventory_service
        self.default_horizon = int(default_horizon)
        self.lead_time = int(lead_time)
        self.target_days = int(target_days)
        self.dmax = int(dmax)
        self.theta = float(theta)

    def _row(
        self, spec: VaccineSpec, percentile: int, model: str, trials: int | None
    ) -> dict[str, Any]:
        """Build one comparison row; failures are isolated per vaccine."""
        try:
            artifact = self.forecast.get_artifact(
                spec.code,
                horizon=self.default_horizon,
                model=model,
                trials=trials,
            )
            inventory = self.inventory.analyze(
                spec.code,
                percentile=percentile,
                horizon=self.default_horizon,
                lead_time=self.lead_time,
                target_days=self.target_days,
                dmax=self.dmax,
                theta=self.theta,
                model=model,
                trials=trials,
            )
            return {
                "code": spec.code,
                "name": spec.name,
                "category": spec.category,
                "color": spec.color,
                "status": "ok",
                "model": artifact.model_name,
                "model_label": (
                    "XGBoost" if artifact.model_name == "xgboost" else "LightGBM"
                ),
                "mae": artifact.metrics["mae"],
                "mcape": artifact.metrics["mcape"],
                "rop": inventory["rop"],
                "q_star": inventory["q_star"],
                "stockout_prob": inventory["stockout_prob"],
                "mean_days_of_supply": inventory["mean_days_of_supply"],
                "var_5": inventory["var_5"],
                "var_95": inventory["var_95"],
                "feasible": inventory["feasible"],
            }
        except Exception as exc:  # keep the comparison useful under partial failure
            logger.exception(
                "comparison row failed",
                extra={"event": "compare_failed", "vaccine": spec.code},
            )
            return {
                "code": spec.code,
                "name": spec.name,
                "category": spec.category,
                "color": spec.color,
                "status": "error",
                "error": str(exc),
                "model": None,
                "model_label": None,
                "mae": None,
                "mcape": None,
                "rop": None,
                "q_star": None,
                "stockout_prob": None,
                "mean_days_of_supply": None,
                "var_5": None,
                "var_95": None,
                "feasible": False,
            }

    def compare(
        self,
        percentile: int = 95,
        model: str = "auto",
        trials: int | None = None,
    ) -> dict[str, Any]:
        """Return one row per vaccine with forecasting and inventory KPIs.

        Vaccines are evaluated sequentially so the per-model OpenMP threads are
        not oversubscribed; repeated comparisons are served from the response
        cache.
        """
        results = [
            self._row(spec, percentile, model, trials) for spec in VACCINES
        ]

        successful = [row for row in results if row["status"] == "ok"]
        return {
            "percentile": int(percentile),
            "horizon": self.default_horizon,
            "lead_time": self.lead_time,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "results": results,
            "aggregate": {
                "vaccines": len(results),
                "successful": len(successful),
                "mean_mae": round(
                    sum(row["mae"] for row in successful) / len(successful), 4
                )
                if successful
                else None,
                "total_q_star": int(sum(row["q_star"] for row in successful))
                if successful
                else 0,
                "max_stockout_prob": round(
                    max(row["stockout_prob"] for row in successful), 6
                )
                if successful
                else None,
            },
            "chart": {
                "labels": [row["code"] for row in results],
                "series": [
                    {
                        "name": "Reorder point",
                        "key": "rop",
                        "color": "#42f5c8",
                        "data": [row["rop"] for row in results],
                    },
                    {
                        "name": "Order quantity",
                        "key": "q_star",
                        "color": "#7be0ff",
                        "data": [row["q_star"] for row in results],
                    },
                ],
            },
            "notes": [
                "All vaccines share the same percentile, lead time and holder constraints.",
                "The default comparison uses the tuned LightGBM path for interactive latency; pass model='auto' or 'xgboost' for full tuning.",
                "A 50th-percentile safety stock can deliberately tolerate stock-outs.",
                "Each row is independently trained and simulated, as specified in Section II.",
            ],
        }
