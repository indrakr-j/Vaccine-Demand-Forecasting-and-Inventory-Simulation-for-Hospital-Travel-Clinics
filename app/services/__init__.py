"""Service composition root.

Router controllers only read from this registry, keeping HTTP concerns out of
the forecasting and simulation logic (clean layered architecture).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from sqlalchemy.engine import Engine

from app.services.compare_service import CompareService
from app.services.data_service import DataService
from app.services.feature_engine import FeatureEngine
from app.services.forecast_service import ForecastService, optional_dependency_status
from app.services.inventory_service import InventoryService
from app.services.residual_service import ResidualService
from app.services.simulation_service import SimulationService


@dataclass
class ServiceRegistry:
    """Holds one configured instance of every domain service."""

    data: DataService
    features: FeatureEngine
    residuals: ResidualService
    forecast: ForecastService
    inventory: InventoryService
    simulation: SimulationService
    compare: CompareService

    def optional_dependencies(self) -> dict[str, bool]:
        """Return availability flags for optional benchmark libraries."""
        return optional_dependency_status()

    def clear_caches(self) -> None:
        """Clear in-process model artefacts (HTTP cache is cleared separately)."""
        self.forecast.clear_cache()


def build_services(
    config: Mapping[str, Any],
    *,
    engine: Engine | None = None,
) -> ServiceRegistry:
    """Construct the service graph from application configuration values.

    Args:
        config: Application configuration mapping.
        engine: Shared SQLAlchemy Engine backed by PostgreSQL.

    Returns:
        A fully wired :class:`ServiceRegistry`.
    """
    data = DataService(
        data_dir=config["DATA_DIR"],
        days=int(config["DATA_DAYS"]),
        start=str(config["DATA_START"]),
        engine=engine,
        database_url=str(config.get("DATABASE_URL") or ""),
    )
    features = FeatureEngine()
    residuals = ResidualService()
    forecast = ForecastService(
        data,
        features,
        residuals,
        default_trials=int(config["DEFAULT_TRIALS"]),
        max_trials=int(config["MAX_TRIALS"]),
        default_horizon=int(config["DEFAULT_HORIZON"]),
        lead_time=int(config["LEAD_TIME_DAYS"]),
        n_jobs=int(config["N_JOBS"]),
    )
    inventory = InventoryService(
        forecast,
        residuals,
        mc_iterations=int(config["MC_ITERATIONS"]),
        default_horizon=int(config["DEFAULT_HORIZON"]),
        default_lead_time=int(config["LEAD_TIME_DAYS"]),
        n_jobs=int(config["N_JOBS"]),
    )
    simulation = SimulationService(
        data,
        forecast,
        inventory,
        residuals,
        replay_days=int(config["REPLAY_DAYS"]),
        default_horizon=int(config["DEFAULT_HORIZON"]),
        lead_time=int(config["LEAD_TIME_DAYS"]),
        target_days=int(config["TARGET_DAYS"]),
        dmax=int(config["DMAX_DAYS"]),
        theta=float(config["THETA"]),
    )
    compare = CompareService(
        forecast,
        inventory,
        default_horizon=int(config["DEFAULT_HORIZON"]),
        lead_time=int(config["LEAD_TIME_DAYS"]),
        target_days=int(config["TARGET_DAYS"]),
        dmax=int(config["DMAX_DAYS"]),
        theta=float(config["THETA"]),
    )
    return ServiceRegistry(
        data=data,
        features=features,
        residuals=residuals,
        forecast=forecast,
        inventory=inventory,
        simulation=simulation,
        compare=compare,
    )
