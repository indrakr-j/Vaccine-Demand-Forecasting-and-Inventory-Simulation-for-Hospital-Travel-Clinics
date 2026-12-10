"""Demand data access: deterministic synthetic generator + CSV uploads.

Real hospital demand is confidential, so the paper's data section is reproduced
with a seeded, clinically plausible generator (paper Section III).  Uploaded CSV
files with ``date,demand[,advance_bookings]`` replace the synthetic series for a
vaccine without touching the forecasting code.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import desc, select
from sqlalchemy.engine import Engine

from app.db import DatasetEvent, create_db_engine, init_db, make_session_factory, session_scope
from app.models.vaccine import VaccineSpec, get_vaccine
from app.utils.errors import DomainError, ValidationError

# Weekday multipliers: travel clinics are busiest Monday-Thursday and quiet at
# the weekend, producing the weekly seasonality described in Section II.
_DOW_FACTORS = np.array([1.18, 1.22, 1.14, 1.10, 1.06, 0.62, 0.52], dtype=float)

_SYNTH_CACHE: dict[tuple[str, int, str], pd.DataFrame] = {}

# Post-COVID study window: 2020-2021 are excluded from training and uploads.
STUDY_START_DATE = "2022-01-01"


def stable_seed(*parts: object) -> int:
    """Create a stable 32-bit seed from arbitrary identifiers.

    Python's salted ``hash()`` is deliberately avoided so that model and
    simulation results are reproducible across processes and containers.
    """
    joined = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(joined.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def generate_synthetic_series(
    spec: VaccineSpec,
    days: int = 1461,
    start: str = "2022-01-01",
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate a daily vaccine-demand series with realistic structure.

    The process combines an annual seasonal component (strongest for influenza),
    a weekly clinic pattern, a mild trend, over-dispersed Poisson noise and
    vaccine-specific zero inflation.  Government advance bookings are exposed as
    a known-future covariate, as specified in Section IV-A.

    Args:
        spec: Vaccine specification from the frozen catalogue.
        days: Number of daily observations.
        start: First calendar date.
        seed: Optional explicit seed; otherwise a stable vaccine-specific seed.

    Returns:
        DataFrame with ``date``, ``demand`` and ``advance_bookings`` columns.
    """
    if days < 120:
        raise DomainError("At least 120 days are required to build lag features.")
    rng = np.random.default_rng(seed if seed is not None else stable_seed("series", spec.code))
    dates = pd.date_range(start=start, periods=days, freq="D")
    index = np.arange(days, dtype=float)
    years = index / 365.25

    trend = 1.0 + 0.055 * years + 0.018 * np.sin(2.0 * np.pi * index / 430.0)
    weekly = _DOW_FACTORS[dates.dayofweek.to_numpy()]
    peak_doy = (spec.annual_peak_month - 0.5) * 30.4375
    doy = dates.dayofyear.to_numpy().astype(float)
    annual = 1.0 + spec.annual_amplitude * np.cos(
        2.0 * np.pi * (doy - peak_doy) / 365.25
    )
    # A narrow winter campaign window for influenza, on top of the harmonic.
    if spec.code == "FLU":
        campaign = 1.0 + 0.22 * np.exp(
            -0.5 * ((np.mod(doy - 350.0 + 182.625, 365.25) - 182.625) / 17.0) ** 2
        )
    else:
        campaign = 1.0

    baseline = spec.base_demand * np.maximum(0.25, trend * weekly * annual * campaign)
    shape = max(2.0, 1.0 / (spec.noise**2))
    overdispersed = baseline * rng.gamma(shape, 1.0 / shape, size=days)
    demand = rng.poisson(overdispersed).astype(int)

    zero_mask = rng.random(days) < spec.zero_inflation
    demand[zero_mask] = 0

    # Rare demand spikes (outbreak, travel-advisory response).  The feature
    # engine winsorises these causally before they enter lag features.
    spike_mask = rng.random(days) < 0.0045
    if np.any(spike_mask):
        factors = rng.uniform(1.8, 3.4, size=int(spike_mask.sum()))
        demand[spike_mask] = np.maximum(
            1, np.round(demand[spike_mask] * factors)
        ).astype(int)

    booking_noise = 0.62 + 0.76 * rng.random(days)
    bookings = np.round(baseline * spec.booking_share * booking_noise).astype(int)
    bookings[rng.random(days) < 0.03] = 0

    return pd.DataFrame(
        {
            "date": dates,
            "demand": demand.astype(float),
            "advance_bookings": bookings.astype(float),
        }
    )


def _normalise_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise an uploaded/generated frame into the canonical daily schema."""
    data = frame.copy()
    data.columns = [str(column).strip().lower() for column in data.columns]
    if "date" not in data.columns or "demand" not in data.columns:
        raise ValidationError(
            "CSV must contain 'date' and 'demand' columns.",
            details={"required": ["date", "demand"], "optional": ["advance_bookings"]},
        )
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["demand"] = pd.to_numeric(data["demand"], errors="coerce")
    if "advance_bookings" not in data.columns:
        data["advance_bookings"] = 0.0
    data["advance_bookings"] = pd.to_numeric(
        data["advance_bookings"], errors="coerce"
    )
    data = data.dropna(subset=["date", "demand"])
    data = data[np.isfinite(data["demand"])]
    data["demand"] = data["demand"].clip(lower=0.0)
    data["advance_bookings"] = (
        data["advance_bookings"].fillna(0.0).clip(lower=0.0)
    )
    if data.empty:
        raise ValidationError("CSV contains no valid dated demand rows.")
    data["date"] = data["date"].dt.normalize()

    # The study window starts after the COVID-19 disruption (paper Section II).
    # Uploaded series are trimmed to the same post-2021 window as the synthetic
    # generator so pandemic years never enter model training.
    study_start = pd.Timestamp(STUDY_START_DATE)
    if (data["date"] < study_start).any():
        data = data[data["date"] >= study_start]
    if data.empty:
        raise ValidationError(
            "Uploaded series falls entirely before 2022. COVID-disruption years "
            f"(2020-2021) are excluded; supply observations from {STUDY_START_DATE} onward.",
            details={"study_start": STUDY_START_DATE},
        )

    data = (
        data.groupby("date", as_index=False)
        .agg({"demand": "sum", "advance_bookings": "max"})
        .sort_values("date")
    )

    full_index = pd.date_range(data["date"].min(), data["date"].max(), freq="D")
    if len(full_index) > 4000:
        raise ValidationError("CSV date range exceeds 4,000 daily observations.")
    data = (
        data.set_index("date")
        .reindex(full_index)
        .rename_axis("date")
        .reset_index()
    )
    data["demand"] = data["demand"].fillna(0.0)
    data["advance_bookings"] = data["advance_bookings"].fillna(0.0)
    return data[["date", "demand", "advance_bookings"]]


class DataService:
    """Read, validate and persist vaccine demand series.

    Args:
        data_dir: Directory for uploaded CSV files.
        days: Synthetic series length.
        start: Synthetic series start date.
        engine: Shared SQLAlchemy Engine backed by PostgreSQL.
        database_url: Optional SQLAlchemy connection URL if ``engine`` is omitted.
    """

    MIN_UPLOAD_ROWS = 365

    def __init__(
        self,
        data_dir: str | Path,
        days: int = 1461,
        start: str = "2022-01-01",
        *,
        engine: Engine | None = None,
        database_url: str | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.upload_dir = self.data_dir / "uploads"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.days = int(days)
        self.start = str(start)
        if engine is None:
            from config import build_postgres_url

            engine = create_db_engine(database_url or build_postgres_url())
        self.engine = engine
        self._session_factory = make_session_factory(self.engine)
        self._init_db()

    # ------------------------------------------------------------------ DB
    def _init_db(self) -> None:
        init_db(self.engine)

    def _log_event(
        self,
        vaccine: str,
        action: str,
        *,
        filename: str | None = None,
        rows: int | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> None:
        with session_scope(self._session_factory) as session:
            session.add(
                DatasetEvent(
                    vaccine=vaccine,
                    action=action,
                    filename=filename,
                    rows=rows,
                    start_date=start_date,
                    end_date=end_date,
                    created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                )
            )

    def recent_events(self, limit: int = 12) -> list[dict[str, Any]]:
        """Return recent dataset upload/reset events for the admin console."""
        with session_scope(self._session_factory) as session:
            rows = session.scalars(
                select(DatasetEvent).order_by(desc(DatasetEvent.id)).limit(limit)
            ).all()
            return [row.to_dict() for row in rows]

    # -------------------------------------------------------------- Series
    @property
    def _upload_paths(self) -> list[Path]:
        return sorted(self.upload_dir.glob("*.csv"))

    def data_version(self) -> str:
        """Fingerprint the active datasets for cache invalidation."""
        parts: list[str] = []
        for path in self._upload_paths:
            stat = path.stat()
            parts.append(f"{path.name}:{stat.st_mtime_ns}:{stat.st_size}")
        if not parts:
            return f"synthetic:{self.days}:{self.start}:v1"
        digest = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()
        return f"uploads:{digest}"

    def _path_for(self, code: str) -> Path:
        return self.upload_dir / f"{code}.csv"

    def series(self, code: str, days: int | None = None) -> pd.DataFrame:
        """Load the active daily series for ``code``.

        Uploaded CSVs take precedence over the synthetic generator.  A copy is
        returned to protect the module-level synthetic cache.
        """
        spec = get_vaccine(code)
        path = self._path_for(spec.code)
        if path.exists():
            try:
                raw = pd.read_csv(path, encoding="utf-8-sig")
            except UnicodeDecodeError:
                raw = pd.read_csv(path, encoding="latin-1")
            frame = _normalise_frame(raw)
        else:
            key = (spec.code, self.days, self.start)
            cached = _SYNTH_CACHE.get(key)
            if cached is None:
                cached = generate_synthetic_series(
                    spec, days=self.days, start=self.start
                )
                _SYNTH_CACHE[key] = cached
            frame = cached.copy()
        if days is not None and len(frame) > days:
            frame = frame.tail(int(days)).reset_index(drop=True)
        return frame

    def source(self, code: str) -> str:
        """Return a human-readable data-source label."""
        return "Uploaded CSV" if self._path_for(get_vaccine(code).code).exists() else "Synthetic generator"

    def metadata(self, code: str) -> dict[str, Any]:
        """Describe one vaccine series for dashboards and the admin console."""
        spec = get_vaccine(code)
        frame = self.series(spec.code)
        demand = frame["demand"].to_numpy(dtype=float)
        event = next(
            (
                item
                for item in self.recent_events(limit=200)
                if item["vaccine"] == spec.code and item["action"] == "upload"
            ),
            None,
        )
        return {
            "code": spec.code,
            "name": spec.name,
            "color": spec.color,
            "source": self.source(spec.code),
            "rows": int(len(frame)),
            "start_date": frame["date"].iloc[0].date().isoformat(),
            "end_date": frame["date"].iloc[-1].date().isoformat(),
            "mean_demand": round(float(np.mean(demand)), 3),
            "sd_demand": round(float(np.std(demand, ddof=1)), 3),
            "zero_rate": round(float(np.mean(demand == 0.0)), 4),
            "total_doses": float(np.sum(demand)),
            "last_upload": event["created_at"] if event else None,
            "lead_time_days": spec.lead_time_days,
        }

    def all_metadata(self) -> list[dict[str, Any]]:
        """Describe every managed vaccine series."""
        from app.models.vaccine import VACCINES

        return [self.metadata(spec.code) for spec in VACCINES]

    # -------------------------------------------------------------- Upload
    def save_upload(self, code: str, frame: pd.DataFrame, filename: str) -> dict[str, Any]:
        """Validate and persist a replacement CSV series.

        Args:
            code: Target vaccine code.
            frame: Parsed CSV as a DataFrame.
            filename: Original client filename (recorded in the audit table).

        Returns:
            Updated series metadata.

        Raises:
            ValidationError: If the series is too short or malformed.
        """
        spec = get_vaccine(code)
        normalised = _normalise_frame(frame)
        if len(normalised) < self.MIN_UPLOAD_ROWS:
            raise ValidationError(
                f"Uploaded series must contain at least {self.MIN_UPLOAD_ROWS} daily observations.",
                details={"rows": int(len(normalised))},
            )
        if float(normalised["demand"].sum()) <= 0.0:
            raise ValidationError("Uploaded series must contain non-zero demand.")

        safe_name = Path(filename or "upload.csv").name
        target = self._path_for(spec.code)
        normalised.to_csv(target, index=False, date_format="%Y-%m-%d")
        self._log_event(
            spec.code,
            "upload",
            filename=safe_name,
            rows=int(len(normalised)),
            start_date=normalised["date"].iloc[0].date().isoformat(),
            end_date=normalised["date"].iloc[-1].date().isoformat(),
        )
        return self.metadata(spec.code)

    def reset(self, code: str) -> dict[str, Any]:
        """Remove an uploaded dataset and fall back to the synthetic generator."""
        spec = get_vaccine(code)
        path = self._path_for(spec.code)
        removed = path.exists()
        if removed:
            path.unlink()
        self._log_event(spec.code, "reset")
        payload = self.metadata(spec.code)
        payload["removed_upload"] = removed
        return payload

    def overview(self) -> dict[str, Any]:
        """Aggregate dataset state for the admin console."""
        return {
            "data_version": self.data_version(),
            "datasets": self.all_metadata(),
            "events": self.recent_events(limit=15),
            "upload_directory": str(self.upload_dir),
            "min_upload_rows": self.MIN_UPLOAD_ROWS,
        }


def parse_csv_bytes(raw: bytes) -> pd.DataFrame:
    """Parse an uploaded CSV payload with a helpful validation error."""
    if not raw:
        raise ValidationError("Uploaded file is empty.")
    try:
        frame = pd.read_csv(pd.io.common.BytesIO(raw), encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            frame = pd.read_csv(pd.io.common.BytesIO(raw), encoding="latin-1")
        except Exception as exc:
            raise ValidationError("Uploaded CSV could not be decoded.") from exc
    except Exception as exc:
        raise ValidationError("Uploaded file is not a valid CSV.") from exc
    if frame.shape[1] < 2:
        raise ValidationError("CSV must contain at least date and demand columns.")
    return frame
