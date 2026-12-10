"""Request schemas and validation for every public API endpoint.

The validators deliberately avoid a web framework dependency so they can be
unit-tested directly.  All failures raise :class:`ValidationError`, which the
global handler maps to HTTP 400 with ``{"error": ..., "message": ...}``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from app.models.vaccine import CATALOGUE
from app.utils.errors import ValidationError

ALLOWED_MODELS = ("auto", "xgboost", "lightgbm")
ALLOWED_PERCENTILES = (50, 95, 99)


def _mapping(payload: Any) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValidationError("Request body must be a JSON object.")
    return payload


def _int(
    payload: Mapping[str, Any],
    field: str,
    default: int | None,
    minimum: int,
    maximum: int,
) -> int:
    value = payload.get(field, default)
    if value is None:
        raise ValidationError(f"'{field}' is required.", details={"field": field})
    if isinstance(value, bool):
        raise ValidationError(
            f"'{field}' must be an integer.", details={"field": field}
        )
    try:
        numeric = float(value)
        if not numeric.is_integer():
            raise ValueError
        parsed = int(numeric)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"'{field}' must be an integer.", details={"field": field}
        ) from exc
    if parsed < minimum or parsed > maximum:
        raise ValidationError(
            f"'{field}' must be between {minimum} and {maximum}.",
            details={"field": field, "min": minimum, "max": maximum},
        )
    return parsed


def _float(
    payload: Mapping[str, Any],
    field: str,
    default: float | None,
    minimum: float,
    maximum: float,
) -> float:
    value = payload.get(field, default)
    if value is None:
        raise ValidationError(f"'{field}' is required.", details={"field": field})
    if isinstance(value, bool):
        raise ValidationError(
            f"'{field}' must be a number.", details={"field": field}
        )
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"'{field}' must be a number.", details={"field": field}
        ) from exc
    if not (minimum <= parsed <= maximum):
        raise ValidationError(
            f"'{field}' must be between {minimum} and {maximum}.",
            details={"field": field, "min": minimum, "max": maximum},
        )
    return parsed


def _vaccine(payload: Mapping[str, Any]) -> str:
    value = payload.get("vaccine")
    if not isinstance(value, str) or not value.strip():
        raise ValidationError("'vaccine' is required.", details={"field": "vaccine"})
    code = value.strip().upper()
    if code not in CATALOGUE:
        raise ValidationError(
            f"Unknown vaccine '{value}'. Expected one of {', '.join(CATALOGUE)}.",
            details={"field": "vaccine", "allowed": list(CATALOGUE)},
        )
    return code


def _model(payload: Mapping[str, Any], default: str = "auto") -> str:
    value = payload.get("model", default)
    if value is None:
        return default
    if not isinstance(value, str) or value.lower() not in ALLOWED_MODELS:
        raise ValidationError(
            f"'model' must be one of {', '.join(ALLOWED_MODELS)}.",
            details={"field": "model", "allowed": list(ALLOWED_MODELS)},
        )
    return value.lower()


def _percentile(payload: Mapping[str, Any], default: int = 95) -> int:
    value = _int(payload, "percentile", default, 1, 99)
    if value not in ALLOWED_PERCENTILES:
        raise ValidationError(
            "'percentile' must be one of 50, 95 or 99.",
            details={"field": "percentile", "allowed": list(ALLOWED_PERCENTILES)},
        )
    return value


@dataclass(frozen=True, slots=True)
class ForecastRequest:
    """Validated payload for ``POST /api/forecast``."""

    vaccine: str
    horizon: int = 90
    model: str = "auto"
    trials: int = 3

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ForecastRequest":
        data = _mapping(payload)
        return cls(
            vaccine=_vaccine(data),
            horizon=_int(data, "horizon", 90, 7, 180),
            model=_model(data),
            trials=_int(data, "trials", 3, 1, 20),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class InventoryRequest:
    """Validated payload for ``POST /api/inventory``."""

    vaccine: str
    percentile: int = 95
    horizon: int = 90
    lead_time: int = 5
    target_days: int = 45
    dmax: int = 60
    theta: float = 0.05
    model: str = "auto"
    trials: int = 3

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "InventoryRequest":
        data = _mapping(payload)
        target_days = _int(data, "target_days", 45, 7, 180)
        dmax = _int(data, "dmax", 60, 10, 240)
        if dmax <= target_days:
            raise ValidationError(
                "'dmax' must be greater than 'target_days'.",
                details={"field": "dmax"},
            )
        return cls(
            vaccine=_vaccine(data),
            percentile=_percentile(data),
            horizon=_int(data, "horizon", 90, 7, 180),
            lead_time=_int(data, "lead_time", 5, 1, 30),
            target_days=target_days,
            dmax=dmax,
            theta=_float(data, "theta", 0.05, 0.001, 0.50),
            model=_model(data),
            trials=_int(data, "trials", 3, 1, 20),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CompareRequest:
    """Validated payload for ``POST /api/compare``.

    The cross-vaccine comparison defaults to the tuned LightGBM path for
    interactive latency; callers may request ``auto`` or ``xgboost`` explicitly.
    """

    percentile: int = 95
    model: str = "lightgbm"
    trials: int = 2

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "CompareRequest":
        data = _mapping(payload)
        return cls(
            percentile=_percentile(data),
            model=_model(data, default="lightgbm"),
            trials=_int(data, "trials", 2, 1, 20),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ReplayRequest:
    """Validated payload for ``POST /api/replay``."""

    vaccine: str
    percentile: int = 95
    horizon: int = 180

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ReplayRequest":
        data = _mapping(payload)
        return cls(
            vaccine=_vaccine(data),
            percentile=_percentile(data),
            horizon=_int(data, "horizon", 180, 60, 365),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
