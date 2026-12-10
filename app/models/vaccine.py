"""Vaccine catalogue and immutable domain specifications.

The four vaccine families mirror the scope of the hospital travel-clinic case
study in Section II of the paper.  ``VaccineSpec`` is frozen so that a request
cannot mutate shared catalogue state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class VaccineSpec:
    """Immutable description of one vaccine managed by the clinic.

    Attributes:
        code: Three-letter identifier used by the API (e.g. ``DPT``).
        name: Clinical / trade name shown in reports.
        category: Short disease-family label.
        base_demand: Mean daily doses in the synthetic generator.
        annual_amplitude: Strength of the annual seasonal component (0-1).
        annual_peak_month: Month (1-12) of peak annual demand.
        zero_inflation: Probability of a zero-demand day.
        noise: Coefficient of variation for the over-dispersed demand process.
        booking_share: Share of demand known in advance via government bookings.
        color: UI accent colour token.
        lead_time_days: Fixed known procurement lead time (paper Section II).
        description: Human-readable clinical context.
        storage_note: Cold-chain / potency note used in the UI.
    """

    code: str
    name: str
    category: str
    base_demand: float
    annual_amplitude: float
    annual_peak_month: int
    zero_inflation: float
    noise: float
    booking_share: float
    color: str
    lead_time_days: int
    description: str
    storage_note: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary representation."""
        return asdict(self)


VACCINES: tuple[VaccineSpec, ...] = (
    VaccineSpec(
        code="DPT",
        name="DPT (Tdap)",
        category="Diphtheria · Tetanus · Pertussis",
        base_demand=42.0,
        annual_amplitude=0.10,
        annual_peak_month=7,
        zero_inflation=0.02,
        noise=0.21,
        booking_share=0.18,
        color="#42f5c8",
        lead_time_days=5,
        description=(
            "Adult Tdap boosters for pre-travel consultation and occupational "
            "immunisation programmes."
        ),
        storage_note="Refrigerate at 2–8 °C; protect from light. Do not freeze.",
    ),
    VaccineSpec(
        code="FLU",
        name="Influenza",
        category="Seasonal influenza",
        base_demand=30.0,
        annual_amplitude=0.62,
        annual_peak_month=12,
        zero_inflation=0.05,
        noise=0.26,
        booking_share=0.24,
        color="#7be0ff",
        lead_time_days=5,
        description=(
            "Seasonal influenza vaccination with a pronounced winter peak and "
            "government advance-booking allocation."
        ),
        storage_note="Refrigerate at 2–8 °C; single-dose vials preferred.",
    ),
    VaccineSpec(
        code="JEC",
        name="Japanese Encephalitis",
        category="Japanese encephalitis",
        base_demand=10.0,
        annual_amplitude=0.24,
        annual_peak_month=6,
        zero_inflation=0.20,
        noise=0.36,
        booking_share=0.12,
        color="#ffd18e",
        lead_time_days=5,
        description=(
            "Traveller-specific Japanese encephalitis course, characterised by "
            "sparse and zero-inflated demand."
        ),
        storage_note="Refrigerate at 2–8 °C; potency-sensitive, avoid heat exposure.",
    ),
    VaccineSpec(
        code="VER",
        name="Rabies (Verorab)",
        category="Rabies post-exposure",
        base_demand=7.0,
        annual_amplitude=0.16,
        annual_peak_month=8,
        zero_inflation=0.28,
        noise=0.44,
        booking_share=0.10,
        color="#b58cff",
        lead_time_days=5,
        description=(
            "Rabies pre- and post-exposure prophylaxis with highly variable, "
            "intermittent demand and cold-chain constraints."
        ),
        storage_note="Refrigerate at 2–8 °C; never freeze. Track batch potency.",
    ),
)

CATALOGUE: dict[str, VaccineSpec] = {spec.code: spec for spec in VACCINES}


def get_vaccine(code: str) -> VaccineSpec:
    """Return the catalogue entry for ``code``.

    Raises:
        KeyError: If the code is not part of the managed catalogue.
    """
    try:
        return CATALOGUE[code.strip().upper()]
    except (AttributeError, KeyError) as exc:  # pragma: no cover - message path
        raise KeyError(f"Unknown vaccine code: {code!r}") from exc


def vaccine_codes() -> tuple[str, ...]:
    """Return the stable order of vaccine codes used across the platform."""
    return tuple(spec.code for spec in VACCINES)


def catalogue_payload() -> list[dict[str, Any]]:
    """Return the catalogue as a list of JSON-safe dictionaries for the UI."""
    return [spec.to_dict() for spec in VACCINES]
