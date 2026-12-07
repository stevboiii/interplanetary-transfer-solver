"""Pre-solve physical screening for low-thrust transfers.

The screen rejects a transfer before any NLP is built when a conservative,
low-thrust (Edelbaum) estimate shows that the spacecraft cannot supply the
required velocity change with its propellant, or cannot burn that propellant
within the fixed transfer time. A rejected point is not a proven
infeasibility; the estimate is deliberately reduced by ``SCREEN_MARGIN`` so the
screen only removes points that are clearly out of reach.

See ``finite_thrust_nbody_optimization_formulation.md`` section "Pre-solve
physical screening" for the authoritative definition.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, exp, log, pi, sqrt
from typing import Any

import numpy as np

from app.ephemeris import Body, EphemerisService
from app.propulsion import (
    STANDARD_GRAVITY_M_S2,
    ConstantPerformanceEngine,
    PropulsionModel,
    VariablePerformanceEngine,
)


SCREEN_MARGIN = 0.8
"""Fraction of the estimated delta-v that must be unattainable before rejecting."""


@dataclass(frozen=True)
class ScreeningResult:
    passed: bool
    reason: str | None
    estimate: dict[str, Any]


def _circular_speed(mu_km3_s2: float, radius_km: float) -> float:
    return sqrt(mu_km3_s2 / radius_km)


def _operating_points(propulsion: PropulsionModel) -> list[tuple[float, float]]:
    if isinstance(propulsion, ConstantPerformanceEngine):
        return [(propulsion.thrust_newtons, propulsion.specific_impulse_seconds)]
    if isinstance(propulsion, VariablePerformanceEngine):
        return [
            (point.thrust_newtons, point.specific_impulse_seconds)
            for point in propulsion.points
        ]
    raise ValueError("Unsupported propulsion model")


def heliocentric_edelbaum_delta_v(
    departure_state_km: np.ndarray,
    arrival_state_km: np.ndarray,
    sun_mu_km3_s2: float,
) -> float:
    """Edelbaum circle-to-circle delta-v between two heliocentric body states."""
    r1 = float(np.linalg.norm(departure_state_km[:3]))
    r2 = float(np.linalg.norm(arrival_state_km[:3]))
    h1 = np.cross(departure_state_km[:3], departure_state_km[3:6])
    h2 = np.cross(arrival_state_km[:3], arrival_state_km[3:6])
    cos_angle = float(
        np.clip(np.dot(h1, h2) / (np.linalg.norm(h1) * np.linalg.norm(h2)), -1, 1)
    )
    inclination_change = float(np.arccos(cos_angle))
    v1 = _circular_speed(sun_mu_km3_s2, r1)
    v2 = _circular_speed(sun_mu_km3_s2, r2)
    return sqrt(
        max(0.0, v1**2 + v2**2 - 2 * v1 * v2 * cos(pi / 2 * inclination_change))
    )


def screen_transfer(
    *,
    ephemeris: EphemerisService,
    start_et: float,
    end_et: float,
    departure_body: Body,
    arrival_body: Body,
    departure_semimajor_axis_km: float,
    target_semimajor_axis_km: float,
    initial_mass_kg: float,
    dry_mass_kg: float,
    propulsion: PropulsionModel,
) -> ScreeningResult:
    duration = end_et - start_et
    if departure_body.key == arrival_body.key:
        return ScreeningResult(
            passed=True,
            reason=None,
            estimate={"applied": False, "note": "same-body transfers are not screened"},
        )

    escape_delta_v = (
        _circular_speed(
            departure_body.gravitational_parameter_km3_s2,
            departure_semimajor_axis_km,
        )
        if departure_body.key != "sun"
        else 0.0
    )
    capture_delta_v = (
        _circular_speed(
            arrival_body.gravitational_parameter_km3_s2,
            target_semimajor_axis_km,
        )
        if arrival_body.key != "sun"
        else 0.0
    )

    sun = ephemeris.get_body("sun")

    def heliocentric_state(et: float, body: Body) -> np.ndarray:
        body_state = ephemeris.state_at_et(et, body.key)
        sun_state = ephemeris.state_at_et(et, "sun")
        return np.asarray(
            [
                *(
                    np.asarray(body_state["position_km"])
                    - np.asarray(sun_state["position_km"])
                ),
                *(
                    np.asarray(body_state["velocity_km_s"])
                    - np.asarray(sun_state["velocity_km_s"])
                ),
            ],
            dtype=float,
        )

    if departure_body.key == "sun" or arrival_body.key == "sun":
        heliocentric_delta_v = 0.0
    else:
        heliocentric_delta_v = heliocentric_edelbaum_delta_v(
            heliocentric_state(start_et, departure_body),
            heliocentric_state(end_et, arrival_body),
            sun.gravitational_parameter_km3_s2,
        )

    estimated_delta_v = escape_delta_v + heliocentric_delta_v + capture_delta_v
    screened_delta_v = SCREEN_MARGIN * estimated_delta_v

    points = _operating_points(propulsion)
    best_isp = max(isp for _, isp in points)
    exhaust_speed_km_s = best_isp * STANDARD_GRAVITY_M_S2 / 1000.0
    available_delta_v = exhaust_speed_km_s * log(initial_mass_kg / dry_mass_kg)

    # Shortest burn time that delivers the screened delta-v at any operating point.
    minimum_burn_time = float("inf")
    for thrust, isp in points:
        exhaust = isp * STANDARD_GRAVITY_M_S2 / 1000.0
        propellant = initial_mass_kg * (1.0 - exp(-screened_delta_v / exhaust))
        if initial_mass_kg - propellant < dry_mass_kg:
            continue
        mass_flow = thrust / (isp * STANDARD_GRAVITY_M_S2)
        minimum_burn_time = min(minimum_burn_time, propellant / mass_flow)

    estimate = {
        "applied": True,
        "method": "Edelbaum low-thrust estimate (escape spiral + heliocentric + capture spiral)",
        "margin": SCREEN_MARGIN,
        "escape_delta_v_km_s": escape_delta_v,
        "heliocentric_delta_v_km_s": heliocentric_delta_v,
        "capture_delta_v_km_s": capture_delta_v,
        "estimated_delta_v_km_s": estimated_delta_v,
        "screened_delta_v_km_s": screened_delta_v,
        "available_delta_v_km_s": available_delta_v,
        "minimum_burn_time_seconds": (
            minimum_burn_time if minimum_burn_time != float("inf") else None
        ),
        "transfer_duration_seconds": duration,
    }

    if screened_delta_v > available_delta_v:
        return ScreeningResult(
            passed=False,
            reason=(
                f"Estimated low-thrust delta-v ({estimated_delta_v:.2f} km/s; "
                f"{screened_delta_v:.2f} km/s after the {SCREEN_MARGIN:.0%} margin) "
                f"exceeds the propellant-limited delta-v ({available_delta_v:.2f} km/s)."
            ),
            estimate=estimate,
        )
    if minimum_burn_time > duration:
        return ScreeningResult(
            passed=False,
            reason=(
                f"Delivering {screened_delta_v:.2f} km/s needs at least "
                f"{minimum_burn_time / 86400:.0f} days of thrusting, longer than the "
                f"{duration / 86400:.0f}-day transfer."
            ),
            estimate=estimate,
        )
    return ScreeningResult(passed=True, reason=None, estimate=estimate)
