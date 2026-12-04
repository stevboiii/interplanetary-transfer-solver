import math

import numpy as np
import pytest

from app.ephemeris import Body
from app.propagation import CartesianState, CoastPropagator


class StaticEphemeris:
    def __init__(self) -> None:
        self.bodies = {
            "earth": Body("earth", "Earth", 399, 399, 398600.435436, 6378.1366),
        }

    def utc_to_et(self, utc: str) -> float:
        return float(utc)

    def get_body(self, body_key: str) -> Body:
        return self.bodies[body_key.lower()]

    def validate_et(self, et: float, body_key: str) -> Body:
        return self.get_body(body_key)

    def state_at_et(self, et: float, body_key: str) -> dict[str, object]:
        self.get_body(body_key)
        return {"position_km": [0.0, 0.0, 0.0]}


def test_circular_two_body_orbit_returns_to_initial_state() -> None:
    ephemeris = StaticEphemeris()
    propagator = CoastPropagator(ephemeris)
    radius_km = 7000.0
    mu = ephemeris.get_body("earth").gravitational_parameter_km3_s2
    circular_speed = math.sqrt(mu / radius_km)
    period = 2 * math.pi * math.sqrt(radius_km**3 / mu)

    result = propagator.propagate_et(
        0.0,
        period,
        CartesianState(
            position_km=[radius_km, 0, 0],
            velocity_km_s=[0, circular_speed, 0],
            mass_kg=750.0,
        ),
        output_step_seconds=period / 100,
        force_bodies=("earth",),
    )

    final = result["samples"][-1]
    assert np.linalg.norm(np.asarray(final["position_km"]) - [radius_km, 0, 0]) < 1e-4
    assert np.linalg.norm(np.asarray(final["velocity_km_s"]) - [0, circular_speed, 0]) < 1e-7
    assert final["mass_kg"] == 750.0
    assert result["integrator"]["name"] == "DOP853"


def test_coast_propagation_rejects_non_increasing_interval() -> None:
    propagator = CoastPropagator(StaticEphemeris())
    with pytest.raises(ValueError, match="End epoch must be after start epoch"):
        propagator.propagate_et(
            1.0,
            1.0,
            CartesianState([7000, 0, 0], [0, 7.5, 0], 750.0),
            60.0,
            ("earth",),
        )


def test_coast_propagation_includes_start_for_sub_tolerance_duration() -> None:
    propagator = CoastPropagator(StaticEphemeris())
    result = propagator.propagate_et(
        0.0,
        0.00005,
        CartesianState([7000, 0, 0], [0, 7.5, 0], 750.0),
        60.0,
        ("earth",),
    )

    samples = result["samples"]
    assert len(samples) == 2
    assert samples[0]["elapsed_seconds"] == 0.0
    assert samples[-1]["elapsed_seconds"] == 0.00005


def test_coast_propagation_rejects_duplicate_force_sources() -> None:
    propagator = CoastPropagator(StaticEphemeris())
    with pytest.raises(ValueError, match="cannot contain duplicates"):
        propagator.propagate_et(
            0.0,
            60.0,
            CartesianState([7000, 0, 0], [0, 7.5, 0], 750.0),
            60.0,
            ("earth", "earth"),
        )

    with pytest.raises(ValueError, match="cannot contain duplicates"):
        propagator.propagate_et(
            0.0,
            60.0,
            CartesianState([7000, 0, 0], [0, 7.5, 0], 750.0),
            60.0,
            ("earth", "EARTH"),
        )
