import math

import numpy as np
import pytest

from app.ephemeris import Body
from app.propagation import CartesianState, CoastPropagator
from app.propulsion import (
    ConstantPerformanceEngine,
    EngineControlSegment,
    OperatingPoint,
    VariablePerformanceEngine,
    STANDARD_GRAVITY_M_S2,
)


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


class ZeroGravityEphemeris(StaticEphemeris):
    def __init__(self) -> None:
        self.bodies = {
            "sun": Body("sun", "Sun", 10, 10, 0.0, 1.0),
        }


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


def test_constant_thrust_accelerates_and_depletes_propellant() -> None:
    propagator = CoastPropagator(ZeroGravityEphemeris())
    initial_mass = 100.0
    thrust_newtons = 100.0
    isp_seconds = 1000.0
    duration_seconds = 10.0
    result = propagator.propagate_et(
        0.0,
        duration_seconds,
        CartesianState([7000, 0, 0], [0, 0, 0], initial_mass),
        output_step_seconds=5.0,
        force_bodies=("sun",),
        propulsion=ConstantPerformanceEngine(thrust_newtons, isp_seconds),
        control_segments=(
            EngineControlSegment(0.0, duration_seconds, (1.0, 0.0, 0.0), True),
        ),
        dry_mass_kg=50.0,
    )

    final = result["samples"][-1]
    mass_flow_rate = thrust_newtons / (isp_seconds * STANDARD_GRAVITY_M_S2)
    expected_mass = initial_mass - mass_flow_rate * duration_seconds
    expected_delta_v_km_s = (
        isp_seconds
        * STANDARD_GRAVITY_M_S2
        * math.log(initial_mass / expected_mass)
        / 1000
    )
    assert final["mass_kg"] == pytest.approx(expected_mass, abs=1e-10)
    assert final["velocity_km_s"][0] == pytest.approx(expected_delta_v_km_s, abs=1e-11)
    assert result["status"] == "propagated"


def test_engine_off_segment_coasts_without_mass_flow() -> None:
    propagator = CoastPropagator(ZeroGravityEphemeris())
    result = propagator.propagate_et(
        0.0,
        10.0,
        CartesianState([7000, 0, 0], [0, 0, 0], 100.0),
        output_step_seconds=10.0,
        force_bodies=("sun",),
        propulsion=ConstantPerformanceEngine(100.0, 1000.0),
        control_segments=(
            EngineControlSegment(0.0, 5.0, (1.0, 0.0, 0.0), True),
            EngineControlSegment(5.0, 10.0, (0.0, 0.0, 0.0), False),
        ),
        dry_mass_kg=50.0,
    )

    samples = result["samples"]
    assert [sample["elapsed_seconds"] for sample in samples] == [0.0, 5.0, 10.0]
    expected_mass_loss = 100.0 / (1000.0 * STANDARD_GRAVITY_M_S2) * 5.0
    assert samples[-1]["mass_kg"] == pytest.approx(100.0 - expected_mass_loss)
    assert samples[-1]["velocity_km_s"][0] == pytest.approx(
        samples[1]["velocity_km_s"][0]
    )


def test_variable_engine_uses_shared_interpolated_performance_command() -> None:
    propagator = CoastPropagator(ZeroGravityEphemeris())
    result = propagator.propagate_et(
        0.0,
        10.0,
        CartesianState([7000, 0, 0], [0, 0, 0], 100.0),
        output_step_seconds=10.0,
        force_bodies=("sun",),
        propulsion=VariablePerformanceEngine(
            (
                OperatingPoint(100.0, 1000.0),
                OperatingPoint(300.0, 2000.0),
            )
        ),
        control_segments=(
            EngineControlSegment(0.0, 10.0, (1.0, 0.0, 0.0), True, 0.5),
        ),
        dry_mass_kg=50.0,
    )

    expected_mass = 100.0 - 200.0 / (1500.0 * STANDARD_GRAVITY_M_S2) * 10.0
    expected_delta_v_km_s = (
        1500.0
        * STANDARD_GRAVITY_M_S2
        * math.log(100.0 / expected_mass)
        / 1000
    )
    assert result["samples"][-1]["mass_kg"] == pytest.approx(expected_mass)
    assert result["samples"][-1]["velocity_km_s"][0] == pytest.approx(
        expected_delta_v_km_s
    )


def test_dry_mass_event_stops_integration_at_dry_mass() -> None:
    propagator = CoastPropagator(ZeroGravityEphemeris())
    result = propagator.propagate_et(
        0.0,
        20.0,
        CartesianState([7000, 0, 0], [0, 0, 0], 10.0),
        output_step_seconds=5.0,
        force_bodies=("sun",),
        propulsion=ConstantPerformanceEngine(100.0, 1000.0),
        control_segments=(
            EngineControlSegment(0.0, 20.0, (1.0, 0.0, 0.0), True),
        ),
        dry_mass_kg=9.9,
    )

    final = result["samples"][-1]
    assert result["status"] == "dry_mass_reached"
    assert final["mass_kg"] == 9.9
    assert final["elapsed_seconds"] < 20.0
    assert all(sample["mass_kg"] >= 9.9 for sample in result["samples"])


def test_control_segments_must_cover_transfer_without_gaps() -> None:
    propagator = CoastPropagator(ZeroGravityEphemeris())
    with pytest.raises(ValueError, match="contiguous and ordered"):
        propagator.propagate_et(
            0.0,
            10.0,
            CartesianState([7000, 0, 0], [0, 0, 0], 100.0),
            output_step_seconds=5.0,
            force_bodies=("sun",),
            propulsion=ConstantPerformanceEngine(100.0, 1000.0),
            control_segments=(
                EngineControlSegment(0.0, 4.0, (1.0, 0.0, 0.0), True),
                EngineControlSegment(5.0, 10.0, (0.0, 0.0, 0.0), False),
            ),
            dry_mass_kg=50.0,
        )
