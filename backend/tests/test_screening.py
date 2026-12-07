import math

import numpy as np
import pytest

from app.propulsion import (
    STANDARD_GRAVITY_M_S2,
    ConstantPerformanceEngine,
    OperatingPoint,
    VariablePerformanceEngine,
)
from app.screening import (
    SCREEN_MARGIN,
    heliocentric_edelbaum_delta_v,
    screen_transfer,
)
from tests.test_optimization_initial_guess import (
    EARTH,
    MARS,
    SUN,
    CircularEphemeris,
)


DAY = 86400.0


def screen(duration_days: float, propulsion, initial_mass=1000.0, dry_mass=500.0):
    return screen_transfer(
        ephemeris=CircularEphemeris(),
        start_et=0.0,
        end_et=duration_days * DAY,
        departure_body=EARTH,
        arrival_body=MARS,
        departure_semimajor_axis_km=EARTH.reference_radius_km + 300,
        target_semimajor_axis_km=MARS.reference_radius_km + 500,
        initial_mass_kg=initial_mass,
        dry_mass_kg=dry_mass,
        propulsion=propulsion,
    )


def test_edelbaum_heliocentric_delta_v_for_coplanar_circles() -> None:
    mu = SUN.gravitational_parameter_km3_s2
    r1, r2 = 149597870.7, 227939200.0
    v1, v2 = math.sqrt(mu / r1), math.sqrt(mu / r2)
    departure = np.array([r1, 0, 0, 0, v1, 0])
    arrival = np.array([0, r2, 0, -v2, 0, 0])

    assert heliocentric_edelbaum_delta_v(departure, arrival, mu) == pytest.approx(
        v1 - v2
    )


def test_screen_rejects_burn_time_longer_than_transfer() -> None:
    # 0.5 N / Isp 3000 s from LEO to low Mars orbit needs ~250 days of thrust.
    result = screen(150, ConstantPerformanceEngine(0.5, 3000))

    assert result.passed is False
    assert "days of thrusting" in result.reason
    estimate = result.estimate
    assert estimate["escape_delta_v_km_s"] == pytest.approx(
        math.sqrt(EARTH.gravitational_parameter_km3_s2 / (EARTH.reference_radius_km + 300))
    )
    assert estimate["capture_delta_v_km_s"] == pytest.approx(
        math.sqrt(MARS.gravitational_parameter_km3_s2 / (MARS.reference_radius_km + 500))
    )
    assert estimate["minimum_burn_time_seconds"] > 150 * DAY


def test_screen_rejects_insufficient_propellant() -> None:
    result = screen(600, ConstantPerformanceEngine(0.5, 3000), dry_mass=900.0)

    assert result.passed is False
    assert "propellant-limited delta-v" in result.reason
    assert result.estimate["available_delta_v_km_s"] == pytest.approx(
        3000 * STANDARD_GRAVITY_M_S2 / 1000 * math.log(1000 / 900)
    )


def test_screen_passes_long_low_thrust_transfer() -> None:
    result = screen(450, ConstantPerformanceEngine(0.5, 3000))

    assert result.passed is True
    assert result.reason is None
    assert result.estimate["screened_delta_v_km_s"] == pytest.approx(
        SCREEN_MARGIN * result.estimate["estimated_delta_v_km_s"]
    )


def test_screen_uses_fastest_variable_engine_operating_point() -> None:
    engine = VariablePerformanceEngine(
        points=(OperatingPoint(0.2, 4000), OperatingPoint(1.0, 2500))
    )

    result = screen(200, engine)

    assert result.passed is True


def test_screen_skips_same_body_transfers() -> None:
    result = screen_transfer(
        ephemeris=CircularEphemeris(),
        start_et=0.0,
        end_et=300.0,
        departure_body=EARTH,
        arrival_body=EARTH,
        departure_semimajor_axis_km=7378.0,
        target_semimajor_axis_km=7378.0,
        initial_mass_kg=1000.0,
        dry_mass_kg=900.0,
        propulsion=ConstantPerformanceEngine(0.1, 3000),
    )

    assert result.passed is True
    assert result.estimate["applied"] is False
