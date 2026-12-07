import math

import casadi as ca
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from app.lambert import propagate_two_body, solve_lambert_zero_revolution
from app.multiphase import switch_radius
from app.orbits import OrbitElements, OrbitService
from app.phases import mee
from app.phases.nbody import build_ephemeris_splines, nbody_functions
from app.phases.seed import _lambert_bridge, averaged_spiral_seed
from app.propulsion import STANDARD_GRAVITY_M_S2
from app.schemas import TransferOptimizationRequest
from tests.test_optimization_initial_guess import (
    EARTH,
    SUN,
    CircularEphemeris,
    build_request,
)


MU = EARTH.gravitational_parameter_km3_s2
SUN_MU = SUN.gravitational_parameter_km3_s2


def test_mee_matches_orbit_service_state() -> None:
    ephemeris = CircularEphemeris()
    orbit = OrbitElements(
        altitude_km=900,
        eccentricity=0.2,
        inclination_deg=35,
        raan_deg=70,
        argument_of_periapsis_deg=40,
        true_anomaly_deg=120,
    )
    resolved = OrbitService(ephemeris).resolve("0", "earth", orbit)
    a = EARTH.reference_radius_km + orbit.altitude_km
    elements, longitude = mee.keplerian_to_mee(
        a * (1 - orbit.eccentricity**2),
        orbit.eccentricity,
        math.radians(orbit.inclination_deg),
        math.radians(orbit.raan_deg),
        math.radians(orbit.argument_of_periapsis_deg),
        math.radians(orbit.true_anomaly_deg),
    )

    position, velocity = mee.mee_to_cartesian(elements, longitude, MU)

    np.testing.assert_allclose(position, resolved["body_centered_position_km"], atol=1e-8)
    np.testing.assert_allclose(velocity, resolved["body_centered_velocity_km_s"], atol=1e-11)
    recovered, recovered_longitude = mee.cartesian_to_mee(position, velocity, MU)
    np.testing.assert_allclose(recovered, elements, atol=1e-9)
    assert math.remainder(recovered_longitude - longitude, 2 * math.pi) == pytest.approx(
        0, abs=1e-12
    )


def test_averaged_tangential_spiral_matches_edelbaum_and_rocket_equation() -> None:
    radius = 6678.0
    switch = 7 * radius
    thrust, isp, mass = 0.5, 3000.0, 1000.0

    seed = averaged_spiral_seed(
        mu=MU,
        elements=np.array([radius, 0, 0, 0, 0]),
        mass=mass,
        switch_p=switch,
        thrust_newtons=thrust,
        specific_impulse_seconds=isp,
        backward=False,
        maximum_duration=1e9,
    )

    exhaust = isp * STANDARD_GRAVITY_M_S2 / 1000
    delta_v = math.sqrt(MU / radius) - math.sqrt(MU / switch)
    burned = mass * (1 - math.exp(-delta_v / exhaust))
    expected_duration = burned / (thrust / (isp * STANDARD_GRAVITY_M_S2))
    assert seed.duration == pytest.approx(expected_duration, rel=1e-5)
    assert seed.elements_at(seed.duration)[0] == pytest.approx(switch, rel=1e-6)
    assert seed.mass_at(seed.duration) == pytest.approx(mass - burned, rel=1e-6)


def test_averaged_dynamics_track_osculating_propagation() -> None:
    rates = mee.averaged_rates_function()
    state = ca.SX.sym("state", 5)
    longitude = ca.SX.sym("longitude")
    weights = ca.SX.sym("weights", 5)
    acceleration = 1e-3
    direction = mee.steering_direction_expr(state, longitude, weights)
    osculating, longitude_rate = mee.osculating_rates_expr(
        state, longitude, acceleration * direction, 1.0
    )
    osculating_rhs = ca.Function(
        "rhs", [state, longitude, weights], [osculating, longitude_rate]
    )
    weight_value = np.array([0.6, 0.3, 0.2, 0.5, 0.4])
    weight_value /= np.linalg.norm(weight_value)
    initial = np.array([1.0, 0.05, 0.02, 0.1, 0.05])
    duration = 2 * math.pi * 40

    def full(_: float, y: np.ndarray) -> np.ndarray:
        element_rates, l_rate = osculating_rhs(y[:5], y[5], weight_value)
        return np.concatenate((np.asarray(element_rates).ravel(), [float(l_rate)]))

    def averaged(_: float, y: np.ndarray) -> np.ndarray:
        return np.asarray(rates(y, weight_value, acceleration)).ravel()

    reference = solve_ivp(full, (0, duration), [*initial, 0.0], rtol=1e-10, atol=1e-12)
    mean = solve_ivp(averaged, (0, duration), initial, rtol=1e-10, atol=1e-12)

    assert mean.y[0, -1] / reference.y[0, -1] - 1 == pytest.approx(0, abs=2e-3)
    np.testing.assert_allclose(mean.y[1:5, -1], reference.y[1:5, -1], atol=1e-2)
    # The averaged model really changes the slow elements.
    assert abs(mean.y[0, -1] - initial[0]) > 0.5


def test_inclination_weights_change_plane_of_circular_orbit() -> None:
    rates = mee.averaged_rates_function()

    mean_rates = np.asarray(rates([1, 0, 0, 0, 0], [0, 0, 0, 1, 0], 1e-3)).ravel()

    assert mean_rates[3] > 0
    assert abs(mean_rates[0]) < 1e-12
    assert abs(mean_rates[4]) < 1e-12


def test_sundman_time_scale_reduces_to_local_orbital_time_scale() -> None:
    ephemeris = CircularEphemeris()
    bodies = tuple(ephemeris.get_body(key) for key in ("sun", "earth", "mars"))
    splines = build_ephemeris_splines(ephemeris, bodies, 0.0, 86400.0 * 10)
    dynamics, clearance = nbody_functions(bodies, splines, 1e12)
    earth_position = np.asarray(ephemeris.state_at_et(0.0, "earth")["position_km"])
    offset = np.array([50000.0, 0, 0])

    _, time_scale = dynamics(earth_position + offset, np.zeros(3), 1000, 0.0, np.zeros(3))
    distances = np.asarray(clearance(earth_position + offset, 0.0)).ravel()

    assert float(time_scale) == pytest.approx(math.sqrt(50000.0**3 / MU), rel=2e-3)
    assert distances[1] == pytest.approx(50000.0, rel=1e-9)


def test_switch_radius_uses_thrust_to_gravity_ratio_and_soi_cap() -> None:
    acceleration = 0.5 / 500 / 1000
    assert switch_radius(MU, acceleration, 0.01, 1e9) == pytest.approx(
        math.sqrt(0.01 * MU / acceleration)
    )
    assert switch_radius(MU, acceleration, 0.01, 1e5) == pytest.approx(1e4)


def test_interplanetary_requests_are_limited_to_low_thrust() -> None:
    data = build_request().model_dump()
    data["propulsion"] = {
        "kind": "constant",
        "thrust_newtons": 500.0,
        "specific_impulse_seconds": 300,
    }

    with pytest.raises(ValueError, match="low-thrust engines only"):
        TransferOptimizationRequest.model_validate(data)

    data["arrival_body"] = "earth"
    assert TransferOptimizationRequest.model_validate(data).arrival_body == "earth"


def test_long_way_lambert_is_prograde_and_reaches_target() -> None:
    mu = SUN_MU
    start = np.array([1.496e8, 0.0, 0.0])
    angle = 3.6
    end = 1.5 * 1.496e8 * np.array([math.cos(angle), math.sin(angle), 0.0])
    duration = 400 * 86400.0

    arc = solve_lambert_zero_revolution(start, end, duration, mu, long_way=True)
    reached = propagate_two_body(start, arc.departure_velocity_km_s, np.array([duration]), mu)

    assert np.cross(start, arc.departure_velocity_km_s)[2] > 0
    assert np.linalg.norm(reached[0, :3] - end) < 1.0


def test_lambert_bridge_matches_end_states_and_is_ballistic_between_blends() -> None:
    mu = SUN_MU
    duration = 300 * 86400.0
    start_position = np.array([1.496e8, 0.0, 0.0])
    start_velocity = np.array([0.0, 29.78, 0.0])
    end_position = 1.524 * 1.496e8 * np.array([-1.0, 0.2, 0.0])
    end_velocity = 24.1 * np.array([-0.2, -1.0, 0.0]) / math.hypot(0.2, 1.0)

    bridge = _lambert_bridge(
        start_position, start_velocity, end_position, end_velocity, duration, mu
    )
    first = bridge(0.0)
    last = bridge(duration)
    middle = bridge(0.5 * duration)

    np.testing.assert_allclose(first[0], start_position, atol=1e-3)
    np.testing.assert_allclose(first[1], start_velocity, atol=1e-9)
    np.testing.assert_allclose(last[0], end_position, atol=1e-3)
    np.testing.assert_allclose(last[1], end_velocity, atol=1e-9)
    assert np.linalg.norm(middle[2]) < 1e-12
    assert np.linalg.norm(first[2]) < 1e-12
