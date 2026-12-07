import math

import casadi as ca
import numpy as np
import pytest

from app.ephemeris import Body
from app.optimization import TransferOptimizer
from app.orbits import OrbitService
from app.propulsion import STANDARD_GRAVITY_M_S2
from app.schemas import TransferOptimizationRequest
from app.screening import ScreeningResult


SUN = Body("sun", "Sun", 10, 10, 132712440041.27942, 696340.0)
EARTH = Body("earth", "Earth", 399, 399, 398600.435436, 6378.1366)
MARS = Body("mars", "Mars", 499, 4, 42828.375816, 3389.5)


class CircularEphemeris:
    def __init__(self) -> None:
        self.bodies = {body.key: body for body in (SUN, EARTH, MARS)}
        self.orbits = {
            "earth": (149597870.7, 0.0),
            "mars": (227939200.0, 0.7),
        }

    def utc_to_et(self, utc: str) -> float:
        return float(utc)

    def get_body(self, body_key: str) -> Body:
        return self.bodies[body_key.lower()]

    def validate_et(self, _: float, body_key: str) -> Body:
        return self.get_body(body_key)

    def state_at(self, utc: str, body_key: str) -> dict[str, object]:
        return self.state_at_et(self.utc_to_et(utc), body_key)

    def state_at_et(self, et: float, body_key: str) -> dict[str, object]:
        body = self.get_body(body_key)
        if body_key == "sun":
            position = np.zeros(3)
            velocity = np.zeros(3)
        else:
            radius, phase_at_epoch = self.orbits[body_key]
            mean_motion = math.sqrt(SUN.gravitational_parameter_km3_s2 / radius**3)
            phase = phase_at_epoch + mean_motion * et
            position = np.array(
                [radius * math.cos(phase), radius * math.sin(phase), 0.0]
            )
            velocity = mean_motion * np.array(
                [-radius * math.sin(phase), radius * math.cos(phase), 0.0]
            )
        return {
            "body": body.key,
            "et_seconds": et,
            "position_km": position.tolist(),
            "velocity_km_s": velocity.tolist(),
        }


def build_request() -> TransferOptimizationRequest:
    return TransferOptimizationRequest.model_validate(
        {
            "departure_utc": "0",
            "arrival_utc": "10000000",
            "departure_body": "earth",
            "arrival_body": "mars",
            "departure_orbit": {
                "altitude_km": 300,
                "eccentricity": 0,
                "inclination_deg": 0,
                "raan_deg": 0,
                "argument_of_periapsis_deg": 0,
                "true_anomaly_deg": 0,
            },
            "target_orbit": {
                "altitude_km": 500,
                "eccentricity": 0,
                "inclination_deg": 0,
                "raan_deg": 0,
                "argument_of_periapsis_deg": 0,
            },
            "initial_mass_kg": 1000,
            "dry_mass_kg": 900,
            "propulsion": {
                "kind": "constant",
                "thrust_newtons": 0.5,
                "specific_impulse_seconds": 3000,
            },
            "force_bodies": ["sun", "earth", "mars"],
            "mesh_elements": 12,
        }
    )


def test_lambert_initial_guess_matches_orbit_boundaries_and_mass_history() -> None:
    ephemeris = CircularEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
    request = build_request()
    transfer = optimizer.prepare_transfer(request)
    target_semimajor_axis = MARS.reference_radius_km + request.target_orbit.altitude_km
    roots = [0.0, *ca.collocation_points(3, "radau")]

    seed = optimizer._build_lambert_collocation_seed(
        request,
        transfer,
        target_semimajor_axis,
        request.mesh_elements,
        roots,
    )

    np.testing.assert_allclose(
        seed.states_by_time[0.0][:6],
        transfer.departure_state[:6],
        atol=1e-7,
    )
    expected_terminal = optimizer.target_state_numeric(
        transfer,
        target_semimajor_axis,
        seed.arrival_phase,
    )
    np.testing.assert_allclose(
        seed.states_by_time[1.0][:6],
        expected_terminal,
        atol=1e-7,
    )
    assert 0.0 <= seed.arrival_phase < 2.0 * math.pi
    assert seed.activities[0] > 0
    assert seed.activities[-1] > 0
    assert 0.0 in seed.activities
    assert all(0.0 <= activity <= 1.0 for activity in seed.activities)
    assert all(
        np.linalg.norm(direction) == pytest.approx(1.0)
        for direction in seed.directions
    )
    mass_history = [
        seed.states_by_time[time_value][6]
        for time_value in sorted(seed.states_by_time)
    ]
    assert mass_history[0] == request.initial_mass_kg
    assert all(
        current <= previous
        for previous, current in zip(mass_history, mass_history[1:])
    )
    assert min(mass_history) >= request.dry_mass_kg


def test_variable_engine_seed_integrates_coupled_thrust_and_isp() -> None:
    ephemeris = CircularEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
    request_data = build_request().model_dump()
    request_data["propulsion"] = {
        "kind": "variable",
        "performance_points": [
            {"thrust_newtons": 0.1, "specific_impulse_seconds": 2000},
            {"thrust_newtons": 0.5, "specific_impulse_seconds": 4000},
        ],
    }
    request = TransferOptimizationRequest.model_validate(request_data)
    transfer = optimizer.prepare_transfer(request)
    target_semimajor_axis = MARS.reference_radius_km + request.target_orbit.altitude_km
    roots = [0.0, *ca.collocation_points(3, "radau")]

    seed = optimizer._build_lambert_collocation_seed(
        request,
        transfer,
        target_semimajor_axis,
        request.mesh_elements,
        roots,
    )

    assert seed.commands == (1.0,) * request.mesh_elements
    expected_mass = request.initial_mass_kg - sum(seed.activities) * (
        0.5
        / (4000 * STANDARD_GRAVITY_M_S2)
        * (transfer.end_et - transfer.start_et)
        / request.mesh_elements
    )
    assert seed.states_by_time[1.0][6] == pytest.approx(expected_mass)


def test_optimizer_screens_out_underpowered_interplanetary_transfer() -> None:
    ephemeris = CircularEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
    request = build_request().model_copy(
        update={"mesh_elements": 4, "max_iterations": 100}
    )

    result = optimizer.optimize(request)

    assert result["status"] == "infeasible"
    assert result["optimization_status"] == "screened"
    assert result["solver"]["termination_status"] == "not_run"
    assert result["metrics"] is None
    assert "propellant-limited delta-v" in result["reason"]
    assert result["screening"]["estimated_delta_v_km_s"] > (
        result["screening"]["available_delta_v_km_s"]
    )


def test_optimizer_reports_lambert_seed_for_interplanetary_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ephemeris = CircularEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
    monkeypatch.setattr(
        optimizer,
        "screen",
        lambda request, transfer: ScreeningResult(True, None, {"applied": False}),
    )
    request = build_request().model_copy(
        update={"mesh_elements": 4, "max_iterations": 100}
    )

    result = optimizer.optimize(request)

    assert result["optimizer"]["initial_guess_method"] == (
        "lambert_nbody_finite_thrust"
    )
    assert result["initial_guess_attempts"][0]["initial_guess_method"] == (
        "lambert_nbody_finite_thrust"
    )
    diagnostics = result["solver"]["initial_guess_diagnostics"]
    assert diagnostics["method"] == "lambert_nbody_finite_thrust"
    assert diagnostics["maximum_position_defect_km"] >= 0
    assert diagnostics["maximum_velocity_defect_km_s"] >= 0
    assert diagnostics["maximum_mass_defect_kg"] >= 0
    assert diagnostics["initial_position_residual_km"] == pytest.approx(0)
    assert diagnostics["initial_velocity_residual_km_s"] == pytest.approx(0)
    assert diagnostics["maximum_thrust_bound_violation_newtons"] == 0
    assert diagnostics["dry_mass_violation_kg"] == 0
    defects = result["solver"]["final_defect_diagnostics"]
    assert defects["available"] is True
    assert set(defects["worst_by_quantity"]) == {"position", "velocity", "mass"}
    scaling = result["optimizer"]["scaling"]
    assert scaling["length_scale_km"] == pytest.approx(149597870.7)
    assert scaling["time_scale_seconds"] == pytest.approx(
        math.sqrt(149597870.7**3 / SUN.gravitational_parameter_km3_s2)
    )
    assert scaling["mass_scale_kg"] == 1000
    target_radius = MARS.reference_radius_km + 500
    assert scaling["terminal_constraint_units"] == {
        "position_km": pytest.approx(target_radius),
        "velocity_km_s": pytest.approx(
            math.sqrt(MARS.gravitational_parameter_km3_s2 / target_radius)
        ),
    }


def test_final_ipopt_iteration_diagnostics_use_last_iteration_and_log_mu() -> None:
    diagnostics = TransferOptimizer._final_iteration_diagnostics(
        {
            "iterations": {
                "inf_pr": [3.0, 0.02],
                "inf_du": [4.0, 0.03],
                "obj": [-0.8, -0.9],
                "mu": [0.1, 0.01],
                "alpha_pr": [0.5, 0.75],
                "alpha_du": [0.6, 0.8],
            }
        }
    )

    assert diagnostics == {
        "inf_pr": 0.02,
        "inf_du": 0.03,
        "objective": -0.9,
        "lg(mu)": pytest.approx(-2.0),
        "alpha_pr": 0.75,
        "alpha_du": 0.8,
    }


def test_optimizer_request_defaults_to_5000_iterations() -> None:
    assert build_request().max_iterations == 5000
