import math

import numpy as np
import pytest

from app.ephemeris import Body
from app.optimization import ASTRONOMICAL_UNIT_KM, TransferOptimizer
from app.orbits import OrbitService
from app.schemas import TransferOptimizationRequest


class StaticEphemeris:
    def __init__(self) -> None:
        self.sun = Body(
            "sun",
            "Sun",
            10,
            10,
            132712440041.27942,
            696340.0,
        )
        self.earth_orbital_speed = math.sqrt(
            self.sun.gravitational_parameter_km3_s2 / ASTRONOMICAL_UNIT_KM
        )
        self.earth = Body(
            "earth",
            "Earth",
            399,
            399,
            398600.435436,
            6378.1366,
        )

    def utc_to_et(self, utc: str) -> float:
        return float(utc)

    def get_body(self, body_key: str) -> Body:
        if body_key.lower() == "sun":
            return self.sun
        if body_key.lower() != "earth":
            raise KeyError(f"Unsupported body: {body_key}")
        return self.earth

    def validate_et(self, _: float, body_key: str) -> Body:
        return self.get_body(body_key)

    def state_at(self, utc: str, body_key: str) -> dict[str, object]:
        return self.state_at_et(self.utc_to_et(utc), body_key)

    def state_at_et(self, et: float, body_key: str) -> dict[str, object]:
        body = self.get_body(body_key)
        if body.key == "sun":
            position = [0.0, 0.0, 0.0]
            velocity = [0.0, 0.0, 0.0]
        else:
            position = [
                ASTRONOMICAL_UNIT_KM,
                self.earth_orbital_speed * et,
                0.0,
            ]
            velocity = [0.0, self.earth_orbital_speed, 0.0]
        return {
            "body": body.key,
            "et_seconds": et,
            "position_km": position,
            "velocity_km_s": velocity,
        }


def build_request(initial_guess_count: int = 1) -> TransferOptimizationRequest:
    return TransferOptimizationRequest.model_validate(
        {
            "departure_utc": "0",
            "arrival_utc": "300",
            "departure_body": "earth",
            "arrival_body": "earth",
            "departure_orbit": {
                "altitude_km": 1000,
                "eccentricity": 0,
                "inclination_deg": 0,
                "raan_deg": 0,
                "argument_of_periapsis_deg": 0,
                "true_anomaly_deg": 0,
            },
            "target_orbit": {
                "altitude_km": 1000,
                "eccentricity": 0,
                "inclination_deg": 0,
                "raan_deg": 0,
                "argument_of_periapsis_deg": 0,
            },
            "initial_mass_kg": 1000,
            "dry_mass_kg": 900,
            "propulsion": {
                "kind": "constant",
                "thrust_newtons": 0.1,
                "specific_impulse_seconds": 3000,
            },
            "force_bodies": ["earth"],
            "mesh_elements": 4,
            "initial_guess_count": initial_guess_count,
            "max_iterations": 2000,
        }
    )


def test_optimizer_converges_with_multiple_initial_guesses() -> None:
    ephemeris = StaticEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))

    result = optimizer.optimize(build_request(initial_guess_count=2))

    assert result["status"] == "optimized"
    assert result["solver"]["converged"] is True
    assert result["solver"]["final_iteration"]["inf_pr"] is not None
    assert result["solver"]["final_iteration"]["inf_du"] is not None
    assert result["solver"]["final_iteration"]["objective"] is not None
    assert result["solver"]["final_iteration"]["lg(mu)"] is not None
    assert result["solver"]["final_iteration"]["alpha_pr"] is not None
    assert result["solver"]["final_iteration"]["alpha_du"] is not None
    assert result["feasibility"]["passed"] is True
    assert len(result["initial_guess_attempts"]) == 2
    assert result["verification_status"] == "not_performed"
    assert result["metrics"]["initial_mass_kg"] == 1000
    assert result["metrics"]["final_mass_kg"] >= 900
    assert result["initial_guess_attempts"][0]["initial_guess_method"] == (
        "linear_fallback"
    )
    assert "same-body" in result["initial_guess_attempts"][0][
        "initial_guess_fallback_reason"
    ]
    assert result["trajectory"][-1]["elapsed_seconds"] == 300
    assert result["optimizer"]["method"] == "direct collocation"
    assert result["optimizer"]["engine_control_model"] == (
        "thrust_vector_with_throttle_slack"
    )


def test_optimizer_target_position_matches_selected_orbit_phase() -> None:
    ephemeris = StaticEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))

    result = optimizer.optimize(build_request())

    assert result["status"] == "optimized"
    departure_state = optimizer.prepare_transfer(build_request()).departure_state
    np.testing.assert_allclose(
        result["trajectory"][0]["position_km"],
        departure_state[:3],
        atol=1e-3,
    )
    np.testing.assert_allclose(
        result["trajectory"][0]["velocity_km_s"],
        departure_state[3:6],
        atol=1e-6,
    )
    final_position = np.asarray(result["trajectory"][-1]["position_km"])
    radius = ephemeris.earth.reference_radius_km + 1000
    earth_position = np.asarray(
        ephemeris.state_at_et(300, "earth")["position_km"],
    )
    assert np.linalg.norm(final_position - earth_position) == pytest.approx(
        radius,
        abs=1e-3,
    )
    assert 0 <= result["arrival_phase"]["true_anomaly_deg"] < 360
    assert math.isfinite(result["minimum_distance"]["minimum_distance_km"])
    assert result["minimum_distance"]["minimum_distance_km"] >= (
        1.1 * ephemeris.earth.reference_radius_km
    )


def test_optimizer_uses_coupled_variable_engine_performance_curve() -> None:
    ephemeris = StaticEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
    request_data = build_request().model_dump()
    request_data["propulsion"] = {
        "kind": "variable",
        "performance_points": [
            {"thrust_newtons": 0.1, "specific_impulse_seconds": 2000},
            {"thrust_newtons": 0.2, "specific_impulse_seconds": 4000},
        ],
    }
    request = TransferOptimizationRequest.model_validate(request_data)

    result = optimizer.optimize(request)

    assert result["status"] == "optimized"
    assert result["propulsion"]["kind"] == "variable"
    assert all(
        0 <= sample["operating_command"] <= 1
        for sample in result["trajectory"]
    )


def test_optimization_requires_departure_true_anomaly() -> None:
    request_data = build_request().model_dump()
    request_data["departure_orbit"]["true_anomaly_deg"] = None

    with pytest.raises(ValueError, match="requires an initial true anomaly"):
        TransferOptimizationRequest.model_validate(request_data)
