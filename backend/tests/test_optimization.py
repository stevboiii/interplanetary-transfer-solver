import math

import numpy as np
import pytest

from app.ephemeris import Body
from app.optimization import TransferOptimizer
from app.orbits import OrbitService
from app.schemas import TransferOptimizationRequest


class StaticEphemeris:
    def __init__(self) -> None:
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
        if body_key.lower() != "earth":
            raise KeyError(f"Unsupported body: {body_key}")
        return self.earth

    def validate_et(self, _: float, body_key: str) -> Body:
        return self.get_body(body_key)

    def state_at(self, utc: str, body_key: str) -> dict[str, object]:
        return self.state_at_et(self.utc_to_et(utc), body_key)

    def state_at_et(self, et: float, body_key: str) -> dict[str, object]:
        body = self.get_body(body_key)
        return {
            "body": body.key,
            "et_seconds": et,
            "position_km": [0.0, 0.0, 0.0],
            "velocity_km_s": [0.0, 0.0, 0.0],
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
            "max_iterations": 500,
        }
    )


def test_optimizer_converges_with_multiple_initial_guesses() -> None:
    ephemeris = StaticEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))

    result = optimizer.optimize(build_request(initial_guess_count=2))

    assert result["status"] == "optimized"
    assert result["solver"]["converged"] is True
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
        "continuous_duty_cycle_relaxation"
    )


def test_optimizer_target_position_matches_selected_orbit_phase() -> None:
    ephemeris = StaticEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))

    result = optimizer.optimize(build_request())

    assert result["status"] == "optimized"
    final_position = np.asarray(result["trajectory"][-1]["position_km"])
    radius = ephemeris.earth.reference_radius_km + 1000
    assert np.linalg.norm(final_position) == pytest.approx(radius, abs=1e-3)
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
