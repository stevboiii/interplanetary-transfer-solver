from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.ephemeris import Body
from app.optimization import PreparedTransfer, TransferOptimizer
from app.orbits import OrbitService
from app.schemas import (
    TransferOptimizationRequest,
    TrajectoryVerificationRequest,
)
from app.verification import TrajectoryVerifier


BACKEND_ROOT = Path(__file__).resolve().parents[1]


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
        self.kernel_directory = Path(".")

    def utc_to_et(self, utc: str) -> float:
        return float(utc)

    def get_body(self, body_key: str) -> Body:
        if body_key.lower() != "earth":
            raise KeyError(f"Unsupported body: {body_key}")
        return self.earth

    def validate_et(self, _: float, body_key: str) -> Body:
        return self.get_body(body_key)

    def state_at(self, utc: str, body_key: str) -> dict[str, object]:
        return self.state_at_et(float(utc), body_key)

    def state_at_et(self, et: float, body_key: str) -> dict[str, object]:
        body = self.get_body(body_key)
        return {
            "body": body.key,
            "et_seconds": et,
            "position_km": [0.0, 0.0, 0.0],
            "velocity_km_s": [0.0, 0.0, 0.0],
        }


def build_request() -> TransferOptimizationRequest:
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
        }
    )


def install_fake_propagation(
    monkeypatch: pytest.MonkeyPatch,
    trajectory: list[dict[str, object]],
) -> None:
    unique_samples: dict[float, dict[str, object]] = {}
    for sample in trajectory:
        unique_samples.setdefault(float(sample["elapsed_seconds"]), sample)
    elapsed = np.asarray(sorted(unique_samples), dtype=float)
    states = np.asarray(
        [
            [
                *unique_samples[time]["position_km"],
                *unique_samples[time]["velocity_km_s"],
            ]
            for time in elapsed
        ],
        dtype=float,
    )
    states[:, :6] *= 1000.0

    def fake_propagation(
        self: TrajectoryVerifier,
        transfer: PreparedTransfer,
        controls: list[dict[str, Any]],
        segment_ends: np.ndarray,
        mass_at: Callable[[float], float],
        step_seconds: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert isinstance(self, TrajectoryVerifier)
        assert len(controls) == len(segment_ends)
        assert segment_ends[-1] == pytest.approx(
            transfer.end_et - transfer.start_et
        )
        assert mass_at(elapsed[-1]) > 0
        assert step_seconds > 0
        return elapsed, states

    monkeypatch.setattr(
        TrajectoryVerifier,
        "_propagate_with_tudat",
        fake_propagation,
    )


def test_verification_reports_passed_independent_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ephemeris = StaticEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
    optimization_request = build_request()
    result = optimizer.optimize(optimization_request)
    install_fake_propagation(monkeypatch, result["trajectory"])
    verifier = TrajectoryVerifier(ephemeris, optimizer)

    verification = verifier.verify(
        TrajectoryVerificationRequest(
            optimization_request=optimization_request,
            optimization_result=result,
        )
    )

    assert verification["status"] == "verified"
    assert verification["optimization_status"] == "converged"
    assert verification["verification_status"] == "verified"
    assert all(check["passed"] for check in verification["checks"].values())


def test_verification_rejects_non_finite_tolerances() -> None:
    with pytest.raises(ValueError, match="Verification settings must be finite"):
        TrajectoryVerificationRequest(
            optimization_request=build_request(),
            optimization_result={},
            trajectory_position_tolerance_m=float("inf"),
        )


def test_verification_marks_unsuccessful_optimization_not_eligible() -> None:
    ephemeris = StaticEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))

    verification = TrajectoryVerifier(ephemeris, optimizer).verify(
        TrajectoryVerificationRequest(
            optimization_request=build_request(),
            optimization_result={
                "status": "infeasible",
                "optimization_status": "infeasible",
            },
        )
    )

    assert verification["optimization_status"] == "infeasible"
    assert verification["verification_status"] == "not_eligible"


def test_verification_flags_trajectory_state_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ephemeris = StaticEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
    optimization_request = build_request()
    result = optimizer.optimize(optimization_request)
    install_fake_propagation(monkeypatch, result["trajectory"])
    result["trajectory"][2]["position_km"][0] += 100
    verifier = TrajectoryVerifier(ephemeris, optimizer)

    verification = verifier.verify(
        TrajectoryVerificationRequest(
            optimization_request=optimization_request,
            optimization_result=result,
        )
    )

    assert verification["status"] == "verification_failed"
    assert verification["verification_status"] == "failed"
    assert verification["checks"]["trajectory_position"]["passed"] is False


def test_tudat_verification_uses_live_ephemeris_when_available() -> None:
    pytest.importorskip("tudatpy")
    from app.ephemeris import EphemerisService

    ephemeris = EphemerisService(BACKEND_ROOT / "kernels")
    ephemeris.load()
    try:
        request_data = build_request().model_dump()
        request_data.update(
            {
                "departure_utc": "2024-01-01T00:00:00Z",
                "arrival_utc": "2024-01-01T00:05:00Z",
                "force_bodies": ["sun", "earth"],
            }
        )
        optimization_request = TransferOptimizationRequest.model_validate(
            request_data
        )
        optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
        result = optimizer.optimize(optimization_request)
        verification = TrajectoryVerifier(ephemeris, optimizer).verify(
            TrajectoryVerificationRequest(
                optimization_request=optimization_request,
                optimization_result=result,
            )
        )

        assert verification["status"] == "verified"
        assert verification["optimization_status"] == "converged"
        assert ephemeris.state_at_et(
            ephemeris.utc_to_et("2024-01-01T00:05:00Z"),
            "earth",
        )
    finally:
        ephemeris.unload()
