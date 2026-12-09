from datetime import date
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.schemas import PorkchopGridBatchRequest, TransferOptimizationRequest
from app.optimization_grid import GRID_POINT_COUNT, GRID_SIZE, PorkchopGridService
from app.main import app, porkchop_grid


def build_mission() -> TransferOptimizationRequest:
    return TransferOptimizationRequest.model_validate(
        {
            "departure_utc": "2031-01-01T00:00:00Z",
            "arrival_utc": "2031-01-02T00:00:00Z",
            "departure_body": "earth",
            "arrival_body": "mars",
            "departure_orbit": {
                "altitude_km": 700,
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
            "dry_mass_kg": 500,
            "propulsion": {
                "kind": "constant",
                "thrust_newtons": 0.5,
                "specific_impulse_seconds": 3000,
            },
            "force_bodies": ["sun", "earth", "mars"],
            "mesh_elements": 4,
        }
    )


def build_grid_request(
    batch_offset: int = 0,
    batch_size: int = 2,
) -> PorkchopGridBatchRequest:
    return PorkchopGridBatchRequest(
        mission=build_mission(),
        departure_window_start=date(2031, 1, 1),
        departure_window_end=date(2031, 1, 8),
        arrival_window_start=date(2031, 1, 1),
        arrival_window_end=date(2031, 1, 8),
        batch_offset=batch_offset,
        batch_size=batch_size,
    )


class FakeEphemeris:
    def get_body(self, body_key: str) -> str:
        if body_key not in {"sun", "earth", "mars"}:
            raise KeyError(f"Unsupported body: {body_key}")
        return body_key


class FakeOptimizer:
    def __init__(self) -> None:
        self.ephemeris = FakeEphemeris()
        self.optimization_requests: list[TransferOptimizationRequest] = []
        self.result: dict[str, Any] = {
            "status": "optimized",
            "optimization_status": "converged",
            "metrics": {
                "final_mass_kg": 990,
                "propellant_consumed_kg": 10,
            },
            "solver": {"converged": True},
        }

    def optimize(self, request: TransferOptimizationRequest) -> dict[str, Any]:
        self.optimization_requests.append(request)
        return self.result


class FakeVerifier:
    def __init__(self, status: str = "verified") -> None:
        self.status = status
        self.preflight_calls = 0

    def ensure_tudat_available(self) -> None:
        self.preflight_calls += 1

    def verify(self, _: Any) -> dict[str, Any]:
        return {
            "verification_status": self.status,
            "checks": {"trajectory_position": {"passed": self.status == "verified"}},
        }


def test_grid_batches_return_per_point_status_and_verified_metrics() -> None:
    assert GRID_SIZE == 5
    assert GRID_POINT_COUNT == 25

    optimizer = FakeOptimizer()
    verifier = FakeVerifier()
    service = PorkchopGridService(optimizer, verifier)

    batch = service.run_batch(build_grid_request())

    assert batch["grid_size"] == GRID_SIZE
    assert batch["total_points"] == GRID_POINT_COUNT
    assert batch["next_offset"] == 2
    assert [point["status"] for point in batch["points"]] == [
        "infeasible",
        "verified",
    ]
    assert [
        (point["departure_index"], point["arrival_index"])
        for point in batch["points"]
    ] == [(0, 0), (0, 1)]
    assert len(optimizer.optimization_requests) == 1
    assert "propellant_consumed_kg" not in batch["points"][0]
    assert batch["points"][1]["propellant_consumed_kg"] == 10
    assert batch["points"][1]["verification_status"] == "verified"
    assert batch["points"][1]["optimization_result"] == optimizer.result
    assert optimizer.optimization_requests[0].departure_utc == (
        "2031-01-01T00:00:00Z"
    )
    assert optimizer.optimization_requests[0].arrival_utc == (
        "2031-01-02T18:00:00Z"
    )
    assert verifier.preflight_calls == 1


def test_grid_batch_crosses_row_and_finishes_at_grid_boundary() -> None:
    optimizer = FakeOptimizer()
    verifier = FakeVerifier()
    service = PorkchopGridService(optimizer, verifier)

    batch = service.run_batch(build_grid_request(batch_offset=4, batch_size=3))

    assert [point["flat_index"] for point in batch["points"]] == [4, 5, 6]
    assert [
        (point["departure_index"], point["arrival_index"])
        for point in batch["points"]
    ] == [(0, 4), (1, 0), (1, 1)]
    assert batch["next_offset"] == 7
    assert batch["complete"] is False

    final_batch = service.run_batch(
        build_grid_request(batch_offset=GRID_POINT_COUNT - 1, batch_size=5)
    )
    assert [point["flat_index"] for point in final_batch["points"]] == [
        GRID_POINT_COUNT - 1
    ]
    assert final_batch["next_offset"] == GRID_POINT_COUNT
    assert final_batch["complete"] is True


def test_unverified_grid_results_keep_propellant_but_are_not_feasible() -> None:
    optimizer = FakeOptimizer()
    verifier = FakeVerifier(status="failed")
    service = PorkchopGridService(optimizer, verifier)

    batch = service.run_batch(build_grid_request(batch_offset=1, batch_size=1))
    point = batch["points"][0]

    assert point["status"] == "unverified"
    assert point["feasible"] is False
    assert point["verification_status"] == "failed"
    assert point["reason"] == (
        "Converged, but independent verification failed: trajectory_position"
    )
    assert point["propellant_consumed_kg"] == 10
    assert "warm_start_data" not in point["optimization_result"]
    assert point["verification_result"]["verification_status"] == "failed"


def test_failed_grid_point_preserves_ipopt_termination_status() -> None:
    optimizer = FakeOptimizer()
    optimizer.result = {
        "status": "failed",
        "optimization_status": "failed",
        "solver": {
            "name": "IPOPT",
            "termination_status": "Search_Direction_Becomes_Too_Small",
            "converged": False,
            "iterations": 250,
            "final_iteration": {
                "inf_pr": 0.25,
                "inf_du": 1.5,
                "objective": -0.75,
                "lg(mu)": -2.0,
                "alpha_pr": 0.5,
                "alpha_du": 1.0,
            },
            "initial_guess_diagnostics": {
                "maximum_position_defect_km": 123.0,
                "dry_mass_violation_kg": 0.0,
            },
        },
    }
    service = PorkchopGridService(optimizer, FakeVerifier())

    batch = service.run_batch(build_grid_request(batch_offset=1, batch_size=1))

    assert batch["points"][0]["solver_diagnostics"]["termination_status"] == (
        "Search_Direction_Becomes_Too_Small"
    )
    assert batch["points"][0]["solver_diagnostics"]["final_iteration"] == (
        optimizer.result["solver"]["final_iteration"]
    )
    assert batch["points"][0]["solver_diagnostics"][
        "initial_guess_diagnostics"
    ] == optimizer.result["solver"]["initial_guess_diagnostics"]


def test_grid_request_requires_increasing_windows() -> None:
    data = build_grid_request().model_dump()
    data["arrival_window_end"] = date(2031, 1, 1)

    with pytest.raises(ValueError, match="Arrival window end must be after its start"):
        PorkchopGridBatchRequest.model_validate(data)


def test_grid_batch_offset_cannot_exceed_25_point_grid() -> None:
    data = build_grid_request().model_dump()
    data["batch_offset"] = GRID_POINT_COUNT

    with pytest.raises(ValueError):
        PorkchopGridBatchRequest.model_validate(data)


def test_grid_endpoint_returns_503_when_tudat_preflight_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_tudat(_: PorkchopGridBatchRequest) -> dict[str, Any]:
        raise ImportError("TudatPy is required for independent verification.")

    monkeypatch.setattr(porkchop_grid, "run_batch", missing_tudat)
    payload = build_grid_request(batch_offset=1, batch_size=1).model_dump(mode="json")

    with TestClient(app) as client:
        response = client.post("/optimization/grid/batch", json=payload)

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "TudatPy is required for independent verification."
    )


def test_local_infeasibility_is_reported_as_failed_not_infeasible() -> None:
    optimizer = FakeOptimizer()
    optimizer.result = {
        "status": "failed",
        "optimization_status": "failed",
        "reason": "The minimum-thrust stage stopped (Infeasible_Problem_Detected).",
        "solver": {"termination_status": "Infeasible_Problem_Detected"},
    }
    service = PorkchopGridService(optimizer, FakeVerifier())

    point = service.run_batch(build_grid_request(batch_offset=1, batch_size=1))["points"][0]

    assert point["status"] == "failed"
    assert "not ruled out" in point["reason"]
    assert "minimum-thrust stage" in point["reason"]


def test_verified_point_hides_warm_start_data_but_seeds_the_next_point() -> None:
    optimizer = FakeOptimizer()
    optimizer.result = {
        **optimizer.result,
        "trajectory": [],
        "control_history": [],
        "warm_start_data": {"nbody": {}},
    }
    service = PorkchopGridService(optimizer, FakeVerifier())

    point = service.run_batch(build_grid_request(batch_offset=1, batch_size=1))["points"][0]

    assert point["status"] == "verified"
    assert "warm_start_data" not in point["optimization_result"]
    assert service.last_warm_start == {
        "trajectory": [], "control_history": [], "warm_start_data": {"nbody": {}},
    }
