import os
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.grid_worker import solve_grid_point
from test_optimization_grid import build_grid_request


# Worker stand-ins. They run in a spawned process, so they must be importable
# module-level functions with the signature of app.grid_worker.run_grid_point.
def completing_worker(request_data: dict[str, Any], offset: int, warm_start: Any, events: Any) -> None:
    point = {"flat_index": offset, "pid": os.getpid(), "warm_start": warm_start}
    events.put(("batch", [point], offset + 1, {"from": offset}))


def slow_worker(request_data: dict[str, Any], offset: int, warm_start: Any, events: Any) -> None:
    time.sleep(2.0)
    events.put(("batch", [{"flat_index": offset}], offset + 1, None))


def crashing_worker(request_data: dict[str, Any], offset: int, warm_start: Any, events: Any) -> None:
    os._exit(3)


def failing_worker(request_data: dict[str, Any], offset: int, warm_start: Any, events: Any) -> None:
    events.put(("failed", "TudatPy is required for independent verification."))


def wait_for_job(client: TestClient, job_id: str) -> dict[str, Any]:
    deadline = time.time() + 120.0
    while time.time() < deadline:
        job = client.get(f"/optimization/grid/jobs/{job_id}").json()
        if job["status"] != "running":
            return job
        time.sleep(0.1)
    raise AssertionError("grid job did not finish")


def start_job(client: TestClient, offset: int = 23) -> str:
    payload = build_grid_request(batch_offset=offset, batch_size=1).model_dump(mode="json")
    response = client.post("/optimization/grid/jobs", json=payload)
    assert response.status_code == 202
    return response.json()["job_id"]


def test_each_grid_point_runs_in_a_fresh_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "grid_worker_target", completing_worker)
    with TestClient(main.app) as client:
        job = wait_for_job(client, start_job(client))
    assert job["status"] == "complete"
    assert job["next_offset"] == 25
    first, second = job["points"]
    assert [first["flat_index"], second["flat_index"]] == [23, 24]
    assert len({first["pid"], second["pid"], os.getpid()}) == 3
    # The warm start returned by one point is handed to the next.
    assert first["warm_start"] is None
    assert second["warm_start"] == {"from": 23}


def test_grid_job_stops_after_the_current_point(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "grid_worker_target", slow_worker)
    with TestClient(main.app) as client:
        job_id = start_job(client, offset=20)
        # The web server stays responsive while a worker is busy.
        assert client.get("/health").status_code == 200
        assert client.post(f"/optimization/grid/jobs/{job_id}/stop").status_code == 200
        job = wait_for_job(client, job_id)
    assert job["status"] == "stopped"
    assert [point["flat_index"] for point in job["points"]] == [20]


def test_crashed_point_is_reported_and_the_job_continues(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "grid_worker_target", crashing_worker)
    with TestClient(main.app) as client:
        job = wait_for_job(client, start_job(client))
    assert job["status"] == "complete"
    assert [point["flat_index"] for point in job["points"]] == [23, 24]
    for point in job["points"]:
        assert point["status"] == "failed"
        assert point["optimization_status"] == "worker_crashed"
        assert "exit code 3" in point["reason"]
        assert point["departure_utc"] and point["arrival_utc"]


def test_worker_failure_message_fails_the_job(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "grid_worker_target", failing_worker)
    with TestClient(main.app) as client:
        job = wait_for_job(client, start_job(client))
    assert job["status"] == "failed"
    assert "TudatPy" in job["error"]
    assert job["points"] == []


class FakeGrid:
    def __init__(self) -> None:
        self.last_warm_start: dict[str, Any] | None = None
        self.calls: list[tuple[int, int, Any]] = []

    def run_batch(self, request: Any, warm_start: Any = None) -> dict[str, Any]:
        self.calls.append((request.batch_offset, request.batch_size, warm_start))
        self.last_warm_start = {"from": request.batch_offset}
        return {"points": [{"flat_index": request.batch_offset}], "next_offset": request.batch_offset + 1}


def test_solve_grid_point_runs_one_point_with_its_warm_start() -> None:
    grid = FakeGrid()
    message = solve_grid_point(grid, build_grid_request(batch_offset=0, batch_size=3), 7, {"from": 6})
    assert grid.calls == [(7, 1, {"from": 6})]
    assert message == ("batch", [{"flat_index": 7}], 8, {"from": 7})


def test_nearest_seed_prefers_closest_point_on_the_same_departure_row() -> None:
    seeds = {index: {"from": index} for index in (0, 2, 4, 7)}
    # Point 3 (D1, A4): points 2 and 4 are one step away on the same row;
    # the later one wins the tie.
    assert main.nearest_seed(seeds, 3) == {"from": 4}
    # Point 5 (D2, A1): point 0 (D1, A1) is the only one a single step away.
    assert main.nearest_seed(seeds, 5) == {"from": 0}
    # Point 12 (D3, A3): point 7 (D2, A3) is one step away.
    assert main.nearest_seed(seeds, 12) == {"from": 7}
    assert main.nearest_seed({}, 3) is None
