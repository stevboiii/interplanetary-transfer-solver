import os
import queue
import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.grid_worker import run_grid_points
from test_optimization_grid import build_grid_request


# Worker stand-ins. They run in a spawned process, so they must be importable
# module-level functions.
def completing_worker(request_data: dict[str, Any], events: Any, stop_event: Any) -> None:
    offset = request_data["batch_offset"]
    events.put(("offset", offset))
    events.put(("batch", [{"flat_index": offset, "pid": os.getpid()}], offset + 1))
    events.put(("complete",))


def stoppable_worker(request_data: dict[str, Any], events: Any, stop_event: Any) -> None:
    events.put(("offset", 0))
    stop_event.wait(timeout=30.0)
    events.put(("stopped",))


def crashing_worker(request_data: dict[str, Any], events: Any, stop_event: Any) -> None:
    os._exit(3)


def wait_for_job(client: TestClient, job_id: str) -> dict[str, Any]:
    deadline = time.time() + 60.0
    while time.time() < deadline:
        job = client.get(f"/optimization/grid/jobs/{job_id}").json()
        if job["status"] != "running":
            return job
        time.sleep(0.1)
    raise AssertionError("grid job did not finish")


def start_job(client: TestClient) -> str:
    payload = build_grid_request(batch_offset=3, batch_size=1).model_dump(mode="json")
    response = client.post("/optimization/grid/jobs", json=payload)
    assert response.status_code == 202
    return response.json()["job_id"]


def test_grid_job_runs_in_a_separate_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "grid_worker_target", completing_worker)
    with TestClient(main.app) as client:
        job = wait_for_job(client, start_job(client))
    assert job["status"] == "complete"
    assert job["next_offset"] == 4
    assert job["points"][0]["flat_index"] == 3
    assert job["points"][0]["pid"] != os.getpid()


def test_grid_job_stop_reaches_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "grid_worker_target", stoppable_worker)
    with TestClient(main.app) as client:
        job_id = start_job(client)
        # The web server stays responsive while the worker is busy.
        assert client.get("/health").status_code == 200
        assert client.post(f"/optimization/grid/jobs/{job_id}/stop").status_code == 200
        job = wait_for_job(client, job_id)
    assert job["status"] == "stopped"


def test_grid_job_reports_a_crashed_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "grid_worker_target", crashing_worker)
    with TestClient(main.app) as client:
        job = wait_for_job(client, start_job(client))
    assert job["status"] == "failed"
    assert "exit code 3" in job["error"]


class FakeGrid:
    def __init__(self) -> None:
        self.last_warm_start: dict[str, Any] | None = None
        self.warm_starts: list[Any] = []

    def run_batch(self, request: Any, warm_start: Any = None) -> dict[str, Any]:
        self.warm_starts.append(warm_start)
        self.last_warm_start = {"from": request.batch_offset}
        return {"points": [{"flat_index": request.batch_offset}], "next_offset": request.batch_offset + 1}


def test_grid_points_warm_start_in_order_and_honor_stop() -> None:
    grid = FakeGrid()
    events: queue.Queue = queue.Queue()
    stop_event = threading.Event()
    run_grid_points(grid, build_grid_request(batch_offset=22, batch_size=1), events, stop_event)
    messages = [events.get_nowait() for _ in range(events.qsize())]
    assert messages[-1] == ("complete",)
    assert [m[1] for m in messages if m[0] == "offset"] == [22, 23, 24]
    assert grid.warm_starts == [None, {"from": 22}, {"from": 23}]

    stop_event.set()
    run_grid_points(FakeGrid(), build_grid_request(batch_offset=0, batch_size=1), events, stop_event)
    assert events.get_nowait() == ("stopped",)
