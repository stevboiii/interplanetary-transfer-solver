"""Porkchop grid jobs, run in a separate worker process.

The optimizer (CasADi/IPOPT) and the verifier (TudatPy) run long native code.
Running them in a thread of the web server let that code starve the event loop
(TudatPy keeps the GIL while it propagates and calls back into Python), so the
job-status polls hung until the hosting proxy or the browser dropped them after
five minutes. A spawned process has its own interpreter and GIL: the web server
keeps answering polls however long a grid point takes.

The worker sends plain tuples over a multiprocessing queue:

* ``("offset", offset)``: computation of grid point ``offset`` has started;
* ``("batch", points, next_offset)``: a grid point finished;
* ``("stopped",)``, ``("complete",)`` or ``("failed", message)``: the job ended.
"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

GRID_POINT_COUNT = 25


def run_grid_worker(request_data: dict[str, Any], events: Any, stop_event: Any) -> None:
    """Entry point of the worker process: build the services and run the grid."""
    try:
        from app.ephemeris import EphemerisService
        from app.optimization import TransferOptimizer
        from app.optimization_grid import PorkchopGridService
        from app.orbits import OrbitService
        from app.schemas import PorkchopGridBatchRequest
        from app.verification import TrajectoryVerifier

        request = PorkchopGridBatchRequest.model_validate(request_data)
        ephemeris = EphemerisService(Path(__file__).resolve().parents[1] / "kernels")
        ephemeris.load()
        optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
        grid = PorkchopGridService(optimizer, TrajectoryVerifier(ephemeris, optimizer))
    except Exception as exc:  # startup failure: report it rather than die silently
        events.put(("failed", f"The grid worker could not start: {exc}"))
        traceback.print_exc()
        return

    try:
        run_grid_points(grid, request, events, stop_event)
    finally:
        ephemeris.unload()


def run_grid_points(grid: Any, request: Any, events: Any, stop_event: Any) -> None:
    """Solve the grid one point at a time, warm-starting each from the last."""
    warm_start: dict[str, Any] | None = None
    for offset in range(request.batch_offset, GRID_POINT_COUNT):
        if stop_event.is_set():
            events.put(("stopped",))
            return
        events.put(("offset", offset))
        try:
            batch = grid.run_batch(
                request.model_copy(update={"batch_offset": offset, "batch_size": 1}),
                warm_start=warm_start,
            )
            warm_start = grid.last_warm_start
        except Exception as exc:
            traceback.print_exc()
            events.put(("failed", str(exc)))
            return
        events.put(("batch", batch["points"], batch["next_offset"]))
    events.put(("complete",))
