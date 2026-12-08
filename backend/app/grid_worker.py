"""Porkchop grid points, each run in its own short-lived worker process.

The optimizer (CasADi/IPOPT) and the verifier (TudatPy) run long native code.
Running them in a thread of the web server let that code starve the event loop
(TudatPy keeps the GIL while it propagates and calls back into Python), so the
job-status polls hung until the hosting proxy or the browser dropped them after
five minutes. A spawned process has its own interpreter and GIL.

Each grid point gets a fresh process, which exits when the point is done, so
all of its memory (NLP graphs, IPOPT/MUMPS workspaces, TudatPy state) returns
to the operating system before the next point starts. A point whose process
dies (for example, killed for exceeding the memory limit) is reported as a
failed point and the job continues with the next one.

The worker sends plain tuples over a multiprocessing queue:

* ``("batch", points, next_offset, warm_start)``: the point finished;
* ``("failed", message)``: the point could not be computed at all (for
  example TudatPy is missing), which ends the job.
"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

GRID_POINT_COUNT = 25


def run_grid_point(
    request_data: dict[str, Any],
    offset: int,
    warm_start: dict[str, Any] | None,
    events: Any,
) -> None:
    """Entry point of a worker process: build the services and solve one point."""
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
    except Exception as exc:  # startup failure: report it rather than die silently
        traceback.print_exc()
        events.put(("failed", f"The grid worker could not start: {exc}"))
        return

    try:
        optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
        grid = PorkchopGridService(optimizer, TrajectoryVerifier(ephemeris, optimizer))
        events.put(solve_grid_point(grid, request, offset, warm_start))
    except Exception as exc:
        traceback.print_exc()
        events.put(("failed", str(exc)))
    finally:
        ephemeris.unload()


def solve_grid_point(
    grid: Any, request: Any, offset: int, warm_start: dict[str, Any] | None
) -> tuple[Any, ...]:
    """Solve grid point ``offset`` and return the worker's ``batch`` message."""
    batch = grid.run_batch(
        request.model_copy(update={"batch_offset": offset, "batch_size": 1}),
        warm_start=warm_start,
    )
    return ("batch", batch["points"], batch["next_offset"], grid.last_warm_start)
