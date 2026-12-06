import importlib
import importlib.metadata
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app.ephemeris import EphemerisService, FRAME, ORIGIN, ORIGIN_ID
from app.optimization import TransferOptimizer
from app.optimization_grid import PorkchopGridService
from app.orbits import OrbitElements, OrbitService
from app.propagation import CartesianState, CoastPropagator
from app.propulsion import (
    ConstantPerformanceEngine,
    EngineControlSegment,
    OperatingPoint,
    VariablePerformanceEngine,
)
from app.schemas import (
    CoastPropagationRequest,
    ConstantPropulsionRequest,
    FiniteThrustPropagationRequest,
    EphemerisStateRequest,
    OrbitReconstructionRequest,
    OrbitResolutionRequest,
    PorkchopGridBatchRequest,
    TimeConversionRequest,
    TransferOptimizationRequest,
    TrajectoryVerificationRequest,
    VariablePropulsionRequest,
)
from app.verification import TrajectoryVerifier


BACKEND_ROOT = Path(__file__).resolve().parents[1]
ephemeris = EphemerisService(BACKEND_ROOT / "kernels")
orbits = OrbitService(ephemeris)
propagator = CoastPropagator(ephemeris)
transfer_optimizer = TransferOptimizer(ephemeris, orbits)
trajectory_verifier = TrajectoryVerifier(ephemeris, transfer_optimizer)
porkchop_grid = PorkchopGridService(transfer_optimizer, trajectory_verifier)
grid_job_executor = ThreadPoolExecutor(max_workers=1)
grid_jobs: dict[str, dict[str, Any]] = {}
grid_jobs_lock = threading.Lock()


def run_grid_job(job_id: str, request: PorkchopGridBatchRequest) -> None:
    job_grid = PorkchopGridService(transfer_optimizer, trajectory_verifier)
    warm_start: dict[str, Any] | None = None
    for offset in range(request.batch_offset, 25):
        with grid_jobs_lock:
            job = grid_jobs[job_id]
            if job["stop_requested"]:
                job["status"] = "stopped"
                return
            job["current_offset"] = offset
        try:
            batch = job_grid.run_batch(
                request.model_copy(update={"batch_offset": offset, "batch_size": 1}),
                warm_start=warm_start,
            )
            warm_start = job_grid.last_warm_start
        except Exception as exc:
            with grid_jobs_lock:
                job = grid_jobs[job_id]
                job["error"] = str(exc)
                job["status"] = "failed"
            return
        with grid_jobs_lock:
            job = grid_jobs[job_id]
            job["points"].extend(batch["points"])
            job["next_offset"] = batch["next_offset"]
            job["current_offset"] = None
    with grid_jobs_lock:
        grid_jobs[job_id]["status"] = "complete"


def grid_job_snapshot(job_id: str) -> dict[str, Any] | None:
    with grid_jobs_lock:
        job = grid_jobs.get(job_id)
        if job is None:
            return None
        return {
            "job_id": job_id,
            "status": job["status"],
            "current_offset": job["current_offset"],
            "next_offset": job["next_offset"],
            "points": list(job["points"]),
            "error": job["error"],
        }


def get_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ephemeris.load()
        yield
        ephemeris.unload()

    app = FastAPI(title="Interplanetary Transfer Solver API", version="0.1.0", lifespan=lifespan)
    origins = [
        origin.strip()
        for origin in os.getenv(
            "BACKEND_CORS_ORIGINS",
            (
                "http://localhost:3000,http://127.0.0.1:3000,"
                "https://interplanetary-transfer-solver.vercel.app"
            ),
        ).split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        dependencies = {}
        for import_name in ("casadi", "tudatpy", "spiceypy"):
            try:
                module = importlib.import_module(import_name)
                try:
                    version = importlib.metadata.version(import_name)
                except importlib.metadata.PackageNotFoundError:
                    version = getattr(module, "__version__", None)
                dependencies[import_name] = {"available": True, "version": version}
            except Exception as exc:
                dependencies[import_name] = {
                    "available": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        solver_plugins = {}
        try:
            casadi = importlib.import_module("casadi")
            for plugin in ("ipopt", "bonmin", "knitro"):
                try:
                    solver_plugins[plugin] = bool(casadi.has_nlpsol(plugin))
                except Exception:
                    solver_plugins[plugin] = False
        except Exception:
            pass
        return {
            "status": "ok",
            "api": {"name": "interplanetary-transfer-solver-api", "version": "0.1.0"},
            "kernels": {
                "frame": FRAME,
                "origin": ORIGIN,
                "origin_id": ORIGIN_ID,
                "loaded": ephemeris.loaded,
                "files": [path.name for path in ephemeris.kernel_files],
            },
            "dependencies": dependencies,
            "solvers": solver_plugins,
        }

    @app.get("/bodies")
    async def bodies() -> dict[str, object]:
        return {
            "frame": FRAME,
            "origin": ORIGIN,
            "origin_id": ORIGIN_ID,
            "bodies": ephemeris.available_bodies(),
        }

    @app.post("/time/convert")
    async def convert_time(request: TimeConversionRequest) -> dict[str, object]:
        try:
            et = ephemeris.utc_to_et(request.utc)
            return {
                "utc": request.utc,
                "time_scale": "TDB",
                "representation": "seconds past J2000 TDB",
                "et_seconds": et,
                "frame": FRAME,
            }
        except (ValueError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except RuntimeError as exc:
            return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.post("/ephemeris/state")
    async def ephemeris_state(request: EphemerisStateRequest) -> dict[str, object]:
        try:
            return ephemeris.state_at(request.utc, request.body)
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except (ValueError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except RuntimeError as exc:
            return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.post("/orbits/resolve")
    async def resolve_orbit(request: OrbitResolutionRequest) -> dict[str, object]:
        try:
            elements = OrbitElements(
                altitude_km=request.orbit.altitude_km,
                eccentricity=request.orbit.eccentricity,
                inclination_deg=request.orbit.inclination_deg,
                raan_deg=request.orbit.raan_deg,
                argument_of_periapsis_deg=request.orbit.argument_of_periapsis_deg,
                true_anomaly_deg=request.orbit.true_anomaly_deg,
            )
            return orbits.resolve(request.utc, request.body, elements)
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except (ValueError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except RuntimeError as exc:
            return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.post("/orbits/reconstruct")
    async def reconstruct_orbit(request: OrbitReconstructionRequest) -> dict[str, object]:
        try:
            elements = orbits.reconstruct_elements(
                request.body,
                request.position_km,
                request.velocity_km_s,
            )
            return {
                "body": request.body,
                "position_km": request.position_km,
                "velocity_km_s": request.velocity_km_s,
                "elements": elements,
            }
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except (ValueError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.post("/propagation/coast")
    async def propagate_coast(
        request: CoastPropagationRequest,
    ) -> dict[str, object]:
        try:
            return propagator.propagate(
                request.start_utc,
                request.end_utc,
                CartesianState(
                    position_km=request.position_km,
                    velocity_km_s=request.velocity_km_s,
                    mass_kg=request.mass_kg,
                ),
                request.output_step_seconds,
                tuple(request.force_bodies),
            )
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except (ValueError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except RuntimeError as exc:
            return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.post("/propagation/finite-thrust")
    async def propagate_finite_thrust(
        request: FiniteThrustPropagationRequest,
    ) -> dict[str, object]:
        try:
            if isinstance(request.propulsion, ConstantPropulsionRequest):
                propulsion = ConstantPerformanceEngine(
                    thrust_newtons=request.propulsion.thrust_newtons,
                    specific_impulse_seconds=(
                        request.propulsion.specific_impulse_seconds
                    ),
                )
            elif isinstance(request.propulsion, VariablePropulsionRequest):
                propulsion = VariablePerformanceEngine(
                    points=tuple(
                        OperatingPoint(
                            thrust_newtons=point.thrust_newtons,
                            specific_impulse_seconds=(
                                point.specific_impulse_seconds
                            ),
                        )
                        for point in request.propulsion.performance_points
                    ),
                )
            else:
                raise ValueError("Unsupported propulsion model")
            control_segments = tuple(
                EngineControlSegment(
                    start_seconds=segment.start_seconds,
                    end_seconds=segment.end_seconds,
                    thrust_direction=(
                        segment.thrust_direction[0],
                        segment.thrust_direction[1],
                        segment.thrust_direction[2],
                    ),
                    engine_on=segment.engine_on,
                    operating_command=segment.operating_command,
                )
                for segment in request.control_segments
            )
            return propagator.propagate(
                request.start_utc,
                request.end_utc,
                CartesianState(
                    position_km=request.position_km,
                    velocity_km_s=request.velocity_km_s,
                    mass_kg=request.mass_kg,
                ),
                request.output_step_seconds,
                tuple(request.force_bodies),
                propulsion=propulsion,
                control_segments=control_segments,
                dry_mass_kg=request.dry_mass_kg,
            )
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except (ValueError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except RuntimeError as exc:
            return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.post("/optimization/transfer")
    async def optimize_transfer(
        request: TransferOptimizationRequest,
    ) -> dict[str, Any]:
        try:
            return transfer_optimizer.optimize(request)
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except (ValueError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except RuntimeError as exc:
            return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.post("/optimization/grid/batch")
    async def optimize_grid_batch(
        request: PorkchopGridBatchRequest,
    ) -> dict[str, Any]:
        try:
            # Optimization and trajectory verification are CPU-bound and
            # synchronous. Keep them off the event loop so health checks and
            # unrelated requests can still be served while a grid point runs.
            return await run_in_threadpool(porkchop_grid.run_batch, request)
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except (ValueError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except ImportError as exc:
            return JSONResponse(status_code=503, content={"detail": str(exc)})
        except RuntimeError as exc:
            return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.post("/optimization/grid/jobs", status_code=202)
    async def start_grid_job(request: PorkchopGridBatchRequest) -> Any:
        with grid_jobs_lock:
            if any(job["status"] == "running" for job in grid_jobs.values()):
                return JSONResponse(
                    status_code=409,
                    content={"detail": "A grid analysis is already running."},
                )
            for finished_id in [
                key
                for key, job in grid_jobs.items()
                if job["status"] != "running"
            ]:
                del grid_jobs[finished_id]
            job_id = str(uuid.uuid4())
            grid_jobs[job_id] = {
                "status": "running",
                "current_offset": None,
                "next_offset": request.batch_offset,
                "points": [],
                "error": None,
                "stop_requested": False,
            }
            grid_job_executor.submit(run_grid_job, job_id, request)
        return {"job_id": job_id}

    @app.get("/optimization/grid/jobs/{job_id}")
    async def get_grid_job(job_id: str) -> Any:
        snapshot = grid_job_snapshot(job_id)
        if snapshot is None:
            return JSONResponse(status_code=404, content={"detail": "Grid job not found."})
        return snapshot

    @app.post("/optimization/grid/jobs/{job_id}/stop")
    async def stop_grid_job(job_id: str) -> Any:
        with grid_jobs_lock:
            job = grid_jobs.get(job_id)
            if job is None:
                return JSONResponse(status_code=404, content={"detail": "Grid job not found."})
            job["stop_requested"] = True
        return {"status": "stopping"}

    @app.post("/verification/trajectory")
    async def verify_trajectory(
        request: TrajectoryVerificationRequest,
    ) -> dict[str, Any]:
        try:
            return trajectory_verifier.verify(request)
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except (ValueError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except ImportError as exc:
            return JSONResponse(status_code=503, content={"detail": str(exc)})
        except RuntimeError as exc:
            return JSONResponse(status_code=422, content={"detail": str(exc)})

    return app


app = get_app()
