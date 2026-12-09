from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from math import isfinite
from typing import Any

from app.optimization import TransferOptimizer
from app.schemas import PorkchopGridBatchRequest, TrajectoryVerificationRequest
from app.verification import TrajectoryVerifier


GRID_SIZE = 5
GRID_POINT_COUNT = GRID_SIZE * GRID_SIZE


WARM_START_KEYS = ("trajectory", "control_history", "arrival_phase", "warm_start_data")


def warm_start_of(result: dict[str, Any]) -> dict[str, Any]:
    """The parts of an optimized result that seed a neighbouring point."""
    return {key: result[key] for key in WARM_START_KEYS if key in result}


class PorkchopGridService:
    def __init__(
        self,
        optimizer: TransferOptimizer,
        verifier: TrajectoryVerifier,
    ) -> None:
        self.optimizer = optimizer
        self.verifier = verifier
        self.last_warm_start: dict[str, Any] | None = None

    def run_batch(
        self,
        request: PorkchopGridBatchRequest,
        warm_start: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        for body_key in (
            *request.mission.force_bodies,
            request.mission.departure_body,
            request.mission.arrival_body,
        ):
            self.optimizer.ephemeris.get_body(body_key)

        departure_epochs = self._sample_window(
            request.departure_window_start,
            request.departure_window_end,
        )
        arrival_epochs = self._sample_window(
            request.arrival_window_start,
            request.arrival_window_end,
        )
        end_index = min(
            request.batch_offset + request.batch_size,
            GRID_POINT_COUNT,
        )
        point_indices = range(request.batch_offset, end_index)
        if any(
            arrival_epochs[index % GRID_SIZE]
            > departure_epochs[index // GRID_SIZE]
            for index in point_indices
        ):
            self.verifier.ensure_tudat_available()

        points = []
        for flat_index in point_indices:
            departure_index, arrival_index = divmod(flat_index, GRID_SIZE)
            departure_utc = departure_epochs[departure_index]
            arrival_utc = arrival_epochs[arrival_index]
            point = {
                "flat_index": flat_index,
                "departure_index": departure_index,
                "arrival_index": arrival_index,
                "departure_utc": departure_utc,
                "arrival_utc": arrival_utc,
            }
            if arrival_utc <= departure_utc:
                points.append(
                    {
                        **point,
                        "status": "infeasible",
                        "optimization_status": "not_run",
                        "verification_status": "not_eligible",
                        "feasible": False,
                        "reason": "Arrival epoch must be after departure epoch.",
                    }
                )
                continue

            mission = request.mission.model_copy(
                update={
                    "departure_utc": departure_utc,
                    "arrival_utc": arrival_utc,
                }
            )
            try:
                if hasattr(self.optimizer, "optimize_grid_point"):
                    optimization_result = self.optimizer.optimize_grid_point(
                        mission,
                        warm_start=warm_start,
                    )
                elif warm_start is not None and hasattr(
                    self.optimizer, "optimize_with_warm_start"
                ):
                    optimization_result = self.optimizer.optimize_with_warm_start(
                        mission,
                        warm_start,
                    )
                else:
                    optimization_result = self.optimizer.optimize(mission)
            except (KeyError, ValueError, RuntimeError) as exc:
                points.append(
                    {
                        **point,
                        "status": "failed",
                        "optimization_status": "failed",
                        "verification_status": "not_performed",
                        "feasible": False,
                        "reason": str(exc),
                    }
                )
                continue

            if (
                optimization_result.get("status") == "optimized"
                and isinstance(optimization_result.get("trajectory"), list)
                and isinstance(optimization_result.get("control_history"), list)
            ):
                self.last_warm_start = warm_start_of(optimization_result)

            optimization_status = optimization_result.get(
                "optimization_status",
                optimization_result.get("status", "unknown"),
            )
            solver_diagnostics = optimization_result.get("solver")
            termination_status = (
                solver_diagnostics.get("termination_status")
                if isinstance(solver_diagnostics, dict)
                else None
            )
            # IPOPT's Infeasible_Problem_Detected only means that its
            # restoration phase converged to a point of local infeasibility
            # from this initial guess; it does not prove that no transfer
            # exists, so such points are failures, not infeasible points.
            if optimization_result.get("status") == "infeasible":
                points.append(
                    {
                        **point,
                        "status": "infeasible",
                        "optimization_status": optimization_status,
                        "verification_status": "not_eligible",
                        "feasible": False,
                        "reason": (
                            optimization_result.get("reason")
                            or "The optimizer did not find a feasible trajectory."
                        ),
                        "screening": optimization_result.get("screening"),
                        "solver_diagnostics": solver_diagnostics,
                    }
                )
                continue
            if optimization_result.get("status") != "optimized":
                reason = optimization_result.get("reason") or (
                    "The optimizer failed to produce a solution."
                )
                if termination_status == "Infeasible_Problem_Detected":
                    reason = (
                        "IPOPT converged to a point of local infeasibility "
                        "(Infeasible_Problem_Detected) from this initial guess; a "
                        "feasible transfer is not ruled out. " + reason
                    )
                points.append(
                    {
                        **point,
                        "status": "failed",
                        "optimization_status": optimization_status,
                        "verification_status": "not_eligible",
                        "feasible": False,
                        "reason": reason,
                        "solver_diagnostics": optimization_result.get("solver"),
                    }
                )
                continue

            try:
                verification_result = self.verifier.verify(
                    TrajectoryVerificationRequest(
                        optimization_request=mission,
                        optimization_result=optimization_result,
                    )
                )
            except (KeyError, ValueError, RuntimeError) as exc:
                points.append(
                    {
                        **point,
                        "status": "failed",
                        "optimization_status": optimization_status,
                        "verification_status": "failed",
                        "feasible": False,
                        "reason": str(exc),
                        "solver_diagnostics": optimization_result.get("solver"),
                    }
                )
                continue

            metrics = optimization_result.get("metrics")
            public_result = {
                key: value
                for key, value in optimization_result.items()
                if key != "warm_start_data"
            }
            if verification_result.get("verification_status") != "verified":
                failed_checks = [
                    name
                    for name, check in verification_result.get("checks", {}).items()
                    if not check.get("passed")
                ]
                unverified_point = {
                    **point,
                    # The optimizer returned a transfer that satisfies its own
                    # model, but TudatPy did not reproduce it within tolerance:
                    # keep its result for inspection, flagged as unverified.
                    "status": "unverified",
                    "optimization_status": optimization_status,
                    "verification_status": verification_result.get(
                        "verification_status",
                        "failed",
                    ),
                    "feasible": False,
                    "reason": (
                        "Converged, but independent verification failed"
                        + (
                            f": {', '.join(failed_checks)}"
                            if failed_checks
                            else "."
                        )
                    ),
                    "solver_diagnostics": optimization_result.get("solver"),
                    "optimization_result": public_result,
                    "verification_result": verification_result,
                }
                if isinstance(metrics, dict):
                    for key in ("final_mass_kg", "propellant_consumed_kg"):
                        value = metrics.get(key)
                        if isinstance(value, (float, int)) and isfinite(value):
                            unverified_point[key] = value
                points.append(unverified_point)
                continue

            propellant_consumed = (
                metrics.get("propellant_consumed_kg")
                if isinstance(metrics, dict)
                else None
            )
            final_mass = (
                metrics.get("final_mass_kg") if isinstance(metrics, dict) else None
            )
            if (
                not isinstance(propellant_consumed, (float, int))
                or not isfinite(propellant_consumed)
                or propellant_consumed < 0
                or not isinstance(final_mass, (float, int))
                or not isfinite(final_mass)
            ):
                points.append(
                    {
                        **point,
                        "status": "failed",
                        "optimization_status": optimization_status,
                        "verification_status": "verified",
                        "feasible": False,
                        "reason": "Verified solution is missing finite mass metrics.",
                        "solver_diagnostics": optimization_result.get("solver"),
                    }
                )
                continue

            points.append(
                {
                    **point,
                    "status": "verified",
                    "optimization_status": optimization_status,
                    "verification_status": "verified",
                    "feasible": True,
                    "final_mass_kg": final_mass,
                    "propellant_consumed_kg": propellant_consumed,
                    "solver_diagnostics": optimization_result.get("solver"),
                    "optimization_result": public_result,
                    "verification_result": verification_result,
                }
            )

        return {
            "grid_size": GRID_SIZE,
            "total_points": GRID_POINT_COUNT,
            "batch_offset": request.batch_offset,
            "next_offset": end_index,
            "complete": end_index >= GRID_POINT_COUNT,
            "points": points,
        }

    @staticmethod
    def _sample_window(start_date: date, end_date: date) -> list[str]:
        start = datetime.combine(start_date, time.min, tzinfo=timezone.utc)
        end = datetime.combine(end_date, time.min, tzinfo=timezone.utc)
        span_seconds = (end - start).total_seconds()
        return [
            (
                start
                + timedelta(
                    seconds=round(
                        span_seconds * index / (GRID_SIZE - 1)
                    )
                )
            )
            .isoformat()
            .replace("+00:00", "Z")
            for index in range(GRID_SIZE)
        ]
