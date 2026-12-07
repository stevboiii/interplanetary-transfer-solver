from __future__ import annotations

from dataclasses import dataclass
from math import degrees, isfinite, log10
from typing import Any, Callable

import casadi as ca
import numpy as np
from scipy.integrate import solve_ivp

from app.ephemeris import Body, EphemerisService
from app.lambert import (
    LambertError,
    propagate_two_body,
    solve_lambert_zero_revolution,
)
from app.orbits import OrbitElements, OrbitService, perifocal_transform
from app.propulsion import (
    ConstantPerformanceEngine,
    OperatingPoint,
    PropulsionModel,
    STANDARD_GRAVITY_M_S2,
    VariablePerformanceEngine,
)
from app.screening import ScreeningResult, screen_transfer
from app.schemas import (
    ConstantPropulsionRequest,
    TransferOptimizationRequest,
    VariablePropulsionRequest,
)


COLLOCATION_DEGREE = 3
PATH_CHECK_FRACTIONS = (0.25, 0.5, 0.75)
FEASIBILITY_TOLERANCE = 1e-7
ASTRONOMICAL_UNIT_KM = 149_597_870.7


@dataclass(frozen=True)
class PreparedTransfer:
    start_et: float
    end_et: float
    departure_state: np.ndarray
    departure_body: Body
    arrival_body: Body
    arrival_body_position_km: np.ndarray
    arrival_body_velocity_km_s: np.ndarray
    force_bodies: tuple[Body, ...]
    target_orbit: OrbitElements
    propulsion: PropulsionModel


@dataclass(frozen=True)
class LambertCollocationSeed:
    arrival_phase: float
    states_by_time: dict[float, np.ndarray]
    directions: tuple[np.ndarray, ...]
    activities: tuple[float, ...]
    commands: tuple[float, ...]


class TransferOptimizer:
    def __init__(
        self,
        ephemeris: EphemerisService,
        orbit_service: OrbitService,
    ) -> None:
        self.ephemeris = ephemeris
        self.orbit_service = orbit_service

    def optimize(
        self,
        request: TransferOptimizationRequest,
        warm_start: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        transfer = self.prepare_transfer(request)
        screening = self.screen(request, transfer)
        if not screening.passed:
            return self._screened_result(request, transfer, screening)
        attempts: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []

        for guess_index in range(request.initial_guess_count):
            candidate, attempt = self._solve_attempt(
                request,
                transfer,
                guess_index,
                warm_start if guess_index == 0 else None,
            )
            attempts.append(attempt)
            if candidate is not None and candidate["feasible"]:
                candidates.append(candidate)

        if candidates:
            best = max(candidates, key=lambda candidate: candidate["final_mass_kg"])
            status = "optimized"
            optimization_status = "converged"
        else:
            best = None
            had_converged_attempt = any(
                attempt["solver_converged"] for attempt in attempts
            )
            status = "infeasible" if had_converged_attempt else "failed"
            optimization_status = status

        solver_attempt = (
            best["attempt"]
            if best is not None
            else attempts[-1]
        )
        return {
            "status": status,
            "optimization_status": optimization_status,
            "verification_status": "not_performed",
            "departure_utc": request.departure_utc,
            "arrival_utc": request.arrival_utc,
            "departure_body": transfer.departure_body.key,
            "arrival_body": transfer.arrival_body.key,
            "frame": "J2000",
            "origin": "SOLAR SYSTEM BARYCENTER",
            "force_bodies": [body.key for body in transfer.force_bodies],
            "optimizer": {
                "method": "direct collocation",
                "scheme": "Radau",
                "degree": COLLOCATION_DEGREE,
                "mesh_elements": request.mesh_elements,
                "initial_guess_method": solver_attempt.get(
                    "initial_guess_method",
                    "unknown",
                ),
                "engine_control_model": (
                    "thrust_vector_with_throttle_slack"
                ),
                "path_constraint_samples_per_element": (
                    COLLOCATION_DEGREE + len(PATH_CHECK_FRACTIONS)
                ),
                "scaling": solver_attempt["scaling"],
            },
            "solver": {
                "name": "IPOPT",
                "termination_status": solver_attempt["termination_status"],
                "converged": solver_attempt["solver_converged"],
                "iterations": solver_attempt["iterations"],
                "final_iteration": solver_attempt["final_iteration"],
                "iteration_trace": solver_attempt["iteration_trace"],
                "nlp_scaling": {
                    "method": "gradient-based",
                    "maximum_gradient": 10.0,
                },
                "initial_guess_diagnostics": solver_attempt[
                    "initial_guess_diagnostics"
                ],
                "final_defect_diagnostics": solver_attempt.get(
                    "final_defect_diagnostics"
                ),
                "attempts": [
                    {
                        "initial_guess_index": attempt["initial_guess_index"],
                        "termination_status": attempt["termination_status"],
                        "iterations": attempt["iterations"],
                        "converged": attempt["solver_converged"],
                        "final_iteration": attempt["final_iteration"],
                        "iteration_trace": attempt["iteration_trace"],
                        "initial_guess_diagnostics": attempt[
                            "initial_guess_diagnostics"
                        ],
                        "final_defect_diagnostics": attempt.get(
                            "final_defect_diagnostics"
                        ),
                    }
                    for attempt in attempts
                ],
            },
            "feasibility": {
                "passed": best is not None,
                "maximum_constraint_violation": (
                    best["maximum_constraint_violation"] if best else None
                ),
                "terminal_position_residual_km": (
                    best["attempt"]["terminal_position_residual_km"]
                    if best
                    else None
                ),
                "terminal_velocity_residual_km_s": (
                    best["attempt"]["terminal_velocity_residual_km_s"]
                    if best
                    else None
                ),
                "minimum_mass_kg": (
                    best["attempt"]["minimum_mass_kg"] if best else None
                ),
                "minimum_distance_margin_km": (
                    best["attempt"]["minimum_distance_margin_km"]
                    if best
                    else None
                ),
                "tolerance": FEASIBILITY_TOLERANCE,
            },
            "initial_guess_attempts": attempts,
            "metrics": (
                {
                    "initial_mass_kg": request.initial_mass_kg,
                    "dry_mass_kg": request.dry_mass_kg,
                    "final_mass_kg": best["final_mass_kg"],
                    "propellant_consumed_kg": (
                        request.initial_mass_kg - best["final_mass_kg"]
                    ),
                }
                if best
                else None
            ),
            "arrival_phase": (
                {
                    "true_anomaly_deg": best["arrival_true_anomaly_deg"],
                    "definition": (
                        "Osculating target-orbit true anomaly at the arrival epoch"
                    ),
                }
                if best
                else None
            ),
            "minimum_distance": (
                best["minimum_distance"] if best else None
            ),
            "control_history": best["control_history"] if best else None,
            "propulsion": {
                "kind": transfer.propulsion.kind,
                "standard_gravity_m_s2": STANDARD_GRAVITY_M_S2,
                "variable_performance_interpolation": (
                    "piecewise linear over uniformly spaced normalized commands"
                    if transfer.propulsion.kind == "variable"
                    else None
                ),
            },
            "trajectory": best["trajectory"] if best else None,
            "screening": screening.estimate,
        }

    def screen(
        self,
        request: TransferOptimizationRequest,
        transfer: PreparedTransfer,
    ) -> ScreeningResult:
        return screen_transfer(
            ephemeris=self.ephemeris,
            start_et=transfer.start_et,
            end_et=transfer.end_et,
            departure_body=transfer.departure_body,
            arrival_body=transfer.arrival_body,
            departure_semimajor_axis_km=(
                transfer.departure_body.reference_radius_km
                + request.departure_orbit.altitude_km
            ),
            target_semimajor_axis_km=(
                transfer.arrival_body.reference_radius_km
                + request.target_orbit.altitude_km
            ),
            initial_mass_kg=request.initial_mass_kg,
            dry_mass_kg=request.dry_mass_kg,
            propulsion=transfer.propulsion,
        )

    def _screened_result(
        self,
        request: TransferOptimizationRequest,
        transfer: PreparedTransfer,
        screening: ScreeningResult,
    ) -> dict[str, Any]:
        return {
            "status": "infeasible",
            "optimization_status": "screened",
            "verification_status": "not_eligible",
            "reason": screening.reason,
            "screening": screening.estimate,
            "departure_utc": request.departure_utc,
            "arrival_utc": request.arrival_utc,
            "departure_body": transfer.departure_body.key,
            "arrival_body": transfer.arrival_body.key,
            "frame": "J2000",
            "origin": "SOLAR SYSTEM BARYCENTER",
            "force_bodies": [body.key for body in transfer.force_bodies],
            "optimizer": None,
            "solver": {
                "name": "IPOPT",
                "termination_status": "not_run",
                "converged": False,
                "iterations": 0,
                "final_iteration": None,
                "iteration_trace": [],
                "initial_guess_diagnostics": None,
                "attempts": [],
            },
            "feasibility": {
                "passed": False,
                "maximum_constraint_violation": None,
                "terminal_position_residual_km": None,
                "terminal_velocity_residual_km_s": None,
                "minimum_mass_kg": None,
                "minimum_distance_margin_km": None,
                "tolerance": FEASIBILITY_TOLERANCE,
            },
            "initial_guess_attempts": [],
            "metrics": None,
            "arrival_phase": None,
            "minimum_distance": None,
            "control_history": None,
            "propulsion": {
                "kind": transfer.propulsion.kind,
                "standard_gravity_m_s2": STANDARD_GRAVITY_M_S2,
            },
            "trajectory": None,
        }

    def optimize_with_warm_start(
        self,
        request: TransferOptimizationRequest,
        warm_start: dict[str, Any],
    ) -> dict[str, Any]:
        return self.optimize(request, warm_start=warm_start)

    def optimize_grid_point(
        self,
        request: TransferOptimizationRequest,
        warm_start: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Solve grid points with bounded mesh continuation before the final mesh."""
        transfer = self.prepare_transfer(request)
        screening = self.screen(request, transfer)
        if not screening.passed:
            return self._screened_result(request, transfer, screening)
        continuation: list[dict[str, Any]] = []
        seed = warm_start
        for mesh_elements in range(4, request.mesh_elements, 4):
            coarse_request = request.model_copy(
                update={
                    "mesh_elements": mesh_elements,
                    "max_iterations": min(request.max_iterations, 1000),
                    "initial_guess_count": 1,
                }
            )
            coarse_result = self.optimize(coarse_request, warm_start=seed)
            coarse_solver = coarse_result["solver"]
            continuation.append(
                {
                    "mesh_elements": mesh_elements,
                    "status": coarse_result["status"],
                    "termination_status": coarse_solver["termination_status"],
                    "iterations": coarse_solver["iterations"],
                    "final_iteration": coarse_solver["final_iteration"],
                    "iteration_trace": coarse_solver["iteration_trace"],
                }
            )
            if coarse_result["status"] != "optimized":
                break
            seed = coarse_result

        result = self.optimize(request, warm_start=seed)
        result["solver"]["mesh_continuation"] = continuation + [
            {
                "mesh_elements": request.mesh_elements,
                "status": result["status"],
                "termination_status": result["solver"]["termination_status"],
                "iterations": result["solver"]["iterations"],
                "final_iteration": result["solver"]["final_iteration"],
                "iteration_trace": result["solver"]["iteration_trace"],
            }
        ]
        return result

    def prepare_transfer(
        self,
        request: TransferOptimizationRequest,
    ) -> PreparedTransfer:
        start_et = self.ephemeris.utc_to_et(request.departure_utc)
        end_et = self.ephemeris.utc_to_et(request.arrival_utc)
        if not isfinite(start_et) or not isfinite(end_et) or end_et <= start_et:
            raise ValueError("Arrival epoch must be after departure epoch")

        departure_body = self.ephemeris.get_body(request.departure_body)
        arrival_body = self.ephemeris.get_body(request.arrival_body)
        if (
            departure_body.key != arrival_body.key
            and "sun" not in {body_key.lower() for body_key in request.force_bodies}
        ):
            raise ValueError(
                "The Sun must be included in force_bodies for interplanetary transfers"
            )
        configured_bodies = [
            self.ephemeris.get_body(body_key) for body_key in request.force_bodies
        ]
        force_bodies = tuple(
            {
                body.key: body
                for body in (
                    *configured_bodies,
                    departure_body,
                    arrival_body,
                )
            }.values()
        )
        for body in force_bodies:
            self.ephemeris.validate_et(start_et, body.key)
            self.ephemeris.validate_et(end_et, body.key)

        departure_orbit = OrbitElements(
            altitude_km=request.departure_orbit.altitude_km,
            eccentricity=request.departure_orbit.eccentricity,
            inclination_deg=request.departure_orbit.inclination_deg,
            raan_deg=request.departure_orbit.raan_deg,
            argument_of_periapsis_deg=(
                request.departure_orbit.argument_of_periapsis_deg
            ),
            true_anomaly_deg=request.departure_orbit.true_anomaly_deg,
        )
        departure_result = self.orbit_service.resolve(
            request.departure_utc,
            departure_body.key,
            departure_orbit,
        )
        departure_state = np.asarray(
            [
                *departure_result["barycentric_position_km"],
                *departure_result["barycentric_velocity_km_s"],
                request.initial_mass_kg,
            ],
            dtype=float,
        )
        arrival_body_state = self.ephemeris.state_at_et(end_et, arrival_body.key)

        if isinstance(request.propulsion, ConstantPropulsionRequest):
            propulsion: PropulsionModel = ConstantPerformanceEngine(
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
                )
            )
        else:
            raise ValueError("Unsupported propulsion model")

        target_orbit = OrbitElements(
            altitude_km=request.target_orbit.altitude_km,
            eccentricity=request.target_orbit.eccentricity,
            inclination_deg=request.target_orbit.inclination_deg,
            raan_deg=request.target_orbit.raan_deg,
            argument_of_periapsis_deg=(
                request.target_orbit.argument_of_periapsis_deg
            ),
        )
        return PreparedTransfer(
            start_et=start_et,
            end_et=end_et,
            departure_state=departure_state,
            departure_body=departure_body,
            arrival_body=arrival_body,
            arrival_body_position_km=np.asarray(
                arrival_body_state["position_km"], dtype=float
            ),
            arrival_body_velocity_km_s=np.asarray(
                arrival_body_state["velocity_km_s"], dtype=float
            ),
            force_bodies=force_bodies,
            target_orbit=target_orbit,
            propulsion=propulsion,
        )

    def _solve_attempt(
        self,
        request: TransferOptimizationRequest,
        transfer: PreparedTransfer,
        guess_index: int,
        warm_start: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        duration = transfer.end_et - transfer.start_et
        element_count = request.mesh_elements
        degree = COLLOCATION_DEGREE
        roots = [0.0, *ca.collocation_points(degree, "radau")]
        coefficients, continuity = self._collocation_coefficients(roots)

        target_semimajor_axis = (
            self.ephemeris.get_body(transfer.arrival_body.key).reference_radius_km
            + transfer.target_orbit.altitude_km
        )
        departure_body_state = self.ephemeris.state_at_et(
            transfer.start_et,
            transfer.departure_body.key,
        )
        departure_body_position = np.asarray(
            departure_body_state["position_km"],
            dtype=float,
        )
        departure_body_velocity = np.asarray(
            departure_body_state["velocity_km_s"],
            dtype=float,
        )
        position_origin_km = departure_body_position
        velocity_origin_km_s = departure_body_velocity
        same_body_transfer = (
            transfer.departure_body.key == transfer.arrival_body.key
        )
        if same_body_transfer:
            departure_semimajor_axis = (
                transfer.departure_body.reference_radius_km
                + request.departure_orbit.altitude_km
            )
            position_scale = max(
                departure_semimajor_axis,
                target_semimajor_axis,
            )
            characteristic_mu = (
                transfer.departure_body.gravitational_parameter_km3_s2
            )
        else:
            position_scale = ASTRONOMICAL_UNIT_KM
            characteristic_mu = (
                self.ephemeris.get_body("sun").gravitational_parameter_km3_s2
            )
        time_scale = float(
            np.sqrt(position_scale**3 / characteristic_mu)
        )
        velocity_scale = position_scale / time_scale
        mass_scale = request.initial_mass_kg
        scales = np.array(
            [position_scale] * 3 + [velocity_scale] * 3 + [mass_scale],
            dtype=float,
        )

        def scale_state(state: np.ndarray) -> np.ndarray:
            return np.concatenate(
                (
                    (state[:3] - position_origin_km) / position_scale,
                    (state[3:6] - velocity_origin_km_s) / velocity_scale,
                    [state[6] / mass_scale],
                )
            )

        start_scaled = scale_state(transfer.departure_state)
        step = 1.0 / element_count
        ephemeris_cache: dict[float, dict[str, np.ndarray]] = {}

        def body_positions_at(normalized_time: float) -> dict[str, np.ndarray]:
            time_key = round(float(normalized_time), 14)
            cached = ephemeris_cache.get(time_key)
            if cached is not None:
                return cached
            epoch = transfer.start_et + duration * time_key
            positions = {
                body.key: np.asarray(
                    self.ephemeris.state_at_et(epoch, body.key)["position_km"],
                    dtype=float,
                )
                for body in transfer.force_bodies
            }
            ephemeris_cache[time_key] = positions
            return positions

        def target_state(phase: Any) -> Any:
            eccentricity = transfer.target_orbit.eccentricity
            semilatus_rectum = target_semimajor_axis * (1 - eccentricity**2)
            radius = semilatus_rectum / (1 + eccentricity * ca.cos(phase))
            position_perifocal = ca.vertcat(
                radius * ca.cos(phase),
                radius * ca.sin(phase),
                0,
            )
            velocity_scale_local = np.sqrt(
                transfer.arrival_body.gravitational_parameter_km3_s2
                / semilatus_rectum
            )
            velocity_perifocal = velocity_scale_local * ca.vertcat(
                -ca.sin(phase),
                eccentricity + ca.cos(phase),
                0,
            )
            rotation = ca.DM(
                perifocal_transform(
                    transfer.target_orbit.inclination_deg,
                    transfer.target_orbit.raan_deg,
                    transfer.target_orbit.argument_of_periapsis_deg,
                )
            )
            position = (
                ca.DM(transfer.arrival_body_position_km)
                + rotation @ position_perifocal
            )
            velocity = (
                ca.DM(transfer.arrival_body_velocity_km_s)
                + rotation @ velocity_perifocal
            )
            return ca.vertcat(
                (position - ca.DM(position_origin_km)) / position_scale,
                (velocity - ca.DM(velocity_origin_km_s)) / velocity_scale,
            )

        phase_seeds = (0.0, np.pi, np.pi / 2)
        phase_seed = phase_seeds[guess_index % len(phase_seeds)]
        initial_guess_method = (
            "linear_alternative" if guess_index else "linear_fallback"
        )
        initial_guess_fallback_reason: str | None = None
        lambert_seed: LambertCollocationSeed | None = None
        if guess_index == 0:
            if warm_start is not None:
                lambert_seed = self._build_neighboring_grid_seed(
                    transfer,
                    target_semimajor_axis,
                    element_count,
                    roots,
                    warm_start,
                )
                if lambert_seed is not None:
                    initial_guess_method = "neighboring_grid_solution"
                    phase_seed = lambert_seed.arrival_phase
            if lambert_seed is None:
                try:
                    lambert_seed = self._build_lambert_collocation_seed(
                        request,
                        transfer,
                        target_semimajor_axis,
                        element_count,
                        roots,
                    )
                except (LambertError, KeyError) as exc:
                    initial_guess_fallback_reason = str(exc)
                else:
                    initial_guess_method = "lambert_nbody_finite_thrust"
                    phase_seed = lambert_seed.arrival_phase
        target_seed = self.target_state_numeric(
            transfer,
            target_semimajor_axis,
            phase_seed,
        )
        end_scaled = scale_state(
            np.concatenate((target_seed, [request.initial_mass_kg]))
        )
        direction_seed = (
            transfer.departure_state[3:6] - velocity_origin_km_s
        ).copy()
        if guess_index % 2:
            direction_seed *= -1
        direction_norm = float(np.linalg.norm(direction_seed))
        if direction_norm == 0:
            direction_seed = np.array((1.0, 0.0, 0.0))
        else:
            direction_seed /= direction_norm
        activity_seed = (0.02, 0.15, 0.4)[guess_index % 3]
        initial_guess_diagnostics = self._initial_guess_diagnostics(
            request,
            transfer,
            initial_guess_method,
            lambert_seed,
            target_seed,
            phase_seed,
            target_semimajor_axis,
            element_count,
            roots,
            coefficients,
            direction_seed,
            activity_seed,
            body_positions_at,
        )
        scaling = {
            "terminal_constraint_units": {
                "position_km": target_semimajor_axis,
                "velocity_km_s": float(
                    np.sqrt(
                        transfer.arrival_body.gravitational_parameter_km3_s2
                        / target_semimajor_axis
                    )
                ),
            },
            "length_scale_km": position_scale,
            "time_scale_seconds": time_scale,
            "velocity_scale_km_s": velocity_scale,
            "mass_scale_kg": mass_scale,
            "state_coordinates": (
                "r_hat=(r-r0)/L, v_hat=(v-v0)/(L/T), m_hat=m/M"
            ),
            "objective": "-final_mass / initial_mass",
            "constraint_residuals": (
                "dimensionless: scaled dynamics and boundaries, "
                "distance/L, mass/M, and unitless control bounds"
            ),
        }

        opti = ca.Opti()
        states = [opti.variable(7) for _ in range(element_count + 1)]
        collocation_states = [
            [opti.variable(7) for _ in range(degree)]
            for _ in range(element_count)
        ]
        thrust_controls = [opti.variable(3) for _ in range(element_count)]
        throttles = [opti.variable() for _ in range(element_count)]
        commands = (
            [opti.variable() for _ in range(element_count)]
            if transfer.propulsion.kind == "variable"
            else []
        )
        thrust_curve = None
        isp_curve = None
        if isinstance(transfer.propulsion, VariablePerformanceEngine):
            performance_points = transfer.propulsion.points
            command_grid = np.linspace(
                0.0,
                1.0,
                len(performance_points),
            ).tolist()
            function_id = id(opti)
            thrust_curve = ca.interpolant(
                f"thrust_curve_{function_id}",
                "linear",
                [command_grid],
                [point.thrust_newtons for point in performance_points],
            )
            isp_curve = ca.interpolant(
                f"isp_curve_{function_id}",
                "linear",
                [command_grid],
                [point.specific_impulse_seconds for point in performance_points],
            )
        arrival_phase = opti.variable()
        equalities: list[Any] = []
        equality_labels: list[dict[str, Any]] = []
        inequalities: list[Any] = []
        path_checks: list[
            tuple[Any, float, dict[str, np.ndarray]]
        ] = []

        equalities.append(states[0] - ca.DM(start_scaled))
        equality_labels.append({"kind": "initial_state"})
        # Terminal rows are expressed in arrival-local units (target-orbit
        # semimajor axis and circular speed) so the NLP tolerance means a
        # physically meaningful residual at the arrival body.
        terminal_position_unit = target_semimajor_axis
        terminal_velocity_unit = float(
            np.sqrt(
                transfer.arrival_body.gravitational_parameter_km3_s2
                / target_semimajor_axis
            )
        )
        terminal_row_scale = ca.DM(
            [position_scale / terminal_position_unit] * 3
            + [velocity_scale / terminal_velocity_unit] * 3
        )
        equalities.append(
            terminal_row_scale * (states[-1][:6] - target_state(arrival_phase))
        )
        equality_labels.append(
            {
                "kind": "terminal_orbit",
                "_row_units": [terminal_position_unit] * 3
                + [terminal_velocity_unit] * 3,
            }
        )
        inequalities.extend((arrival_phase, 2 * np.pi - arrival_phase))

        for element in range(element_count):
            thrust_control = thrust_controls[element]
            throttle = throttles[element]
            inequalities.extend(
                (
                    throttle,
                    1 - throttle,
                    throttle**2 - ca.dot(thrust_control, thrust_control),
                )
            )
            if commands:
                inequalities.extend((commands[element], 1 - commands[element]))

        def polynomial_state(element: int, tau: float) -> Any:
            basis = self._lagrange_values(roots, tau)
            node_states = [states[element], *collocation_states[element]]
            return sum(
                (basis[index] * node_states[index] for index in range(degree + 1)),
                ca.MX.zeros(7, 1),
            )

        def add_state_path_constraints(
            state: Any,
            normalized_time: float,
        ) -> None:
            body_positions = body_positions_at(normalized_time)
            path_checks.append((state, normalized_time, body_positions))
            if normalized_time == 0.0:
                return
            inequalities.append(state[6] - request.dry_mass_kg / mass_scale)
            for body in transfer.force_bodies:
                if (
                    (body.key == transfer.departure_body.key and normalized_time == 0.0)
                    or (body.key == transfer.arrival_body.key and normalized_time == 1.0)
                ):
                    continue
                safety_factor = (
                    request.sun_min_distance_factor
                    if body.key == "sun"
                    else request.body_min_distance_factor
                )
                safe_distance = safety_factor * body.reference_radius_km
                relative_scaled = (
                    state[:3]
                    - ca.DM(
                        (body_positions[body.key] - position_origin_km)
                        / position_scale
                    )
                )
                distance_scaled = ca.sqrt(
                    ca.dot(relative_scaled, relative_scaled) + 1e-16
                )
                inequalities.append(distance_scaled - safe_distance / position_scale)

        for node_index, state in enumerate(states):
            add_state_path_constraints(state, node_index / element_count)

        for element in range(element_count):
            node_states = [states[element], *collocation_states[element]]
            for collocation_index in range(1, degree + 1):
                normalized_time = (
                    element + roots[collocation_index]
                ) / element_count
                collocation_state = collocation_states[element][
                    collocation_index - 1
                ]
                add_state_path_constraints(collocation_state, normalized_time)
                polynomial_derivative = sum(
                    (
                        coefficients[node_index, collocation_index]
                        * node_states[node_index]
                        for node_index in range(degree + 1)
                    ),
                    ca.MX.zeros(7, 1),
                )
                dynamics = self._dynamics(
                    collocation_state,
                    thrust_controls[element],
                    throttles[element],
                    commands[element] if commands else None,
                    transfer,
                    body_positions_at(normalized_time),
                    duration,
                    scales,
                    time_scale,
                    position_origin_km,
                    velocity_origin_km_s,
                    thrust_curve,
                    isp_curve,
                )
                equalities.append(step * dynamics - polynomial_derivative)
                equality_labels.append(
                    {
                        "kind": "collocation",
                        "element": element,
                        "collocation_point": collocation_index,
                    }
                )

            next_state = sum(
                (
                    continuity[node_index] * node_states[node_index]
                    for node_index in range(degree + 1)
                ),
                ca.MX.zeros(7, 1),
            )
            equalities.append(states[element + 1] - next_state)
            equality_labels.append({"kind": "continuity", "element": element})

            for fraction in PATH_CHECK_FRACTIONS:
                add_state_path_constraints(
                    polynomial_state(element, fraction),
                    (element + fraction) / element_count,
                )

        opti.subject_to(ca.vertcat(*equalities) == 0)
        opti.subject_to(ca.vertcat(*inequalities) >= 0)
        opti.minimize(-states[-1][6])

        opti.set_initial(arrival_phase, phase_seed)
        for node_index, state in enumerate(states):
            fraction = node_index / element_count
            state_seed = (
                scale_state(
                    lambert_seed.states_by_time[round(fraction, 14)]
                )
                if lambert_seed is not None
                else (1 - fraction) * start_scaled + fraction * end_scaled
            )
            opti.set_initial(
                state,
                state_seed,
            )
        for element in range(element_count):
            for collocation_index, state in enumerate(
                collocation_states[element],
                start=1,
            ):
                fraction = (element + roots[collocation_index]) / element_count
                state_seed = (
                    scale_state(
                        lambert_seed.states_by_time[round(fraction, 14)]
                    )
                    if lambert_seed is not None
                    else (1 - fraction) * start_scaled + fraction * end_scaled
                )
                opti.set_initial(
                    state,
                    state_seed,
                )
            direction_initial = (
                lambert_seed.directions[element]
                if lambert_seed is not None
                else direction_seed
            )
            activity_initial = (
                lambert_seed.activities[element]
                if lambert_seed is not None
                else activity_seed
            )
            opti.set_initial(
                thrust_controls[element],
                activity_initial * direction_initial,
            )
            opti.set_initial(throttles[element], activity_initial)
            if commands:
                command_initial = (
                    lambert_seed.commands[element]
                    if lambert_seed is not None
                    else 0.5
                )
                opti.set_initial(commands[element], command_initial)

        solver_options = {
            "print_time": False,
            "ipopt.print_level": 0,
            "ipopt.max_iter": request.max_iterations,
            "ipopt.nlp_scaling_method": "gradient-based",
            "ipopt.nlp_scaling_max_gradient": 10.0,
            "ipopt.tol": 1e-9,
            "ipopt.constr_viol_tol": FEASIBILITY_TOLERANCE,
            "ipopt.acceptable_tol": 1e-7,
        }
        opti.solver("ipopt", solver_options)
        try:
            solution = opti.solve()
        except RuntimeError as exc:
            stats = opti.stats()
            final_defects = self._final_defect_diagnostics(
                opti.debug.value,
                equalities,
                equality_labels,
                scales,
            )
            return None, {
                "initial_guess_index": guess_index,
                "solver_converged": False,
                "termination_status": str(
                    stats.get("return_status", "solver_exception")
                ),
                "iterations": int(stats.get("iter_count", 0)),
                "final_iteration": self._final_iteration_diagnostics(stats),
                "iteration_trace": self._iteration_trace(stats),
                "initial_guess_diagnostics": initial_guess_diagnostics,
                "final_defect_diagnostics": final_defects,
                "scaling": scaling,
                "error": str(exc),
                "feasible": False,
                "maximum_constraint_violation": None,
                "initial_guess_method": initial_guess_method,
                "initial_guess_fallback_reason": initial_guess_fallback_reason,
            }

        stats = solution.stats()
        final_defects = self._final_defect_diagnostics(
            solution.value,
            equalities,
            equality_labels,
            scales,
        )
        equality_values = self._evaluated_values(solution, equalities)
        inequality_values = self._evaluated_values(solution, inequalities)
        maximum_equality_residual = (
            float(np.max(np.abs(equality_values))) if equality_values.size else 0.0
        )
        minimum_inequality_margin = (
            float(np.min(inequality_values)) if inequality_values.size else 0.0
        )
        maximum_violation = max(
            maximum_equality_residual,
            max(0.0, -minimum_inequality_margin),
        )
        solver_converged = bool(stats.get("success", False))
        arrival_true_anomaly = float(solution.value(arrival_phase))
        target_state_value = np.asarray(
            solution.value(target_state(arrival_phase)),
            dtype=float,
        ).reshape(6)
        terminal_state_value = (
            np.asarray(solution.value(states[-1]), dtype=float).reshape(7)
            * scales
        )
        terminal_state_value[:3] += position_origin_km
        terminal_state_value[3:6] += velocity_origin_km_s
        target_position_value = (
            target_state_value[:3] * position_scale + position_origin_km
        )
        target_velocity_value = (
            target_state_value[3:6] * velocity_scale + velocity_origin_km_s
        )
        terminal_position_residual = float(
            np.linalg.norm(
                terminal_state_value[:3] - target_position_value
            )
        )
        terminal_velocity_residual = float(
            np.linalg.norm(
                terminal_state_value[3:6] - target_velocity_value
            )
        )
        minimum_mass = min(
            float(solution.value(state)[6]) * mass_scale
            for state, _, _ in path_checks
        )
        distance_report = self._minimum_distance_report(
            solution,
            path_checks,
            transfer.force_bodies,
            position_scale,
            position_origin_km,
            request,
        )
        minimum_distance_margin = min(
            distance_report["by_body_km"][body_key] - safe_distance
            for body_key, safe_distance in (
                distance_report["required_minimum_distance_km"].items()
            )
        )
        final_mass = float(terminal_state_value[6])
        maximum_throttle_slack = max(
            (
                float(solution.value(throttles[element]))
                - float(
                    np.linalg.norm(
                        np.asarray(
                            solution.value(thrust_controls[element]),
                            dtype=float,
                        )
                    )
                )
                for element in range(element_count)
            ),
            default=0.0,
        )
        feasible = (
            solver_converged
            and maximum_violation <= FEASIBILITY_TOLERANCE
            and terminal_position_residual <= 0.01
            and terminal_velocity_residual <= 1e-5
            and minimum_mass >= request.dry_mass_kg
            and minimum_distance_margin >= -1e-3
        )
        attempt = {
            "initial_guess_index": guess_index,
            "initial_guess_method": initial_guess_method,
            "initial_guess_fallback_reason": initial_guess_fallback_reason,
            "solver_converged": solver_converged,
            "termination_status": str(stats.get("return_status", "unknown")),
            "iterations": int(stats.get("iter_count", 0)),
            "final_iteration": self._final_iteration_diagnostics(stats),
            "iteration_trace": self._iteration_trace(stats),
            "initial_guess_diagnostics": initial_guess_diagnostics,
            "final_defect_diagnostics": final_defects,
            "scaling": scaling,
            "feasible": feasible,
            "maximum_constraint_violation": maximum_violation,
            "terminal_position_residual_km": terminal_position_residual,
            "terminal_velocity_residual_km_s": terminal_velocity_residual,
            "minimum_mass_kg": minimum_mass,
            "minimum_distance_margin_km": minimum_distance_margin,
            "maximum_throttle_slack": maximum_throttle_slack,
        }
        if not feasible:
            return None, attempt

        trajectory = self._build_trajectory(
            solution,
            transfer,
            states,
            collocation_states,
            thrust_controls,
            commands,
            roots,
            position_scale,
            position_origin_km,
            velocity_origin_km_s,
            velocity_scale,
            mass_scale,
            duration,
            element_count,
        )
        control_history = self._build_control_history(
            solution,
            transfer.propulsion,
            thrust_controls,
            commands,
            duration,
            element_count,
        )
        candidate = {
            "attempt": attempt,
            "feasible": feasible,
            "final_mass_kg": final_mass,
            "arrival_true_anomaly_deg": degrees(arrival_true_anomaly) % 360,
            "maximum_constraint_violation": maximum_violation,
            "minimum_distance": distance_report,
            "trajectory": trajectory,
            "control_history": control_history,
        }
        return candidate, attempt

    def _initial_guess_diagnostics(
        self,
        request: TransferOptimizationRequest,
        transfer: PreparedTransfer,
        method: str,
        lambert_seed: LambertCollocationSeed | None,
        target_seed: np.ndarray,
        arrival_phase: float,
        target_semimajor_axis: float,
        element_count: int,
        roots: list[float],
        coefficients: np.ndarray,
        fallback_direction: np.ndarray,
        fallback_activity: float,
        body_positions_at: Callable[[float], dict[str, np.ndarray]],
    ) -> dict[str, Any]:
        duration = transfer.end_et - transfer.start_et
        target_state = np.concatenate(
            (target_seed, [request.initial_mass_kg])
        )

        def state_at(normalized_time: float) -> np.ndarray:
            time_key = round(float(normalized_time), 14)
            if lambert_seed is not None:
                return lambert_seed.states_by_time[time_key]
            start_state = transfer.departure_state
            return (
                (1.0 - normalized_time) * start_state
                + normalized_time * target_state
            )

        def control_at(element: int) -> tuple[np.ndarray, float, float | None]:
            if lambert_seed is not None:
                direction = lambert_seed.directions[element]
                activity = lambert_seed.activities[element]
                command = (
                    lambert_seed.commands[element]
                    if isinstance(
                        transfer.propulsion,
                        VariablePerformanceEngine,
                    )
                    else None
                )
                return direction, activity, command
            command = (
                0.5
                if isinstance(transfer.propulsion, VariablePerformanceEngine)
                else None
            )
            return fallback_direction, fallback_activity, command

        maximum_position_defect = 0.0
        maximum_velocity_defect = 0.0
        maximum_mass_defect = 0.0
        defect_locations: dict[str, dict[str, Any] | None] = {
            "position": None,
            "velocity": None,
            "mass": None,
        }
        maximum_thrust_violation = 0.0
        maximum_direction_norm_residual = 0.0
        maximum_thrust_control_norm = 0.0
        maximum_activity_violation = 0.0
        maximum_command_violation = 0.0
        minimum_mass = float("inf")
        for element in range(element_count):
            element_start = element / element_count
            node_states = [
                state_at(element_start),
                *(
                    state_at(
                        (element + roots[collocation_index]) / element_count
                    )
                    for collocation_index in range(1, len(roots))
                ),
            ]
            direction, activity, command = control_at(element)
            maximum_direction_norm_residual = max(
                maximum_direction_norm_residual,
                abs(float(np.linalg.norm(direction)) - 1.0),
            )
            maximum_thrust_control_norm = max(
                maximum_thrust_control_norm,
                float(np.linalg.norm(activity * direction)),
            )
            performance = transfer.propulsion.operating_point(command)
            maximum_activity_violation = max(
                maximum_activity_violation,
                max(0.0, -activity, activity - 1.0),
            )
            if command is not None:
                maximum_command_violation = max(
                    maximum_command_violation,
                    max(0.0, -command, command - 1.0),
                )
            maximum_thrust_violation = max(
                maximum_thrust_violation,
                max(
                    0.0,
                    activity * performance.thrust_newtons
                    - performance.thrust_newtons,
                    -activity * performance.thrust_newtons,
                ),
            )

            for collocation_index in range(1, len(roots)):
                normalized_time = (
                    element + roots[collocation_index]
                ) / element_count
                collocation_state = node_states[collocation_index]
                polynomial_derivative = sum(
                    (
                        coefficients[node_index, collocation_index]
                        * node_states[node_index]
                        for node_index in range(len(roots))
                    ),
                    np.zeros(7),
                )
                position = collocation_state[:3]
                acceleration = np.zeros(3)
                body_positions = body_positions_at(normalized_time)
                for body in transfer.force_bodies:
                    relative = position - body_positions[body.key]
                    distance_squared = float(np.dot(relative, relative)) + 1e-12
                    acceleration -= (
                        body.gravitational_parameter_km3_s2
                        * relative
                        / (distance_squared * np.sqrt(distance_squared))
                    )
                acceleration += (
                    activity
                    * performance.thrust_newtons
                    / (collocation_state[6] * 1000.0)
                    * direction
                )
                mass_flow = -activity * performance.thrust_newtons / (
                    performance.specific_impulse_seconds
                    * STANDARD_GRAVITY_M_S2
                )
                physical_derivative = np.concatenate(
                    (
                        collocation_state[3:6],
                        acceleration,
                        [mass_flow],
                    )
                )
                defect = (
                    duration / element_count * physical_derivative
                    - polynomial_derivative
                )
                position_defect = float(np.linalg.norm(defect[:3]))
                velocity_defect = float(np.linalg.norm(defect[3:6]))
                mass_defect = abs(float(defect[6]))
                if position_defect > maximum_position_defect:
                    maximum_position_defect = position_defect
                    defect_locations["position"] = {
                        "element": element,
                        "collocation_point": collocation_index,
                        "component": f"r{int(np.argmax(np.abs(defect[:3])))}",
                    }
                if velocity_defect > maximum_velocity_defect:
                    maximum_velocity_defect = velocity_defect
                    defect_locations["velocity"] = {
                        "element": element,
                        "collocation_point": collocation_index,
                        "component": f"v{int(np.argmax(np.abs(defect[3:6])))}",
                    }
                if mass_defect > maximum_mass_defect:
                    maximum_mass_defect = mass_defect
                    defect_locations["mass"] = {
                        "element": element,
                        "collocation_point": collocation_index,
                        "component": "mass",
                    }
                minimum_mass = min(minimum_mass, float(collocation_state[6]))

        initial_state = state_at(0.0)
        terminal_state = state_at(1.0)
        target_at_phase = self.target_state_numeric(
            transfer,
            target_semimajor_axis,
            arrival_phase,
        )
        minimum_mass = min(
            minimum_mass,
            *(
                float(state_at(index / element_count)[6])
                for index in range(element_count + 1)
            ),
        )
        return {
            "method": method,
            "maximum_position_defect_km": maximum_position_defect,
            "maximum_velocity_defect_km_s": maximum_velocity_defect,
            "maximum_mass_defect_kg": maximum_mass_defect,
            "maximum_defect_location": defect_locations,
            "initial_position_residual_km": float(
                np.linalg.norm(initial_state[:3] - transfer.departure_state[:3])
            ),
            "initial_velocity_residual_km_s": float(
                np.linalg.norm(initial_state[3:6] - transfer.departure_state[3:6])
            ),
            "terminal_position_residual_km": float(
                np.linalg.norm(terminal_state[:3] - target_at_phase[:3])
            ),
            "terminal_velocity_residual_km_s": float(
                np.linalg.norm(terminal_state[3:6] - target_at_phase[3:6])
            ),
            "maximum_thrust_bound_violation_newtons": maximum_thrust_violation,
            "maximum_thrust_direction_norm_residual": (
                maximum_direction_norm_residual
            ),
            "maximum_thrust_control_norm": maximum_thrust_control_norm,
            "maximum_activity_bound_violation": maximum_activity_violation,
            "maximum_operating_command_bound_violation": maximum_command_violation,
            "dry_mass_violation_kg": max(
                0.0,
                request.dry_mass_kg - minimum_mass,
            ),
            "minimum_seed_mass_kg": minimum_mass,
        }

    def _build_neighboring_grid_seed(
        self,
        transfer: PreparedTransfer,
        target_semimajor_axis: float,
        element_count: int,
        roots: list[float],
        result: dict[str, Any],
    ) -> LambertCollocationSeed | None:
        trajectory = result.get("trajectory")
        control_history = result.get("control_history")
        arrival_phase_result = result.get("arrival_phase")
        if (
            not isinstance(trajectory, list)
            or len(trajectory) < 2
            or not isinstance(control_history, list)
            or not control_history
            or not isinstance(arrival_phase_result, dict)
        ):
            return None
        try:
            phase = float(arrival_phase_result["true_anomaly_deg"]) * np.pi / 180
            if not isfinite(phase):
                return None
            phase %= 2 * np.pi
            samples = sorted(
                (
                    float(item["elapsed_seconds"]),
                    np.asarray(
                        [
                            *item["position_km"],
                            *item["velocity_km_s"],
                            item["mass_kg"],
                        ],
                        dtype=float,
                    ),
                )
                for item in trajectory
                if isinstance(item, dict)
            )
            if len(samples) < 2 or samples[-1][0] <= 0:
                return None
            sample_times = np.asarray(
                [sample[0] / samples[-1][0] for sample in samples], dtype=float
            )
            if (
                not np.all(np.isfinite(sample_times))
                or np.any(np.diff(sample_times) <= 0)
            ):
                return None
            sample_states = np.asarray([sample[1] for sample in samples])
            if sample_states.shape[1] != 7 or not np.all(np.isfinite(sample_states)):
                return None

            first_state = sample_states[0]
            position_delta = transfer.departure_state[:3] - first_state[:3]
            velocity_delta = transfer.departure_state[3:6] - first_state[3:6]

            def interpolate_state(fraction: float) -> np.ndarray:
                values = np.asarray(
                    [
                        np.interp(fraction, sample_times, sample_states[:, index])
                        for index in range(7)
                    ],
                    dtype=float,
                )
                values[:3] += position_delta
                values[3:6] += velocity_delta
                if fraction <= 0:
                    return transfer.departure_state.copy()
                if fraction >= 1:
                    target = self.target_state_numeric(
                        transfer,
                        target_semimajor_axis,
                        phase,
                    )
                    return np.concatenate((target, [values[6]]))
                return values

            normalized_times = {
                round(index / element_count, 14)
                for index in range(element_count + 1)
            }
            normalized_times.update(
                round((element + roots[collocation_index]) / element_count, 14)
                for element in range(element_count)
                for collocation_index in range(1, len(roots))
            )
            states = {
                time_value: interpolate_state(time_value)
                for time_value in normalized_times
            }

            directions: list[np.ndarray] = []
            activities: list[float] = []
            commands: list[float] = []
            for element in range(element_count):
                source_index = min(
                    int((element + 0.5) * len(control_history) / element_count),
                    len(control_history) - 1,
                )
                control = control_history[source_index]
                if not isinstance(control, dict):
                    return None
                direction = np.asarray(control["thrust_direction"], dtype=float)
                if direction.shape != (3,) or not np.all(np.isfinite(direction)):
                    return None
                activity = float(control["engine_activity_fraction"])
                if not isfinite(activity):
                    return None
                activity = float(np.clip(activity, 0.0, 1.0))
                directions.append(
                    self._unit_direction(
                        direction,
                        np.array([1.0, 0.0, 0.0]),
                    )
                )
                activities.append(activity)
                command = control.get("operating_command")
                commands.append(
                    float(np.clip(command, 0.0, 1.0))
                    if isinstance(command, (int, float)) and isfinite(command)
                    else 0.5
                )
            return LambertCollocationSeed(
                arrival_phase=phase,
                states_by_time=states,
                directions=tuple(directions),
                activities=tuple(activities),
                commands=tuple(commands),
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            return None

    def _build_lambert_collocation_seed(
        self,
        request: TransferOptimizationRequest,
        transfer: PreparedTransfer,
        target_semimajor_axis: float,
        element_count: int,
        roots: list[float],
    ) -> LambertCollocationSeed:
        duration = transfer.end_et - transfer.start_et
        if transfer.departure_body.key == transfer.arrival_body.key:
            raise LambertError(
                "Lambert body-center initialization is not used for same-body transfers"
            )
        departure_body_state = self.ephemeris.state_at_et(
            transfer.start_et,
            transfer.departure_body.key,
        )
        sun_departure_state = self.ephemeris.state_at_et(
            transfer.start_et,
            "sun",
        )
        sun_arrival_state = self.ephemeris.state_at_et(
            transfer.end_et,
            "sun",
        )
        departure_position_heliocentric = (
            np.asarray(departure_body_state["position_km"], dtype=float)
            - np.asarray(sun_departure_state["position_km"], dtype=float)
        )
        arrival_position_heliocentric = (
            transfer.arrival_body_position_km
            - np.asarray(sun_arrival_state["position_km"], dtype=float)
        )
        sun = self.ephemeris.get_body("sun")
        lambert = solve_lambert_zero_revolution(
            departure_position_heliocentric,
            arrival_position_heliocentric,
            duration,
            sun.gravitational_parameter_km3_s2,
        )

        normalized_times = sorted(
            {
                round(node_index / element_count, 14)
                for node_index in range(element_count + 1)
            }
            | {
                round((element + roots[collocation_index]) / element_count, 14)
                for element in range(element_count)
                for collocation_index in range(1, len(roots))
            }
        )
        reference_relative_states = propagate_two_body(
            departure_position_heliocentric,
            lambert.departure_velocity_km_s,
            np.asarray(normalized_times, dtype=float) * duration,
            sun.gravitational_parameter_km3_s2,
        )
        reference_states = []
        for index, normalized_time in enumerate(normalized_times):
            sun_state = self.ephemeris.state_at_et(
                transfer.start_et + duration * normalized_time,
                "sun",
            )
            sun_barycentric_state = np.concatenate(
                (
                    np.asarray(sun_state["position_km"], dtype=float),
                    np.asarray(sun_state["velocity_km_s"], dtype=float),
                )
            )
            reference_states.append(
                reference_relative_states[index] + sun_barycentric_state
            )
        reference_states = np.asarray(reference_states, dtype=float)
        lambert_arrival_velocity_barycentric = (
            reference_states[-1, 3:]
        )
        phase_candidates = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        target_candidates = [
            self.target_state_numeric(
                transfer,
                target_semimajor_axis,
                float(phase),
            )
            for phase in phase_candidates
        ]
        phase_index = int(
            np.argmin(
                [
                    np.linalg.norm(
                        candidate[3:] - lambert_arrival_velocity_barycentric
                    )
                    for candidate in target_candidates
                ]
            )
        )
        arrival_phase = float(phase_candidates[phase_index])
        target_state = target_candidates[phase_index]

        departure_delta_v = (
            reference_states[0, 3:] - transfer.departure_state[3:6]
        )
        arrival_delta_v = (
            target_state[3:6] - lambert_arrival_velocity_barycentric
        )
        command = None
        if isinstance(transfer.propulsion, VariablePerformanceEngine):
            performance_points = transfer.propulsion.points
            command_index = max(
                range(len(performance_points)),
                key=lambda index: performance_points[index].thrust_newtons,
            )
            command = command_index / (len(performance_points) - 1)
        performance = transfer.propulsion.operating_point(command)
        mass_flow_rate = (
            performance.thrust_newtons
            / (performance.specific_impulse_seconds * STANDARD_GRAVITY_M_S2)
        )
        element_duration = duration / element_count

        def estimated_burn_duration(delta_v_km_s: np.ndarray, mass_kg: float) -> float:
            delta_v_m_s = float(np.linalg.norm(delta_v_km_s)) * 1000.0
            if delta_v_m_s <= 1e-9:
                return 0.0
            final_mass = mass_kg * np.exp(
                -delta_v_m_s
                / (
                    performance.specific_impulse_seconds
                    * STANDARD_GRAVITY_M_S2
                )
            )
            return (mass_kg - final_mass) / mass_flow_rate

        departure_burn_duration = min(
            estimated_burn_duration(
                departure_delta_v,
                request.initial_mass_kg,
            ),
            0.35 * duration,
        )
        estimated_departure_mass = max(
            request.dry_mass_kg,
            request.initial_mass_kg
            - mass_flow_rate * departure_burn_duration,
        )
        arrival_burn_duration = min(
            estimated_burn_duration(arrival_delta_v, estimated_departure_mass),
            0.35 * duration,
        )
        total_burn_duration = departure_burn_duration + arrival_burn_duration
        if total_burn_duration > 0.7 * duration:
            scale = 0.7 * duration / total_burn_duration
            departure_burn_duration *= scale
            arrival_burn_duration *= scale

        activities: list[float] = []
        directions: list[np.ndarray] = []
        departure_direction = self._unit_direction(
            departure_delta_v,
            transfer.departure_state[3:6],
        )
        arrival_direction = self._unit_direction(
            arrival_delta_v,
            lambert_arrival_velocity_barycentric,
        )
        for element in range(element_count):
            interval_start = element * element_duration
            interval_end = (element + 1) * element_duration
            departure_active = max(
                0.0,
                min(interval_end, departure_burn_duration) - interval_start,
            )
            arrival_start = duration - arrival_burn_duration
            arrival_active = max(
                0.0,
                interval_end - max(interval_start, arrival_start),
            )
            activity = min(
                1.0,
                (departure_active + arrival_active) / element_duration,
            )
            activities.append(activity)
            if arrival_active > 0:
                directions.append(arrival_direction)
            elif departure_active > 0:
                directions.append(departure_direction)
            else:
                directions.append(departure_direction)

        requested_propellant = (
            mass_flow_rate
            * element_duration
            * sum(activities)
        )
        available_propellant = max(
            0.0,
            request.initial_mass_kg - request.dry_mass_kg,
        )
        if requested_propellant > available_propellant and requested_propellant > 0:
            activity_scale = (
                available_propellant / requested_propellant
            ) * (1.0 - 1e-12)
            activities = [
                activity * activity_scale for activity in activities
            ]

        commands = tuple(
            float(command) if command is not None else 0.0
            for _ in range(element_count)
        )

        # The Lambert path supplies only the reference geometry used to
        # estimate the controls. Seed states come from propagation under the
        # actual ephemeris-driven n-body and finite-thrust equations.
        states_by_time: dict[float, np.ndarray] = {
            0.0: transfer.departure_state.copy()
        }
        current_state = transfer.departure_state.copy()
        requested_times = np.asarray(normalized_times, dtype=float) * duration
        for element in range(element_count):
            interval_start = element * element_duration
            interval_end = (element + 1) * element_duration
            sample_times = sorted(
                {
                    interval_start,
                    interval_end,
                    *(
                        float(time_value)
                        for time_value in requested_times
                        if interval_start < time_value < interval_end
                    ),
                }
            )
            activity = activities[element]
            direction = directions[element]
            operating_command = (
                commands[element]
                if isinstance(transfer.propulsion, VariablePerformanceEngine)
                else None
            )
            operating_point = transfer.propulsion.operating_point(
                operating_command
            )

            def physical_dynamics(elapsed: float, state: np.ndarray) -> np.ndarray:
                acceleration = np.zeros(3, dtype=float)
                epoch = transfer.start_et + elapsed
                for body in transfer.force_bodies:
                    body_position = np.asarray(
                        self.ephemeris.state_at_et(epoch, body.key)["position_km"],
                        dtype=float,
                    )
                    relative = state[:3] - body_position
                    distance_squared = float(np.dot(relative, relative)) + 1e-12
                    acceleration -= (
                        body.gravitational_parameter_km3_s2
                        * relative
                        / (distance_squared * np.sqrt(distance_squared))
                    )
                acceleration += (
                    activity
                    * operating_point.thrust_newtons
                    / (1000.0 * state[6])
                    * direction
                )
                mass_flow = -activity * operating_point.thrust_newtons / (
                    operating_point.specific_impulse_seconds
                    * STANDARD_GRAVITY_M_S2
                )
                return np.concatenate((state[3:6], acceleration, [mass_flow]))

            propagated = solve_ivp(
                physical_dynamics,
                (interval_start, interval_end),
                current_state,
                method="DOP853",
                t_eval=sample_times,
                rtol=1e-10,
                atol=np.array([1e-3] * 3 + [1e-9] * 3 + [1e-7]),
                max_step=element_duration / 8.0,
            )
            if not propagated.success or propagated.y.shape[1] != len(sample_times):
                raise LambertError(
                    f"N-body finite-thrust seed propagation failed in element {element}: "
                    f"{propagated.message}"
                )
            current_state = propagated.y[:, -1].copy()
            for sample_time, sample_state in zip(sample_times, propagated.y.T):
                normalized_time = round(sample_time / duration, 14)
                states_by_time[normalized_time] = sample_state.copy()

        return LambertCollocationSeed(
            arrival_phase=arrival_phase,
            states_by_time=states_by_time,
            directions=tuple(directions),
            activities=tuple(activities),
            commands=commands,
        )

    @staticmethod
    def _unit_direction(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vector))
        if norm > 1e-12:
            return vector / norm
        fallback_norm = float(np.linalg.norm(fallback))
        if fallback_norm > 1e-12:
            return fallback / fallback_norm
        return np.array([1.0, 0.0, 0.0])

    def _dynamics(
        self,
        state: Any,
        thrust_control: Any,
        throttle: Any,
        command: Any,
        transfer: PreparedTransfer,
        body_positions: dict[str, np.ndarray],
        duration: float,
        scales: np.ndarray,
        time_scale: float,
        position_origin_km: np.ndarray,
        velocity_origin_km_s: np.ndarray,
        thrust_curve: Any,
        isp_curve: Any,
    ) -> Any:
        position_scale = scales[0]
        mass_scale = scales[6]
        position = ca.DM(position_origin_km) + position_scale * state[:3]
        acceleration = ca.MX.zeros(3, 1)
        for body in transfer.force_bodies:
            relative = position - ca.DM(body_positions[body.key])
            distance_squared = ca.dot(relative, relative) + 1e-12
            acceleration -= (
                body.gravitational_parameter_km3_s2
                * relative
                / (distance_squared * ca.sqrt(distance_squared))
            )

        if isinstance(transfer.propulsion, ConstantPerformanceEngine):
            thrust = transfer.propulsion.thrust_newtons
            specific_impulse = transfer.propulsion.specific_impulse_seconds
        else:
            if command is None or thrust_curve is None or isp_curve is None:
                raise ValueError("Variable engine dynamics require an operating command")
            thrust = thrust_curve(command)
            specific_impulse = isp_curve(command)
        acceleration += (
            thrust
            / (mass_scale * state[6] * 1000.0)
            * thrust_control
        )
        mass_flow = -throttle * thrust / (
            specific_impulse * STANDARD_GRAVITY_M_S2
        )
        duration_scaled = duration / time_scale
        return ca.vertcat(
            duration_scaled
            * (
                state[3:6]
                + ca.DM(velocity_origin_km_s) / scales[3]
            ),
            duration_scaled
            * acceleration
            * time_scale**2
            / position_scale,
            duration_scaled * mass_flow * time_scale / mass_scale,
        )

    def _build_trajectory(
        self,
        solution: Any,
        transfer: PreparedTransfer,
        states: list[Any],
        collocation_states: list[list[Any]],
        thrust_controls: list[Any],
        commands: list[Any],
        roots: list[float],
        position_scale: float,
        position_origin_km: np.ndarray,
        velocity_origin_km_s: np.ndarray,
        velocity_scale: float,
        mass_scale: float,
        duration: float,
        element_count: int,
    ) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        for element in range(element_count):
            node_values = [
                np.asarray(solution.value(states[element]), dtype=float).reshape(7),
                *[
                    np.asarray(solution.value(state), dtype=float).reshape(7)
                    for state in collocation_states[element]
                ],
            ]
            thrust_control = np.asarray(
                solution.value(thrust_controls[element]), dtype=float
            ).reshape(3)
            activity = float(np.linalg.norm(thrust_control))
            direction = (
                thrust_control / activity
                if activity > 1e-12
                else np.zeros(3, dtype=float)
            )
            command = (
                float(np.clip(solution.value(commands[element]), 0.0, 1.0))
                if commands
                else None
            )
            performance = transfer.propulsion.operating_point(command)
            for fraction in (0.0, *PATH_CHECK_FRACTIONS):
                basis = self._lagrange_values(roots, fraction)
                state_value = sum(
                    (
                        basis[index] * node_values[index]
                        for index in range(len(node_values))
                    ),
                    np.zeros(7),
                )
                elapsed = duration * (element + fraction) / element_count
                samples.append(
                    {
                        "elapsed_seconds": elapsed,
                        "et_seconds": transfer.start_et + elapsed,
                        "position_km": (
                            state_value[:3] * position_scale
                            + position_origin_km
                        ).tolist(),
                        "velocity_km_s": (
                            state_value[3:6] * velocity_scale
                            + velocity_origin_km_s
                        ).tolist(),
                        "mass_kg": float(state_value[6] * mass_scale),
                        "thrust_newtons": activity * performance.thrust_newtons,
                        "specific_impulse_seconds": (
                            performance.specific_impulse_seconds
                        ),
                        "thrust_direction": direction.tolist(),
                        "engine_activity_fraction": activity,
                        "operating_command": command,
                    }
                )

        final_state = np.asarray(
            solution.value(states[-1]), dtype=float
        ).reshape(7)
        final_element = element_count - 1
        final_thrust_control = np.asarray(
            solution.value(thrust_controls[final_element]), dtype=float
        ).reshape(3)
        final_activity = float(np.linalg.norm(final_thrust_control))
        final_direction = (
            final_thrust_control / final_activity
            if final_activity > 1e-12
            else np.zeros(3, dtype=float)
        )
        final_command = (
            float(np.clip(solution.value(commands[final_element]), 0.0, 1.0))
            if commands
            else None
        )
        final_performance = transfer.propulsion.operating_point(final_command)
        samples.append(
            {
                "elapsed_seconds": duration,
                "et_seconds": transfer.end_et,
                "position_km": (
                    final_state[:3] * position_scale + position_origin_km
                ).tolist(),
                "velocity_km_s": (
                    final_state[3:6] * velocity_scale
                    + velocity_origin_km_s
                ).tolist(),
                "mass_kg": float(final_state[6] * mass_scale),
                "thrust_newtons": (
                    final_activity * final_performance.thrust_newtons
                ),
                "specific_impulse_seconds": (
                    final_performance.specific_impulse_seconds
                ),
                "thrust_direction": final_direction.tolist(),
                "engine_activity_fraction": final_activity,
                "operating_command": final_command,
            }
        )
        return samples

    def _build_control_history(
        self,
        solution: Any,
        propulsion: PropulsionModel,
        thrust_controls: list[Any],
        commands: list[Any],
        duration: float,
        element_count: int,
    ) -> list[dict[str, Any]]:
        controls: list[dict[str, Any]] = []
        element_duration = duration / element_count
        for element in range(element_count):
            thrust_control = np.asarray(
                solution.value(thrust_controls[element]),
                dtype=float,
            ).reshape(3)
            activity = float(np.linalg.norm(thrust_control))
            command = (
                float(np.clip(solution.value(commands[element]), 0.0, 1.0))
                if commands
                else None
            )
            performance = propulsion.operating_point(command)
            direction = (
                thrust_control / activity
                if activity > 1e-12
                else np.zeros(3, dtype=float)
            )
            controls.append(
                {
                    "start_seconds": element * element_duration,
                    "end_seconds": (element + 1) * element_duration,
                    "thrust_newtons": activity * performance.thrust_newtons,
                    "specific_impulse_seconds": (
                        performance.specific_impulse_seconds
                    ),
                    "thrust_direction": direction.tolist(),
                    "engine_activity_fraction": activity,
                    "operating_command": command,
                }
            )
        return controls

    def _minimum_distance_report(
        self,
        solution: Any,
        path_checks: list[tuple[Any, float, dict[str, np.ndarray]]],
        force_bodies: tuple[Body, ...],
        position_scale: float,
        position_origin_km: np.ndarray,
        request: TransferOptimizationRequest,
    ) -> dict[str, Any]:
        minimum_by_body = {body.key: float("inf") for body in force_bodies}
        for state, normalized_time, body_positions in path_checks:
            position = (
                np.asarray(solution.value(state), dtype=float).reshape(7)[:3]
                * position_scale
                + position_origin_km
            )
            for body in force_bodies:
                if (
                    (body.key == self.ephemeris.get_body(request.departure_body).key
                     and normalized_time == 0.0)
                    or (body.key == self.ephemeris.get_body(request.arrival_body).key
                        and normalized_time == 1.0)
                ):
                    continue
                distance = float(
                    np.linalg.norm(position - body_positions[body.key])
                )
                minimum_by_body[body.key] = min(
                    minimum_by_body[body.key],
                    distance,
                )
        limits = {
            body.key: (
                request.sun_min_distance_factor
                if body.key == "sun"
                else request.body_min_distance_factor
            )
            * body.reference_radius_km
            for body in force_bodies
        }
        limiting_body = min(minimum_by_body, key=minimum_by_body.get)
        return {
            "minimum_distance_km": minimum_by_body[limiting_body],
            "limiting_body": limiting_body,
            "by_body_km": minimum_by_body,
            "required_minimum_distance_km": limits,
        }

    @staticmethod
    def target_state_numeric(
        transfer: PreparedTransfer,
        semimajor_axis: float,
        phase: float,
    ) -> np.ndarray:
        eccentricity = transfer.target_orbit.eccentricity
        semilatus_rectum = semimajor_axis * (1 - eccentricity**2)
        radius = semilatus_rectum / (1 + eccentricity * np.cos(phase))
        perifocal_position = radius * np.array(
            (np.cos(phase), np.sin(phase), 0.0)
        )
        perifocal_velocity = np.sqrt(
            transfer.arrival_body.gravitational_parameter_km3_s2
            / semilatus_rectum
        ) * np.array(
            (-np.sin(phase), eccentricity + np.cos(phase), 0.0)
        )
        rotation = perifocal_transform(
            transfer.target_orbit.inclination_deg,
            transfer.target_orbit.raan_deg,
            transfer.target_orbit.argument_of_periapsis_deg,
        )
        return np.concatenate(
            (
                transfer.arrival_body_position_km
                + rotation @ perifocal_position,
                transfer.arrival_body_velocity_km_s
                + rotation @ perifocal_velocity,
            )
        )

    @staticmethod
    def _evaluated_values(solution: Any, expressions: list[Any]) -> np.ndarray:
        if not expressions:
            return np.array([], dtype=float)
        return np.concatenate(
            [
                np.asarray(solution.value(expression), dtype=float).reshape(-1)
                for expression in expressions
            ]
        )

    @staticmethod
    def _iteration_trace(
        stats: dict[str, Any],
        limit: int = 50,
    ) -> list[dict[str, int | float | None]]:
        iteration_stats = stats.get("iterations")
        if not isinstance(iteration_stats, dict):
            return []

        names = {
            "objective": "obj",
            "inf_pr": "inf_pr",
            "inf_du": "inf_du",
            "mu": "mu",
            "alpha_pr": "alpha_pr",
            "alpha_du": "alpha_du",
        }
        series: dict[str, np.ndarray] = {}
        for label, key in names.items():
            try:
                series[label] = np.asarray(
                    iteration_stats.get(key, []), dtype=float
                ).reshape(-1)
            except (TypeError, ValueError):
                series[label] = np.array([], dtype=float)
        count = max((values.size for values in series.values()), default=0)
        start = max(0, count - limit)

        def value(label: str, index: int) -> float | None:
            values = series[label]
            if index >= values.size or not isfinite(values[index]):
                return None
            return float(values[index])

        trace = []
        for index in range(start, count):
            mu = value("mu", index)
            trace.append(
                {
                    "iteration": index,
                    "objective": value("objective", index),
                    "inf_pr": value("inf_pr", index),
                    "inf_du": value("inf_du", index),
                    "lg(mu)": log10(mu) if mu is not None and mu > 0 else None,
                    "alpha_pr": value("alpha_pr", index),
                    "alpha_du": value("alpha_du", index),
                }
            )
        return trace

    @staticmethod
    def _final_iteration_diagnostics(
        stats: dict[str, Any],
    ) -> dict[str, float | None]:
        iteration_stats = stats.get("iterations")
        if not isinstance(iteration_stats, dict):
            iteration_stats = {}

        def last_value(name: str) -> float | None:
            values = iteration_stats.get(name)
            if values is None:
                return None
            try:
                numeric_values = np.asarray(values, dtype=float).reshape(-1)
            except (TypeError, ValueError):
                return None
            if numeric_values.size == 0 or not isfinite(numeric_values[-1]):
                return None
            return float(numeric_values[-1])

        mu = last_value("mu")
        return {
            "inf_pr": last_value("inf_pr"),
            "inf_du": last_value("inf_du"),
            "objective": last_value("obj"),
            "lg(mu)": log10(mu) if mu is not None and mu > 0 else None,
            "alpha_pr": last_value("alpha_pr"),
            "alpha_du": last_value("alpha_du"),
        }

    @staticmethod
    def _final_defect_diagnostics(
        value_of: Callable[[Any], Any],
        equalities: list[Any],
        labels: list[dict[str, Any]],
        scales: np.ndarray,
    ) -> dict[str, Any]:
        """Locate the worst equality residuals of an iterate, scaled and physical."""
        component_names = ("r0", "r1", "r2", "v0", "v1", "v2", "mass")
        groups = {
            "position": (range(0, 3), "km"),
            "velocity": (range(3, 6), "km/s"),
            "mass": (range(6, 7), "kg"),
        }
        worst: dict[str, dict[str, Any]] = {}
        maximum_scaled = 0.0
        maximum_scaled_location: dict[str, Any] | None = None
        for expression, raw_label in zip(equalities, labels):
            row_units = raw_label.get("_row_units")
            label = {
                key: value
                for key, value in raw_label.items()
                if not key.startswith("_")
            }
            try:
                values = np.asarray(value_of(expression), dtype=float).reshape(-1)
            except (RuntimeError, ValueError):
                return {"available": False}
            for component, scaled_value in enumerate(values):
                magnitude = abs(float(scaled_value))
                if magnitude > maximum_scaled:
                    maximum_scaled = magnitude
                    maximum_scaled_location = {
                        **label,
                        "component": component_names[component],
                    }
                for group, (components, unit) in groups.items():
                    if component not in components:
                        continue
                    physical = magnitude * float(
                        row_units[component]
                        if row_units is not None
                        else scales[component]
                    )
                    if physical > worst.get(group, {}).get("physical", -1.0):
                        worst[group] = {
                            **label,
                            "component": component_names[component],
                            "scaled": magnitude,
                            "physical": physical,
                            "unit": unit,
                        }
        return {
            "available": True,
            "maximum_scaled_residual": maximum_scaled,
            "maximum_scaled_location": maximum_scaled_location,
            "worst_by_quantity": worst,
        }

    @staticmethod
    def _lagrange_values(roots: list[float], point: float) -> list[float]:
        values: list[float] = []
        for basis_index, basis_root in enumerate(roots):
            value = 1.0
            for root_index, root in enumerate(roots):
                if root_index != basis_index:
                    value *= (point - root) / (basis_root - root)
            values.append(value)
        return values

    @staticmethod
    def _collocation_coefficients(
        roots: list[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        degree = len(roots) - 1
        coefficients = np.zeros((degree + 1, degree + 1), dtype=float)
        continuity = np.zeros(degree + 1, dtype=float)
        for basis_index, basis_root in enumerate(roots):
            polynomial = np.poly1d([1.0])
            for root_index, root in enumerate(roots):
                if root_index != basis_index:
                    polynomial *= np.poly1d([1.0, -root]) / (basis_root - root)
            derivative = np.polyder(polynomial)
            continuity[basis_index] = float(polynomial(1.0))
            for collocation_index in range(1, degree + 1):
                coefficients[basis_index, collocation_index] = float(
                    derivative(roots[collocation_index])
                )
        return coefficients, continuity
