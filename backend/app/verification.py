from __future__ import annotations

import importlib
from collections.abc import Callable
from math import ceil, isfinite, radians
from typing import Any

import numpy as np

from app.ephemeris import EphemerisService
from app.optimization import PreparedTransfer, TransferOptimizer
from app.propulsion import STANDARD_GRAVITY_M_S2
from app.schemas import TrajectoryVerificationRequest


class TrajectoryVerifier:
    def __init__(
        self,
        ephemeris: EphemerisService,
        optimizer: TransferOptimizer,
    ) -> None:
        self.ephemeris = ephemeris
        self.optimizer = optimizer

    @staticmethod
    def ensure_tudat_available() -> None:
        for module_name in (
            "tudatpy.dynamics.environment_setup",
            "tudatpy.dynamics.propagation_setup",
            "tudatpy.dynamics.simulator",
            "tudatpy.interface.spice",
        ):
            importlib.import_module(module_name)

    def verify(self, request: TrajectoryVerificationRequest) -> dict[str, Any]:
        result = request.optimization_result
        optimization_status = result.get(
            "optimization_status",
            result.get("status", "unknown"),
        )
        if (
            result.get("status") != "optimized"
            or not isinstance(result.get("feasibility"), dict)
            or not result["feasibility"].get("passed")
        ):
            return {
                "status": "not_eligible",
                "optimization_status": optimization_status,
                "verification_status": "not_eligible",
                "reason": "Only feasible, optimized trajectories can be verified.",
            }

        transfer = self.optimizer.prepare_transfer(request.optimization_request)
        controls = self._validated_controls(request, transfer, result)
        trajectory = self._validated_trajectory(result, transfer)
        duration = transfer.end_et - transfer.start_et
        segment_ends = np.asarray(
            [control["end_seconds"] for control in controls],
            dtype=float,
        )
        segment_starts = np.asarray(
            [control["start_seconds"] for control in controls],
            dtype=float,
        )
        segment_start_masses = np.empty(len(controls), dtype=float)
        mass_flows = np.asarray(
            [
                control["thrust_newtons"]
                / (control["specific_impulse_seconds"] * STANDARD_GRAVITY_M_S2)
                for control in controls
            ],
            dtype=float,
        )
        current_mass = request.optimization_request.initial_mass_kg
        for index, control in enumerate(controls):
            segment_start_masses[index] = current_mass
            current_mass -= mass_flows[index] * (
                control["end_seconds"] - control["start_seconds"]
            )
        if current_mass < request.optimization_request.dry_mass_kg:
            return {
                "status": "verification_failed",
                "optimization_status": optimization_status,
                "verification_status": "failed",
                "reason": "Control history depletes the spacecraft below dry mass.",
                "checks": {
                    "dry_mass": {
                        "passed": False,
                        "final_mass_kg": current_mass,
                        "dry_mass_kg": request.optimization_request.dry_mass_kg,
                    }
                },
            }

        def mass_at(elapsed_seconds: float) -> float:
            elapsed = float(np.clip(elapsed_seconds, 0.0, duration))
            index = int(np.searchsorted(segment_ends, elapsed, side="right"))
            index = min(index, len(controls) - 1)
            return float(
                segment_start_masses[index]
                - mass_flows[index] * (elapsed - segment_starts[index])
            )

        quarter_element_seconds = duration / (
            request.optimization_request.mesh_elements * 4
        )
        steps_per_quarter = max(
            1,
            ceil(
                quarter_element_seconds
                / request.maximum_integration_step_seconds
            ),
        )
        integration_step_seconds = quarter_element_seconds / steps_per_quarter
        elapsed_history, state_history = self._propagate_with_tudat(
            transfer,
            controls,
            segment_ends,
            mass_at,
            integration_step_seconds,
        )

        expected_states = np.asarray(
            [
                [
                    *sample["position_km"],
                    *sample["velocity_km_s"],
                ]
                for sample in trajectory
            ],
            dtype=float,
        )
        expected_times = np.asarray(
            [sample["elapsed_seconds"] for sample in trajectory],
            dtype=float,
        )
        propagated_at_samples = np.column_stack(
            [
                np.interp(
                    expected_times,
                    elapsed_history,
                    state_history[:, component],
                )
                for component in range(6)
            ]
        )
        position_errors_m = np.linalg.norm(
            propagated_at_samples[:, :3] / 1000.0 - expected_states[:, :3],
            axis=1,
        ) * 1000.0
        velocity_errors_m_s = np.linalg.norm(
            propagated_at_samples[:, 3:] / 1000.0 - expected_states[:, 3:],
            axis=1,
        ) * 1000.0
        mass_errors_kg = np.asarray(
            [
                abs(mass_at(elapsed) - sample["mass_kg"])
                for elapsed, sample in zip(expected_times, trajectory)
            ],
            dtype=float,
        )

        arrival_phase = result.get("arrival_phase")
        if not isinstance(arrival_phase, dict):
            raise ValueError("Optimization result is missing its arrival phase")
        phase = radians(
            self._finite_number(
                arrival_phase.get("true_anomaly_deg"),
                "arrival phase",
            )
        )
        semimajor_axis = (
            transfer.arrival_body.reference_radius_km
            + transfer.target_orbit.altitude_km
        )
        target_state = self.optimizer.target_state_numeric(
            transfer,
            semimajor_axis,
            phase,
        )
        final_state = state_history[-1]
        terminal_position_error_m = float(
            np.linalg.norm(final_state[:3] / 1000.0 - target_state[:3]) * 1000.0
        )
        terminal_velocity_error_m_s = float(
            np.linalg.norm(final_state[3:] / 1000.0 - target_state[3:]) * 1000.0
        )
        reported_final_mass = self._finite_number(
            result.get("metrics", {}).get("final_mass_kg")
            if isinstance(result.get("metrics"), dict)
            else None,
            "reported final mass",
        )
        independently_integrated_final_mass = mass_at(duration)
        minimum_mass = min(mass_at(float(elapsed)) for elapsed in elapsed_history)

        minimum_by_body = {
            body.key: float("inf") for body in transfer.force_bodies
        }
        for elapsed, state in zip(elapsed_history, state_history):
            spacecraft_position_km = state[:3] / 1000.0
            epoch = transfer.start_et + float(elapsed)
            for body in transfer.force_bodies:
                at_departure = abs(float(elapsed)) <= 1e-9
                at_arrival = abs(float(elapsed) - duration) <= 1e-9
                if (
                    (body.key == transfer.departure_body.key and at_departure)
                    or (body.key == transfer.arrival_body.key and at_arrival)
                ):
                    continue
                body_position_km = np.asarray(
                    self.ephemeris.state_at_et(epoch, body.key)["position_km"],
                    dtype=float,
                )
                distance_km = float(
                    np.linalg.norm(spacecraft_position_km - body_position_km)
                )
                minimum_by_body[body.key] = min(
                    minimum_by_body[body.key],
                    distance_km,
                )
        required_minimum_distance = {
            body.key: (
                request.optimization_request.sun_min_distance_factor
                if body.key == "sun"
                else request.optimization_request.body_min_distance_factor
            )
            * body.reference_radius_km
            for body in transfer.force_bodies
        }
        distance_margins = {
            body_key: minimum_by_body[body_key] - required_minimum_distance[body_key]
            for body_key in minimum_by_body
        }

        checks = {
            "trajectory_position": {
                "passed": bool(
                    np.max(position_errors_m)
                    <= request.trajectory_position_tolerance_m
                ),
                "maximum_error_m": float(np.max(position_errors_m)),
                "tolerance_m": request.trajectory_position_tolerance_m,
            },
            "trajectory_velocity": {
                "passed": bool(
                    np.max(velocity_errors_m_s)
                    <= request.trajectory_velocity_tolerance_m_s
                ),
                "maximum_error_m_s": float(np.max(velocity_errors_m_s)),
                "tolerance_m_s": request.trajectory_velocity_tolerance_m_s,
            },
            "terminal_position": {
                "passed": (
                    terminal_position_error_m
                    <= request.terminal_position_tolerance_m
                ),
                "error_m": terminal_position_error_m,
                "tolerance_m": request.terminal_position_tolerance_m,
            },
            "terminal_velocity": {
                "passed": (
                    terminal_velocity_error_m_s
                    <= request.terminal_velocity_tolerance_m_s
                ),
                "error_m_s": terminal_velocity_error_m_s,
                "tolerance_m_s": request.terminal_velocity_tolerance_m_s,
            },
            "final_mass": {
                "passed": (
                    abs(
                        independently_integrated_final_mass
                        - reported_final_mass
                    )
                    <= request.mass_tolerance_kg
                    and float(np.max(mass_errors_kg))
                    <= request.mass_tolerance_kg
                ),
                "independently_integrated_mass_kg": (
                    independently_integrated_final_mass
                ),
                "optimizer_mass_kg": reported_final_mass,
                "maximum_trajectory_mass_error_kg": float(
                    np.max(mass_errors_kg)
                ),
                "tolerance_kg": request.mass_tolerance_kg,
            },
            "dry_mass": {
                "passed": minimum_mass
                >= request.optimization_request.dry_mass_kg,
                "minimum_mass_kg": minimum_mass,
                "dry_mass_kg": request.optimization_request.dry_mass_kg,
            },
            "minimum_distance": {
                "passed": all(
                    margin >= -request.minimum_distance_tolerance_km
                    for margin in distance_margins.values()
                ),
                "sampled_minimum_by_body_km": minimum_by_body,
                "required_minimum_by_body_km": required_minimum_distance,
                "margin_by_body_km": distance_margins,
                "tolerance_km": request.minimum_distance_tolerance_km,
            },
        }
        passed = all(check["passed"] for check in checks.values())
        return {
            "status": "verified" if passed else "verification_failed",
            "optimization_status": optimization_status,
            "verification_status": "verified" if passed else "failed",
            "method": "TudatPy independent n-body propagation",
            "frame": "J2000",
            "origin": "SOLAR SYSTEM BARYCENTER",
            "integration_step_seconds": integration_step_seconds,
            "integration_sample_count": len(elapsed_history),
            "checks": checks,
        }

    def _validated_controls(
        self,
        request: TrajectoryVerificationRequest,
        transfer: PreparedTransfer,
        result: dict[str, Any],
    ) -> list[dict[str, Any]]:
        controls = result.get("control_history")
        if not isinstance(controls, list) or len(controls) != (
            request.optimization_request.mesh_elements
        ):
            raise ValueError(
                "Optimization result control history does not match its mesh"
            )

        duration = transfer.end_et - transfer.start_et
        element_duration = duration / len(controls)
        validated: list[dict[str, Any]] = []
        for index, control in enumerate(controls):
            if not isinstance(control, dict):
                raise ValueError("Optimization control history contains an invalid entry")
            start = self._finite_number(control.get("start_seconds"), "control start")
            end = self._finite_number(control.get("end_seconds"), "control end")
            expected_start = index * element_duration
            expected_end = (index + 1) * element_duration
            time_tolerance = max(1e-6, duration * 1e-10)
            if (
                abs(start - expected_start) > time_tolerance
                or abs(end - expected_end) > time_tolerance
            ):
                raise ValueError("Optimization control history has a gap or overlap")

            thrust = self._finite_number(
                control.get("thrust_newtons"),
                "control thrust",
            )
            specific_impulse = self._finite_number(
                control.get("specific_impulse_seconds"),
                "control specific impulse",
            )
            activity = self._finite_number(
                control.get("engine_activity_fraction"),
                "engine activity fraction",
            )
            command = control.get("operating_command")
            if not 0 <= activity <= 1:
                raise ValueError("Engine activity fraction must be between zero and one")
            if command is not None:
                command = self._finite_number(command, "operating command")
            direction = np.asarray(control.get("thrust_direction"), dtype=float)
            direction_norm = (
                float(np.linalg.norm(direction))
                if direction.shape == (3,)
                else float("nan")
            )
            expected_direction_norm = 0.0 if activity <= 1e-12 else 1.0
            if (
                direction.shape != (3,)
                or not np.all(np.isfinite(direction))
                or abs(direction_norm - expected_direction_norm) > 1e-6
            ):
                raise ValueError(
                    "A coast control must have a zero direction; an active control "
                    "must have a unit direction"
                )

            performance = transfer.propulsion.operating_point(command)
            expected_thrust = activity * performance.thrust_newtons
            if (
                abs(thrust - expected_thrust) > max(1e-9, expected_thrust * 1e-8)
                or abs(specific_impulse - performance.specific_impulse_seconds)
                > max(1e-9, performance.specific_impulse_seconds * 1e-8)
            ):
                raise ValueError(
                    "Optimization controls do not match the requested propulsion model"
                )
            validated.append(
                {
                    "start_seconds": start,
                    "end_seconds": end,
                    "thrust_newtons": thrust,
                    "specific_impulse_seconds": specific_impulse,
                    "thrust_direction": direction,
                }
            )
        return validated

    def _validated_trajectory(
        self,
        result: dict[str, Any],
        transfer: PreparedTransfer,
    ) -> list[dict[str, Any]]:
        trajectory = result.get("trajectory")
        if not isinstance(trajectory, list) or len(trajectory) < 2:
            raise ValueError("Optimization result is missing trajectory samples")
        duration = transfer.end_et - transfer.start_et
        validated: list[dict[str, Any]] = []
        for sample in trajectory:
            if not isinstance(sample, dict):
                raise ValueError("Optimization trajectory contains an invalid sample")
            elapsed = self._finite_number(
                sample.get("elapsed_seconds"),
                "trajectory sample time",
            )
            if elapsed < 0 or elapsed > duration:
                raise ValueError("Optimization trajectory sample is outside the transfer")
            state_values = []
            for key, expected_length in (
                ("position_km", 3),
                ("velocity_km_s", 3),
            ):
                values = np.asarray(sample.get(key), dtype=float)
                if (
                    values.shape != (expected_length,)
                    or not np.all(np.isfinite(values))
                ):
                    raise ValueError(f"Optimization trajectory has invalid {key}")
                state_values.append(values.tolist())
            mass = self._finite_number(sample.get("mass_kg"), "trajectory mass")
            validated.append(
                {
                    "elapsed_seconds": elapsed,
                    "position_km": state_values[0],
                    "velocity_km_s": state_values[1],
                    "mass_kg": mass,
                }
            )
        validated.sort(key=lambda sample: sample["elapsed_seconds"])
        time_tolerance = max(1e-6, duration * 1e-10)
        if (
            abs(validated[0]["elapsed_seconds"]) > time_tolerance
            or abs(validated[-1]["elapsed_seconds"] - duration) > time_tolerance
        ):
            raise ValueError(
                "Optimization trajectory must include departure and arrival samples"
            )
        return validated

    def _propagate_with_tudat(
        self,
        transfer: PreparedTransfer,
        controls: list[dict[str, Any]],
        segment_ends: np.ndarray,
        mass_at: Callable[[float], float],
        step_seconds: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.ensure_tudat_available()
        environment_setup = importlib.import_module(
            "tudatpy.dynamics.environment_setup"
        )
        propagation_setup = importlib.import_module(
            "tudatpy.dynamics.propagation_setup"
        )
        simulator = importlib.import_module("tudatpy.dynamics.simulator")
        tudat_spice = importlib.import_module("tudatpy.interface.spice")

        start_et = transfer.start_et
        end_et = transfer.end_et
        duration = end_et - start_et
        body_names = {body.key: body.name for body in transfer.force_bodies}
        tudat_spice.load_standard_kernels(
            [str(self.ephemeris.kernel_directory / "de440.bsp")]
        )
        try:
            body_settings = environment_setup.get_default_body_settings(
                list(body_names.values()),
                "SSB",
                "J2000",
            )
            acceleration_settings: dict[str, list[Any]] = {}
            for body in transfer.force_bodies:
                body_settings.get(body.name).ephemeris_settings = (
                    environment_setup.ephemeris.direct_spice(
                        frame_origin="SSB",
                        frame_orientation="J2000",
                    )
                )
                body_settings.get(body.name).gravity_field_settings = (
                    environment_setup.gravity_field.central(
                        body.gravitational_parameter_km3_s2 * 1e9
                    )
                )
                acceleration_settings[body.name] = [
                    propagation_setup.acceleration.point_mass_gravity()
                ]

            def thrust_acceleration(epoch: float) -> np.ndarray:
                if np.isnan(epoch):
                    return np.zeros(3)
                elapsed = float(np.clip(epoch - start_et, 0.0, duration))
                index = int(np.searchsorted(segment_ends, elapsed, side="right"))
                index = min(index, len(controls) - 1)
                control = controls[index]
                spacecraft_mass = mass_at(elapsed)
                if spacecraft_mass <= 0:
                    raise RuntimeError("Independent propagation reached zero spacecraft mass")
                return (
                    control["thrust_newtons"]
                    * control["thrust_direction"]
                    / spacecraft_mass
                )

            acceleration_settings["Spacecraft"] = [
                propagation_setup.acceleration.custom_acceleration(
                    thrust_acceleration
                )
            ]
            body_settings.add_empty_settings("Spacecraft")
            bodies = environment_setup.create_system_of_bodies(body_settings)
            initial_state = transfer.departure_state[:6] * 1000.0
            acceleration_models = propagation_setup.create_acceleration_models(
                bodies,
                {"Spacecraft": acceleration_settings},
                ["Spacecraft"],
                ["SSB"],
            )
            integrator_settings = (
                propagation_setup.integrator.runge_kutta_fixed_step(
                    step_seconds,
                    coefficient_set=(
                        propagation_setup.integrator.CoefficientSets.rk_4
                    ),
                )
            )
            propagator_settings = propagation_setup.propagator.translational(
                ["SSB"],
                acceleration_models,
                ["Spacecraft"],
                initial_state,
                start_et,
                integrator_settings,
                propagation_setup.propagator.time_termination(
                    end_et,
                    terminate_exactly_on_final_condition=True,
                ),
            )
            simulation = simulator.create_dynamics_simulator(
                bodies,
                propagator_settings,
            )
            history = sorted(simulation.state_history.items())
            elapsed = np.asarray(
                [float(epoch - start_et) for epoch, _ in history],
                dtype=float,
            )
            states = np.asarray([state for _, state in history], dtype=float)
            if (
                len(history) < 2
                or not np.all(np.isfinite(elapsed))
                or not np.all(np.isfinite(states))
                or abs(elapsed[0]) > 1e-6
                or abs(elapsed[-1] - duration) > 1e-6
            ):
                raise RuntimeError(
                    "TudatPy propagation did not produce a complete finite trajectory"
                )
            return elapsed, states
        finally:
            tudat_spice.clear_kernels()
            # TudatPy and SpiceyPy share CSPICE's kernel pool.
            self.ephemeris.load()

    @staticmethod
    def _finite_number(value: Any, label: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Optimization result has invalid {label}") from exc
        if not isfinite(number):
            raise ValueError(f"Optimization result has non-finite {label}")
        return number
