from dataclasses import dataclass
from math import isfinite
from typing import Protocol

import numpy as np
from scipy.integrate import solve_ivp

from app.ephemeris import Body
from app.propulsion import (
    EngineControlSegment,
    PropulsionModel,
    STANDARD_GRAVITY_M_S2,
)


DEFAULT_FORCE_BODIES = (
    "sun",
    "mercury",
    "venus",
    "earth",
    "moon",
    "mars",
    "jupiter",
    "saturn",
    "uranus",
    "neptune",
)
MAX_OUTPUT_SAMPLES = 50000
CONTROL_TIME_TOLERANCE_SECONDS = 1e-3


class EphemerisProvider(Protocol):
    def utc_to_et(self, utc: str) -> float: ...

    def validate_et(self, et: float, body_key: str) -> Body: ...

    def get_body(self, body_key: str) -> Body: ...

    def state_at_et(self, et: float, body_key: str) -> dict[str, object]: ...


@dataclass(frozen=True)
class CartesianState:
    position_km: list[float]
    velocity_km_s: list[float]
    mass_kg: float


class CoastPropagator:
    def __init__(self, ephemeris: EphemerisProvider) -> None:
        self.ephemeris = ephemeris

    def propagate(
        self,
        start_utc: str,
        end_utc: str,
        initial_state: CartesianState,
        output_step_seconds: float,
        force_bodies: tuple[str, ...] = DEFAULT_FORCE_BODIES,
        *,
        propulsion: PropulsionModel | None = None,
        control_segments: tuple[EngineControlSegment, ...] = (),
        dry_mass_kg: float | None = None,
    ) -> dict[str, object]:
        start_et = self.ephemeris.utc_to_et(start_utc)
        end_et = self.ephemeris.utc_to_et(end_utc)
        return self.propagate_et(
            start_et,
            end_et,
            initial_state,
            output_step_seconds,
            force_bodies,
            start_utc=start_utc,
            end_utc=end_utc,
            propulsion=propulsion,
            control_segments=control_segments,
            dry_mass_kg=dry_mass_kg,
        )

    def propagate_et(
        self,
        start_et: float,
        end_et: float,
        initial_state: CartesianState,
        output_step_seconds: float,
        force_bodies: tuple[str, ...] = DEFAULT_FORCE_BODIES,
        *,
        start_utc: str | None = None,
        end_utc: str | None = None,
        propulsion: PropulsionModel | None = None,
        control_segments: tuple[EngineControlSegment, ...] = (),
        dry_mass_kg: float | None = None,
    ) -> dict[str, object]:
        initial_position = np.asarray(initial_state.position_km, dtype=float)
        initial_velocity = np.asarray(initial_state.velocity_km_s, dtype=float)
        if initial_position.shape != (3,) or initial_velocity.shape != (3,):
            raise ValueError("Initial position and velocity must have three components")
        if not np.all(np.isfinite(initial_position)) or not np.all(
            np.isfinite(initial_velocity)
        ):
            raise ValueError("Initial position and velocity must be finite")
        if not np.isfinite(initial_state.mass_kg) or initial_state.mass_kg <= 0:
            raise ValueError("Spacecraft mass must be a positive finite value")
        if not np.isfinite(output_step_seconds) or output_step_seconds <= 0:
            raise ValueError("Output step must be a positive finite number of seconds")
        if not force_bodies:
            raise ValueError("At least one gravitational body must be selected")
        force_sources = [self.ephemeris.get_body(key) for key in force_bodies]
        if len({body.key for body in force_sources}) != len(force_sources):
            raise ValueError("Gravitational body list cannot contain duplicates")

        duration = end_et - start_et
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("End epoch must be after start epoch")
        requested_samples = duration / output_step_seconds
        if not np.isfinite(requested_samples) or requested_samples > MAX_OUTPUT_SAMPLES:
            raise ValueError(
                f"Output would exceed the {MAX_OUTPUT_SAMPLES} sample limit"
            )
        complete_steps = int(duration // output_step_seconds)
        remainder = duration - complete_steps * output_step_seconds

        for body in force_sources:
            self.ephemeris.validate_et(start_et, body.key)
            self.ephemeris.validate_et(end_et, body.key)

        if propulsion is None:
            if control_segments or dry_mass_kg is not None:
                raise ValueError(
                    "Propulsion, control segments, and dry mass must be provided together"
                )
            integration_segments = (
                EngineControlSegment(0.0, duration, (0.0, 0.0, 0.0), False),
            )
        else:
            if dry_mass_kg is None or not isfinite(dry_mass_kg) or dry_mass_kg <= 0:
                raise ValueError("Dry mass must be a positive finite value")
            if dry_mass_kg > initial_state.mass_kg:
                raise ValueError("Initial spacecraft mass cannot be below dry mass")
            integration_segments = self._validate_control_segments(
                control_segments,
                duration,
                propulsion,
            )

        output_times = np.arange(complete_steps + 1, dtype=float) * output_step_seconds
        if remainder > 1e-4:
            output_times = np.append(output_times, duration)
        else:
            output_times[-1] = duration
        if output_times.size == 1:
            output_times = np.array((0.0, duration), dtype=float)
        if propulsion is not None:
            output_times = np.unique(
                np.concatenate(
                    (
                        output_times,
                        np.asarray(
                            [segment.end_seconds for segment in integration_segments],
                            dtype=float,
                        ),
                    )
                )
            )
        if output_times.size > MAX_OUTPUT_SAMPLES:
            raise ValueError(
                f"Output would exceed the {MAX_OUTPUT_SAMPLES} sample limit"
            )

        initial_vector = np.concatenate(
            (
                initial_position,
                initial_velocity,
                np.array((initial_state.mass_kg,), dtype=float),
            )
        )

        def derivatives(
            elapsed_seconds: float,
            state: np.ndarray,
            segment: EngineControlSegment,
        ) -> np.ndarray:
            position = state[:3]
            acceleration = np.zeros(3, dtype=float)
            epoch = start_et + elapsed_seconds
            for body in force_sources:
                body_state = self.ephemeris.state_at_et(epoch, body.key)
                body_position = np.asarray(body_state["position_km"], dtype=float)
                relative_position = position - body_position
                distance_squared = float(np.dot(relative_position, relative_position))
                if distance_squared <= 0 or not np.isfinite(distance_squared):
                    raise ValueError(
                        f"Spacecraft state reached the point-mass singularity for {body.name}"
                    )
                acceleration -= (
                    body.gravitational_parameter_km3_s2
                    * relative_position
                    / (distance_squared * np.sqrt(distance_squared))
                )
            mass_flow_rate = 0.0
            if propulsion is not None and segment.engine_on:
                performance = propulsion.operating_point(
                    segment.operating_command
                )
                acceleration += (
                    performance.thrust_newtons
                    / max(state[6], dry_mass_kg or 0.0)
                    / 1000.0
                    * np.asarray(segment.thrust_direction, dtype=float)
                )
                mass_flow_rate = -(
                    performance.thrust_newtons
                    / (performance.specific_impulse_seconds * STANDARD_GRAVITY_M_S2)
                )
            return np.concatenate(
                (state[3:6], acceleration, np.array((mass_flow_rate,)))
            )

        def dry_mass_event(_: float, state: np.ndarray) -> float:
            return float(state[6] - (dry_mass_kg or 0.0))

        dry_mass_event.terminal = True
        dry_mass_event.direction = -1

        samples: list[dict[str, object]] = []
        current_state = initial_vector
        termination_reason = None
        total_function_evaluations = 0
        for segment in integration_segments:
            segment_times = output_times[
                (output_times >= segment.start_seconds)
                & (output_times <= segment.end_seconds)
            ]
            solution = solve_ivp(
                lambda elapsed, state: derivatives(elapsed, state, segment),
                (segment.start_seconds, segment.end_seconds),
                current_state,
                method="DOP853",
                t_eval=segment_times,
                events=(
                    dry_mass_event
                    if propulsion is not None and segment.engine_on
                    else None
                ),
                rtol=1e-10,
                atol=np.array((1e-6, 1e-6, 1e-6, 1e-9, 1e-9, 1e-9, 1e-10)),
                max_step=output_step_seconds,
            )
            if not solution.success:
                raise RuntimeError(f"Trajectory integration failed: {solution.message}")
            total_function_evaluations += solution.nfev
            for index, elapsed in enumerate(solution.t):
                self._append_sample(
                    samples,
                    start_et,
                    float(elapsed),
                    solution.y[:, index],
                )
            if solution.status == 1:
                event_times = solution.t_events[0]
                event_states = solution.y_events[0]
                if event_times.size == 0:
                    raise RuntimeError("Dry-mass event terminated without an event state")
                event_state = event_states[0].copy()
                event_state[6] = dry_mass_kg
                self._append_sample(
                    samples,
                    start_et,
                    float(event_times[0]),
                    event_state,
                )
                termination_reason = "dry_mass_reached"
                break
            if solution.t.size == 0:
                raise RuntimeError("Trajectory integration returned no samples")
            current_state = solution.y[:, -1]

        result: dict[str, object] = {
            "status": "propagated",
            "start_utc": start_utc,
            "end_utc": end_utc,
            "start_et_seconds": start_et,
            "end_et_seconds": end_et,
            "frame": "J2000",
            "origin": "SOLAR SYSTEM BARYCENTER",
            "force_bodies": [body.key for body in force_sources],
            "propagation_model": (
                "point-mass n-body gravity; ballistic coast"
                if propulsion is None
                else "point-mass n-body gravity; finite-thrust propulsion"
            ),
            "integrator": {
                "name": "DOP853",
                "relative_tolerance": 1e-10,
                "absolute_tolerance": [
                    1e-6,
                    1e-6,
                    1e-6,
                    1e-9,
                    1e-9,
                    1e-9,
                    1e-10,
                ],
                "maximum_step_seconds": output_step_seconds,
                "function_evaluations": total_function_evaluations,
            },
            "samples": samples,
        }
        if propulsion is not None:
            result.update(
                {
                    "status": (
                        "dry_mass_reached"
                        if termination_reason is not None
                        else "propagated"
                    ),
                    "termination_reason": termination_reason,
                    "termination_epoch_et_seconds": float(
                        start_et + samples[-1]["elapsed_seconds"]
                    ),
                    "dry_mass_kg": dry_mass_kg,
                    "propulsion": {
                        "kind": propulsion.kind,
                        "standard_gravity_m_s2": STANDARD_GRAVITY_M_S2,
                        "performance_curve_interpolation": (
                            "piecewise linear over uniformly spaced normalized commands"
                            if propulsion.kind == "variable"
                            else None
                        ),
                    },
                    "control_segments": [
                        {
                            "start_seconds": segment.start_seconds,
                            "end_seconds": segment.end_seconds,
                            "thrust_direction": list(segment.thrust_direction),
                            "engine_on": segment.engine_on,
                            "operating_command": segment.operating_command,
                        }
                        for segment in integration_segments
                    ],
                }
            )
        return result

    def _validate_control_segments(
        self,
        control_segments: tuple[EngineControlSegment, ...],
        duration: float,
        propulsion: PropulsionModel,
    ) -> tuple[EngineControlSegment, ...]:
        if not control_segments:
            raise ValueError("At least one engine control segment is required")
        validated: list[EngineControlSegment] = []
        expected_start = 0.0
        for index, segment in enumerate(control_segments):
            if not isfinite(segment.start_seconds) or not isfinite(segment.end_seconds):
                raise ValueError("Control segment times must be finite")
            if abs(segment.start_seconds - expected_start) > CONTROL_TIME_TOLERANCE_SECONDS:
                raise ValueError("Engine control segments must be contiguous and ordered")
            if segment.end_seconds <= segment.start_seconds:
                raise ValueError("Control segment end must be after its start")
            if not all(isfinite(value) for value in segment.thrust_direction):
                raise ValueError("Thrust direction values must be finite")
            if segment.engine_on:
                direction = np.asarray(segment.thrust_direction, dtype=float)
                if direction.shape != (3,):
                    raise ValueError("Thrust direction must have three components")
                magnitude = float(
                    np.hypot(np.hypot(direction[0], direction[1]), direction[2])
                )
                if not isfinite(magnitude) or magnitude <= 0:
                    raise ValueError("An engine-on segment requires a nonzero thrust direction")
                direction = direction / magnitude
                propulsion.operating_point(segment.operating_command)
                normalized_direction = tuple(float(value) for value in direction)
            else:
                if segment.operating_command is not None:
                    raise ValueError("Engine-off segments cannot specify an operating command")
                normalized_direction = (0.0, 0.0, 0.0)

            end_seconds = segment.end_seconds
            if index == len(control_segments) - 1:
                if abs(end_seconds - duration) > CONTROL_TIME_TOLERANCE_SECONDS:
                    raise ValueError("Engine control segments must cover the full transfer")
                end_seconds = duration
            elif end_seconds >= duration:
                raise ValueError("Only the final engine control segment may end at arrival")
            if end_seconds <= expected_start:
                raise ValueError("Control segments must have positive duration")
            validated.append(
                EngineControlSegment(
                    start_seconds=expected_start,
                    end_seconds=end_seconds,
                    thrust_direction=normalized_direction,
                    engine_on=segment.engine_on,
                    operating_command=segment.operating_command,
                )
            )
            expected_start = end_seconds
        if abs(expected_start - duration) > CONTROL_TIME_TOLERANCE_SECONDS:
            raise ValueError("Engine control segments must cover the full transfer")
        return tuple(validated)

    @staticmethod
    def _append_sample(
        samples: list[dict[str, object]],
        start_et: float,
        elapsed: float,
        state: np.ndarray,
    ) -> None:
        sample = {
            "elapsed_seconds": elapsed,
            "et_seconds": float(start_et + elapsed),
            "position_km": [float(value) for value in state[:3]],
            "velocity_km_s": [float(value) for value in state[3:6]],
            "mass_kg": float(state[6]),
        }
        if samples and abs(samples[-1]["elapsed_seconds"] - elapsed) <= 1e-9:
            samples[-1] = sample
        else:
            samples.append(sample)
