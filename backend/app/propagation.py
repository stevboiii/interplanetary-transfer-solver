from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.integrate import solve_ivp

from app.ephemeris import Body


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
        complete_steps = int(duration // output_step_seconds)
        remainder = duration - complete_steps * output_step_seconds
        output_count = max(
            complete_steps + 1 + (1 if remainder > 1e-4 else 0),
            2,
        )
        if output_count > MAX_OUTPUT_SAMPLES:
            raise ValueError(
                f"Output would exceed the {MAX_OUTPUT_SAMPLES} sample limit"
            )

        for body in force_sources:
            self.ephemeris.validate_et(start_et, body.key)
            self.ephemeris.validate_et(end_et, body.key)

        initial_vector = np.concatenate(
            (
                initial_position,
                initial_velocity,
                np.array((initial_state.mass_kg,), dtype=float),
            )
        )

        def derivatives(elapsed_seconds: float, state: np.ndarray) -> np.ndarray:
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
            return np.concatenate(
                (state[3:6], acceleration, np.zeros(1, dtype=float))
            )

        output_times = (
            np.arange(complete_steps + 1, dtype=float) * output_step_seconds
        )
        if remainder > 1e-4:
            output_times = np.append(output_times, duration)
        else:
            output_times[-1] = duration
        if output_times.size == 1:
            output_times = np.array((0.0, duration), dtype=float)
        solution = solve_ivp(
            derivatives,
            (0.0, duration),
            initial_vector,
            method="DOP853",
            t_eval=output_times,
            rtol=1e-10,
            atol=np.array((1e-6, 1e-6, 1e-6, 1e-9, 1e-9, 1e-9, 1e-10)),
            max_step=output_step_seconds,
        )
        if not solution.success:
            raise RuntimeError(f"Trajectory integration failed: {solution.message}")

        samples = [
            {
                "elapsed_seconds": float(solution.t[index]),
                "et_seconds": float(start_et + solution.t[index]),
                "position_km": [float(value) for value in solution.y[:3, index]],
                "velocity_km_s": [float(value) for value in solution.y[3:6, index]],
                "mass_kg": float(solution.y[6, index]),
            }
            for index in range(solution.t.size)
        ]
        return {
            "status": "propagated",
            "start_utc": start_utc,
            "end_utc": end_utc,
            "start_et_seconds": start_et,
            "end_et_seconds": end_et,
            "frame": "J2000",
            "origin": "SOLAR SYSTEM BARYCENTER",
            "force_bodies": [body.key for body in force_sources],
            "propagation_model": "point-mass n-body gravity; ballistic coast",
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
                "function_evaluations": int(solution.nfev),
            },
            "samples": samples,
        }
