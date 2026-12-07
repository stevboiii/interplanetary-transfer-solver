from __future__ import annotations

from dataclasses import dataclass
from math import cos, cosh, isfinite, pi, sin, sinh, sqrt

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


class LambertError(ValueError):
    pass


@dataclass(frozen=True)
class LambertSolution:
    departure_velocity_km_s: np.ndarray
    arrival_velocity_km_s: np.ndarray


def solve_lambert_zero_revolution(
    departure_position_km: np.ndarray,
    arrival_position_km: np.ndarray,
    time_of_flight_seconds: float,
    gravitational_parameter_km3_s2: float,
    long_way: bool = False,
) -> LambertSolution:
    """Zero-revolution Lambert arc; ``long_way`` selects a transfer angle above pi."""
    departure_position = np.asarray(departure_position_km, dtype=float)
    arrival_position = np.asarray(arrival_position_km, dtype=float)
    if (
        departure_position.shape != (3,)
        or arrival_position.shape != (3,)
        or not np.all(np.isfinite(departure_position))
        or not np.all(np.isfinite(arrival_position))
    ):
        raise LambertError("Lambert endpoint positions must be finite 3-vectors")
    if (
        not isfinite(time_of_flight_seconds)
        or time_of_flight_seconds <= 0
        or not isfinite(gravitational_parameter_km3_s2)
        or gravitational_parameter_km3_s2 <= 0
    ):
        raise LambertError("Lambert time and gravitational parameter must be positive")

    departure_radius = float(np.linalg.norm(departure_position))
    arrival_radius = float(np.linalg.norm(arrival_position))
    if departure_radius <= 0 or arrival_radius <= 0:
        raise LambertError("Lambert endpoint radii must be nonzero")

    radius_product = departure_radius * arrival_radius
    cosine = float(
        np.clip(
            np.dot(departure_position, arrival_position) / radius_product,
            -1.0,
            1.0,
        )
    )
    sine = float(
        np.linalg.norm(np.cross(departure_position, arrival_position))
        / radius_product
    )
    if sine <= 1e-12 or 1.0 - cosine <= 1e-12:
        raise LambertError(
            "Lambert reference is undefined for collinear endpoint positions"
        )

    if long_way:
        sine = -sine
    transfer_parameter = sine * sqrt(radius_product / (1.0 - cosine))
    gravitational_parameter = gravitational_parameter_km3_s2

    def time_of_flight_at(z: float) -> float:
        c_value, s_value = _stumpff_functions(z)
        if c_value <= 0:
            return float("inf")
        y_value = (
            departure_radius
            + arrival_radius
            + transfer_parameter * (z * s_value - 1.0) / sqrt(c_value)
        )
        if y_value <= 0:
            return 0.0
        x_value = sqrt(y_value / c_value)
        return (
            x_value**3 * s_value + transfer_parameter * sqrt(y_value)
        ) / sqrt(gravitational_parameter)

    lower = -4.0 * pi**2
    upper = 4.0 * pi**2 - 1e-10
    lower_time = time_of_flight_at(lower)
    upper_time = time_of_flight_at(upper)
    while lower_time > time_of_flight_seconds and abs(lower) < 1e4:
        lower *= 2.0
        lower_time = time_of_flight_at(lower)
    while upper_time < time_of_flight_seconds and 4.0 * pi**2 - upper > 1e-14:
        upper = 4.0 * pi**2 - (4.0 * pi**2 - upper) / 10.0
        upper_time = time_of_flight_at(upper)
    if lower_time > time_of_flight_seconds or upper_time < time_of_flight_seconds:
        raise LambertError("Could not bracket the zero-revolution Lambert solution")

    try:
        z = brentq(
            lambda value: time_of_flight_at(value) - time_of_flight_seconds,
            lower,
            upper,
            xtol=1e-10,
            rtol=1e-12,
            maxiter=200,
        )
    except (RuntimeError, ValueError, OverflowError) as exc:
        raise LambertError("Could not solve the zero-revolution Lambert problem") from exc

    c_value, s_value = _stumpff_functions(z)
    y_value = (
        departure_radius
        + arrival_radius
        + transfer_parameter * (z * s_value - 1.0) / sqrt(c_value)
    )
    if y_value <= 0:
        raise LambertError("Lambert solution has a nonpositive transfer radius")
    f_value = 1.0 - y_value / departure_radius
    g_value = transfer_parameter * sqrt(y_value / gravitational_parameter)
    g_dot_value = 1.0 - y_value / arrival_radius
    if abs(g_value) <= 1e-14:
        raise LambertError("Lambert solution has a singular transfer parameter")

    departure_velocity = (
        arrival_position - f_value * departure_position
    ) / g_value
    arrival_velocity = (
        g_dot_value * arrival_position - departure_position
    ) / g_value
    if not np.all(np.isfinite(departure_velocity)) or not np.all(
        np.isfinite(arrival_velocity)
    ):
        raise LambertError("Lambert solution produced nonfinite endpoint velocities")
    return LambertSolution(departure_velocity, arrival_velocity)


def propagate_two_body(
    initial_position_km: np.ndarray,
    initial_velocity_km_s: np.ndarray,
    sample_times_seconds: np.ndarray,
    gravitational_parameter_km3_s2: float,
) -> np.ndarray:
    position = np.asarray(initial_position_km, dtype=float)
    velocity = np.asarray(initial_velocity_km_s, dtype=float)
    sample_times = np.asarray(sample_times_seconds, dtype=float)
    if (
        position.shape != (3,)
        or velocity.shape != (3,)
        or sample_times.ndim != 1
        or not np.all(np.isfinite(position))
        or not np.all(np.isfinite(velocity))
        or not np.all(np.isfinite(sample_times))
        or np.any(sample_times < 0)
        or not isfinite(gravitational_parameter_km3_s2)
        or gravitational_parameter_km3_s2 <= 0
    ):
        raise LambertError("Two-body propagation inputs are invalid")
    if np.linalg.norm(position) <= 0:
        raise LambertError("Two-body initial position must be nonzero")
    if sample_times.size == 0:
        return np.empty((0, 6), dtype=float)

    unique_times, inverse = np.unique(sample_times, return_inverse=True)
    initial_state = np.concatenate((position, velocity))
    if unique_times[-1] == 0:
        return np.tile(initial_state, (sample_times.size, 1))

    def dynamics(_: float, state: np.ndarray) -> np.ndarray:
        current_position = state[:3]
        radius = float(np.linalg.norm(current_position))
        if radius <= 0:
            raise LambertError("Two-body propagation reached a zero radius")
        acceleration = (
            -gravitational_parameter_km3_s2
            * current_position
            / radius**3
        )
        return np.concatenate((state[3:], acceleration))

    result = solve_ivp(
        dynamics,
        (0.0, float(unique_times[-1])),
        initial_state,
        method="DOP853",
        t_eval=unique_times,
        rtol=1e-10,
        atol=np.array([1e-3] * 3 + [1e-9] * 3),
    )
    if not result.success or result.y.shape[1] != unique_times.size:
        raise LambertError(f"Two-body reference propagation failed: {result.message}")
    return result.y.T[inverse]


def _stumpff_functions(z: float) -> tuple[float, float]:
    if abs(z) < 1e-6:
        z_squared = z * z
        return (
            0.5 - z / 24.0 + z_squared / 720.0 - z_squared * z / 40320.0,
            1.0 / 6.0 - z / 120.0 + z_squared / 5040.0 - z_squared * z / 362880.0,
        )
    if z > 0:
        root = sqrt(z)
        return (1.0 - cos(root)) / z, (root - sin(root)) / root**3
    root = sqrt(-z)
    return (cosh(root) - 1.0) / (-z), (sinh(root) - root) / root**3
