"""Initial guesses for the multi-phase low-thrust transcription.

* Averaged spirals (escape E, capture C): the averaged dynamics integrated
  with tangential steering at full throttle (an Edelbaum spiral); the capture
  spiral is integrated backward from the target orbit.
* n-body phase H: a tangential-thrust escape tail from the end of E to zero
  planet-relative energy, a retrograde capture tail integrated backward from
  the start of C to zero energy, and a heliocentric bridge between them: a
  Lambert arc blended at each end into the Kepler arcs of the tail end states,
  or a cubic Hermite curve in cylindrical coordinates, whichever needs the
  smaller peak thrust.

The seed only needs to be close; the NLP restores dynamic consistency.
See formulation section 9.6.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, exp, pi, sqrt
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from app.lambert import LambertError, solve_lambert_zero_revolution
from app.phases.mee import averaged_rates_function
from app.propulsion import STANDARD_GRAVITY_M_S2


BRIDGE_BLEND_FRACTION = 0.3
"""Share of the bridge span over which each end blends into the Lambert arc."""
BRIDGE_SAMPLES = 200


@dataclass(frozen=True)
class AveragedPhaseSeed:
    duration: float
    elements_at: Callable[[float], np.ndarray]
    mass_at: Callable[[float], float]
    weights: np.ndarray


@dataclass(frozen=True)
class CruiseSeed:
    start_elapsed: float
    end_elapsed: float
    state_at: Callable[[float], np.ndarray]
    thrust_at: Callable[[float], np.ndarray]
    escape_end_elapsed: float
    capture_start_elapsed: float


_AVERAGED_RATES = None


def _averaged_rates():
    global _AVERAGED_RATES
    if _AVERAGED_RATES is None:
        _AVERAGED_RATES = averaged_rates_function()
    return _AVERAGED_RATES


def averaged_spiral_seed(
    *,
    mu: float,
    elements: np.ndarray,
    mass: float,
    switch_p: float,
    thrust_newtons: float,
    specific_impulse_seconds: float,
    backward: bool,
    maximum_duration: float,
) -> AveragedPhaseSeed:
    """Tangential full-throttle spiral from ``elements`` until ``p = switch_p``.

    Forward (escape) the spiral raises p; backward (capture, integrated from
    the target orbit) retrograde thrust run backward in time also raises p.
    The returned callables take phase-elapsed time measured from the phase
    start in forward time.
    """
    rates = _averaged_rates()
    length = float(elements[0])
    time_unit = sqrt(length**3 / mu)
    exhaust_speed = specific_impulse_seconds * STANDARD_GRAVITY_M_S2
    mass_flow = thrust_newtons / exhaust_speed
    weights = np.array([-1.0 if backward else 1.0, 0, 0, 0, 0])
    sign = -1.0 if backward else 1.0

    def rhs(scaled_time: float, state: np.ndarray) -> np.ndarray:
        scaled = state[:5]
        current_mass = state[5]
        acceleration = (
            thrust_newtons / (current_mass * 1000.0) * time_unit**2 / length
        )
        element_rates = np.asarray(
            rates(scaled, weights, acceleration), dtype=float
        ).reshape(5)
        return sign * np.concatenate(
            (element_rates, [-mass_flow * time_unit])
        )

    def reached_switch(_: float, state: np.ndarray) -> float:
        return state[0] - switch_p / length

    reached_switch.terminal = True
    reached_switch.direction = 1
    initial = np.concatenate((np.asarray(elements, float) / [length, 1, 1, 1, 1], [mass]))
    solution = solve_ivp(
        rhs,
        (0.0, maximum_duration / time_unit),
        initial,
        events=reached_switch,
        dense_output=True,
        rtol=1e-8,
        atol=1e-10,
    )
    if solution.t_events[0].size:
        scaled_duration = float(solution.t_events[0][0])
    else:
        scaled_duration = float(solution.t[-1])
    duration = scaled_duration * time_unit

    def state_at(phase_elapsed: float) -> np.ndarray:
        clipped = float(np.clip(phase_elapsed, 0.0, duration))
        integration_time = (duration - clipped if backward else clipped) / time_unit
        return np.asarray(solution.sol(integration_time), dtype=float)

    def elements_at(phase_elapsed: float) -> np.ndarray:
        state = state_at(phase_elapsed)
        return state[:5] * [length, 1, 1, 1, 1]

    def mass_at(phase_elapsed: float) -> float:
        return float(state_at(phase_elapsed)[5])

    return AveragedPhaseSeed(
        duration=duration,
        elements_at=elements_at,
        mass_at=mass_at,
        weights=weights,
    )


def _tail(
    *,
    mu: float,
    position: np.ndarray,
    velocity: np.ndarray,
    mass: float,
    thrust_newtons: float,
    mass_flow: float,
    backward: bool,
    maximum_duration: float,
):
    """Planet-relative tangential-thrust tail until zero orbital energy.

    Forward: prograde thrust from ``position, velocity``. Backward: the state is
    the end of a retrograde (capture) tail and is integrated backward in time.
    Returns ``(duration, dense_solution)`` with the solution parameterized by
    the integration time, which runs backward for capture tails.
    """
    sign = -1.0 if backward else 1.0

    def rhs(_: float, state: np.ndarray) -> np.ndarray:
        radius_vector = state[:3]
        velocity_vector = state[3:6]
        current_mass = state[6]
        radius = np.linalg.norm(radius_vector)
        speed = np.linalg.norm(velocity_vector)
        thrust_direction = (1.0 if not backward else -1.0) * velocity_vector / speed
        acceleration = (
            -mu * radius_vector / radius**3
            + thrust_newtons / (current_mass * 1000.0) * thrust_direction
        )
        return sign * np.concatenate((velocity_vector, acceleration, [-mass_flow]))

    def escaped(_: float, state: np.ndarray) -> float:
        return 0.5 * np.dot(state[3:6], state[3:6]) - mu / np.linalg.norm(state[:3])

    escaped.terminal = True
    escaped.direction = 1
    solution = solve_ivp(
        rhs,
        (0.0, maximum_duration),
        np.concatenate((position, velocity, [mass])),
        events=escaped,
        dense_output=True,
        rtol=1e-9,
        atol=1e-9,
        method="DOP853",
    )
    duration = (
        float(solution.t_events[0][0])
        if solution.t_events[0].size
        else float(solution.t[-1])
    )
    return duration, solution


def _smoothstep(x: float) -> tuple[float, float, float]:
    """Quintic smoothstep on [0, 1] with its first two derivatives."""
    if x <= 0.0:
        return 0.0, 0.0, 0.0
    if x >= 1.0:
        return 1.0, 0.0, 0.0
    return (
        x**3 * (10 - 15 * x + 6 * x * x),
        30 * x * x * (1 - x) ** 2,
        60 * x * (1 - x) * (1 - 2 * x),
    )


def _kepler_arc(
    position: np.ndarray, velocity: np.ndarray, start: float, end: float, mu: float
) -> Callable[[float], np.ndarray]:
    """Dense two-body solution (r, v) through (position, velocity) at ``start``."""

    def rhs(_: float, state: np.ndarray) -> np.ndarray:
        radius = np.linalg.norm(state[:3])
        return np.concatenate((state[3:], -mu * state[:3] / radius**3))

    solution = solve_ivp(
        rhs, (start, end), np.concatenate((position, velocity)),
        method="DOP853", dense_output=True, rtol=1e-10, atol=1e-6,
    )
    if not solution.success:
        raise LambertError(f"Bridge Kepler arc failed: {solution.message}")
    return solution.sol


def _lambert_bridge(
    start_position: np.ndarray,
    start_velocity: np.ndarray,
    end_position: np.ndarray,
    end_velocity: np.ndarray,
    span: float,
    mu: float,
) -> Callable[[float], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Heliocentric (r, v, required acceleration) at local time 0..span.

    The prograde zero-revolution Lambert arc joins the two positions in
    ``span``; near each end it is blended with a quintic weight into the Kepler
    arc of that end's state, so the only thrust needed is in the blends.
    """
    normal = np.cross(start_position, start_velocity)
    angle = np.arctan2(
        np.dot(np.cross(start_position, end_position), normal / np.linalg.norm(normal)),
        np.dot(start_position, end_position),
    ) % (2 * pi)
    arc = solve_lambert_zero_revolution(
        start_position, end_position, span, mu, long_way=angle > pi
    )
    arcs = (
        _kepler_arc(start_position, start_velocity, 0.0, span, mu),
        _kepler_arc(start_position, arc.departure_velocity_km_s, 0.0, span, mu),
        _kepler_arc(end_position, end_velocity, span, 0.0, mu),
    )
    width = BRIDGE_BLEND_FRACTION * span

    def evaluate(local: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        head, head_rate, head_curve = _smoothstep(local / width)
        tail, tail_rate, tail_curve = _smoothstep((local - span + width) / width)
        weights = (1 - head, head - tail, tail)
        rates = (-head_rate / width, (head_rate - tail_rate) / width, tail_rate / width)
        curves = (
            -head_curve / width**2,
            (head_curve - tail_curve) / width**2,
            tail_curve / width**2,
        )
        position = np.zeros(3)
        velocity = np.zeros(3)
        acceleration = np.zeros(3)
        for weight, rate, curve, solution in zip(weights, rates, curves, arcs):
            state = solution(local)
            arc_position, arc_velocity = state[:3], state[3:]
            arc_gravity = -mu * arc_position / np.linalg.norm(arc_position) ** 3
            position += weight * arc_position
            velocity += weight * arc_velocity + rate * arc_position
            acceleration += (
                weight * arc_gravity + 2 * rate * arc_velocity + curve * arc_position
            )
        gravity = -mu * position / np.linalg.norm(position) ** 3
        return position, velocity, acceleration - gravity

    return evaluate


def _hermite(
    value_start: float,
    rate_start: float,
    value_end: float,
    rate_end: float,
    span: float,
    fraction: float,
) -> tuple[float, float, float]:
    """Cubic Hermite value, first and second derivative in physical time."""
    s = fraction
    h00 = 2 * s**3 - 3 * s**2 + 1
    h10 = s**3 - 2 * s**2 + s
    h01 = -2 * s**3 + 3 * s**2
    h11 = s**3 - s**2
    d00 = 6 * s**2 - 6 * s
    d10 = 3 * s**2 - 4 * s + 1
    d01 = -6 * s**2 + 6 * s
    d11 = 3 * s**2 - 2 * s
    e00 = 12 * s - 6
    e10 = 6 * s - 4
    e01 = -12 * s + 6
    e11 = 6 * s - 2
    m0 = rate_start * span
    m1 = rate_end * span
    value = h00 * value_start + h10 * m0 + h01 * value_end + h11 * m1
    rate = (d00 * value_start + d10 * m0 + d01 * value_end + d11 * m1) / span
    second = (e00 * value_start + e10 * m0 + e01 * value_end + e11 * m1) / span**2
    return value, rate, second


def cruise_seed(
    *,
    start_elapsed: float,
    start_state: np.ndarray,
    end_elapsed: float,
    end_state: np.ndarray,
    departure_mu: float | None,
    arrival_mu: float | None,
    departure_body_state: Callable[[float], np.ndarray],
    arrival_body_state: Callable[[float], np.ndarray],
    sun_state: Callable[[float], np.ndarray],
    sun_mu: float,
    thrust_newtons: float,
    specific_impulse_seconds: float,
    dry_mass: float,
) -> CruiseSeed:
    """Seed of the n-body phase between two barycentric states (r, v, m).

    ``end_state[6]`` is used as the capture-tail mass guess at ``end_elapsed``.
    """
    exhaust_speed = specific_impulse_seconds * STANDARD_GRAVITY_M_S2
    mass_flow = thrust_newtons / exhaust_speed
    total = end_elapsed - start_elapsed
    tail_limit = 0.45 * total

    # Escape tail (planet-relative, forward in time).
    if departure_mu is not None:
        body = departure_body_state(start_elapsed)
        escape_duration, escape_solution = _tail(
            mu=departure_mu,
            position=start_state[:3] - body[:3],
            velocity=start_state[3:6] - body[3:6],
            mass=float(start_state[6]),
            thrust_newtons=thrust_newtons,
            mass_flow=mass_flow,
            backward=False,
            maximum_duration=tail_limit,
        )
    else:
        escape_duration, escape_solution = 0.0, None

    # Capture tail (planet-relative, integrated backward from the H end).
    if arrival_mu is not None:
        body = arrival_body_state(end_elapsed)
        capture_duration, capture_solution = _tail(
            mu=arrival_mu,
            position=end_state[:3] - body[:3],
            velocity=end_state[3:6] - body[3:6],
            mass=float(end_state[6]),
            thrust_newtons=thrust_newtons,
            mass_flow=mass_flow,
            backward=True,
            maximum_duration=tail_limit,
        )
    else:
        capture_duration, capture_solution = 0.0, None

    escape_end = start_elapsed + escape_duration
    capture_start = end_elapsed - capture_duration

    def escape_state(elapsed: float) -> np.ndarray:
        relative = np.asarray(
            escape_solution.sol(float(np.clip(elapsed - start_elapsed, 0, escape_duration))),
            dtype=float,
        )
        body_state = departure_body_state(elapsed)
        return np.concatenate((relative[:6] + body_state, [relative[6]]))

    def capture_state(elapsed: float) -> np.ndarray:
        relative = np.asarray(
            capture_solution.sol(float(np.clip(end_elapsed - elapsed, 0, capture_duration))),
            dtype=float,
        )
        body_state = arrival_body_state(elapsed)
        return np.concatenate((relative[:6] + body_state, [relative[6]]))

    bridge_start = escape_state(escape_end) if escape_solution is not None else start_state
    bridge_end = capture_state(capture_start) if capture_solution is not None else end_state
    span = max(capture_start - escape_end, 1.0)

    def heliocentric(state: np.ndarray, elapsed: float) -> tuple[np.ndarray, np.ndarray]:
        sun = sun_state(elapsed)
        return state[:3] - sun[:3], state[3:6] - sun[3:6]

    start_position, start_velocity = heliocentric(bridge_start, escape_end)
    end_position, end_velocity = heliocentric(bridge_end, capture_start)
    axis_x = start_position / np.linalg.norm(start_position)
    axis_z = np.cross(start_position, start_velocity)
    axis_z /= np.linalg.norm(axis_z)
    axis_y = np.cross(axis_z, axis_x)
    basis = np.vstack((axis_x, axis_y, axis_z))

    def cylindrical(position: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        x, y, z = basis @ position
        vx, vy, vz = basis @ velocity
        rho = sqrt(x * x + y * y)
        theta = atan2(y, x)
        return np.array(
            [rho, theta, z, (x * vx + y * vy) / rho, (x * vy - y * vx) / rho**2, vz]
        )

    start_cyl = cylindrical(start_position, start_velocity)
    end_cyl = cylindrical(end_position, end_velocity)
    mean_rate = 0.5 * (start_cyl[4] + end_cyl[4])
    base = (end_cyl[1] - start_cyl[1]) % (2 * pi)
    revolutions = round((mean_rate * span - base) / (2 * pi))
    end_theta = start_cyl[1] + base + 2 * pi * max(revolutions, 0)
    bridge_mass_start = float(bridge_start[6])
    bridge_mass_end = min(float(bridge_end[6]), bridge_mass_start)

    def hermite_bridge(fraction: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rho = _hermite(start_cyl[0], start_cyl[3], end_cyl[0], end_cyl[3], span, fraction)
        theta = _hermite(start_cyl[1], start_cyl[4], end_theta, end_cyl[4], span, fraction)
        z = _hermite(start_cyl[2], start_cyl[5], end_cyl[2], end_cyl[5], span, fraction)
        cos_t, sin_t = np.cos(theta[0]), np.sin(theta[0])
        position = np.array([rho[0] * cos_t, rho[0] * sin_t, z[0]])
        velocity = np.array(
            [
                rho[1] * cos_t - rho[0] * sin_t * theta[1],
                rho[1] * sin_t + rho[0] * cos_t * theta[1],
                z[1],
            ]
        )
        acceleration = np.array(
            [
                (rho[2] - rho[0] * theta[1] ** 2) * cos_t
                - (2 * rho[1] * theta[1] + rho[0] * theta[2]) * sin_t,
                (rho[2] - rho[0] * theta[1] ** 2) * sin_t
                + (2 * rho[1] * theta[1] + rho[0] * theta[2]) * cos_t,
                z[2],
            ]
        )
        inertial_position = basis.T @ position
        gravity = -sun_mu * inertial_position / np.linalg.norm(inertial_position) ** 3
        return inertial_position, basis.T @ velocity, basis.T @ acceleration - gravity

    def hermite_shape(local: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return hermite_bridge(local / span)

    shapes: list[Callable[[float], tuple[np.ndarray, np.ndarray, np.ndarray]]] = [
        hermite_shape
    ]
    try:
        shapes.append(
            _lambert_bridge(
                start_position, start_velocity, end_position, end_velocity, span, sun_mu
            )
        )
    except (LambertError, ValueError, FloatingPointError):
        pass
    samples = np.linspace(0.0, span, BRIDGE_SAMPLES)

    def peak_acceleration(shape: Callable) -> float:
        try:
            values = [np.linalg.norm(shape(local)[2]) for local in samples]
        except (LambertError, ValueError, FloatingPointError):
            return float("inf")
        peak = max(values)
        return peak if np.isfinite(peak) else float("inf")

    shape = min(shapes, key=peak_acceleration)

    def bridge(elapsed: float) -> tuple[np.ndarray, np.ndarray]:
        local = float(np.clip(elapsed - escape_end, 0.0, span))
        position, velocity, required = shape(local)
        sun = sun_state(elapsed)
        mass = bridge_mass_start + local / span * (bridge_mass_end - bridge_mass_start)
        state = np.concatenate((position + sun[:3], velocity + sun[3:6], [mass]))
        return state, required

    def state_at(elapsed: float) -> np.ndarray:
        if escape_solution is not None and elapsed <= escape_end:
            state = escape_state(elapsed)
        elif capture_solution is not None and elapsed >= capture_start:
            state = capture_state(elapsed)
        else:
            state = bridge(elapsed)[0]
        state[6] = max(state[6], dry_mass)
        return state

    def thrust_at(elapsed: float) -> np.ndarray:
        if escape_solution is not None and elapsed <= escape_end:
            body = departure_body_state(elapsed)
            relative_velocity = escape_state(elapsed)[3:6] - body[3:6]
            return thrust_newtons * relative_velocity / np.linalg.norm(relative_velocity)
        if capture_solution is not None and elapsed >= capture_start:
            body = arrival_body_state(elapsed)
            relative_velocity = capture_state(elapsed)[3:6] - body[3:6]
            return -thrust_newtons * relative_velocity / np.linalg.norm(relative_velocity)
        # Thrust the bridge geometry requires; it may exceed the engine, which
        # the minimum-thrust stage absorbs in its thrust multiplier.
        state, required_acceleration = bridge(elapsed)
        return required_acceleration * state[6] * 1000.0

    return CruiseSeed(
        start_elapsed=start_elapsed,
        end_elapsed=end_elapsed,
        state_at=state_at,
        thrust_at=thrust_at,
        escape_end_elapsed=escape_end,
        capture_start_elapsed=capture_start,
    )


def spiral_delta_v(mu: float, radius_start: float, radius_end: float) -> float:
    return abs(sqrt(mu / radius_start) - sqrt(mu / radius_end))


def mass_after(mass: float, delta_v_km_s: float, specific_impulse_seconds: float) -> float:
    return mass * exp(-delta_v_km_s * 1000.0 / (specific_impulse_seconds * STANDARD_GRAVITY_M_S2))
