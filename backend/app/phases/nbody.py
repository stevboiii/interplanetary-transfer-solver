"""Regularized n-body phase: ephemeris splines and dynamics.

The n-body phase uses a generalized Sundman independent variable ``s``:

    dt/ds = g(r, t) = ( sum_b mu_b / |r - r_b(t)|^3 + 1 / T_cap^2 )^(-1/2)

``g`` is the local dynamical time scale (seconds per radian of local mean
motion). Near a planet it reduces to the classical Sundman ``r^{3/2}/sqrt(mu)``,
in heliocentric cruise to the solar time scale, capped by ``T_cap`` so that the
cruise keeps the requested number of mesh elements. See formulation section 9.4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np

from app.ephemeris import Body


EPHEMERIS_SPLINE_STEP_SECONDS = 6 * 3600.0


@dataclass(frozen=True)
class EphemerisSplines:
    """Cubic B-splines of SSB-relative body states over elapsed time."""

    start_et: float
    functions: dict[str, ca.Function]

    def state(self, body_key: str, elapsed: Any) -> Any:
        return self.functions[body_key](elapsed)

    def state_numeric(self, body_key: str, elapsed: float) -> np.ndarray:
        return np.asarray(self.functions[body_key](elapsed), dtype=float).reshape(6)


def build_ephemeris_splines(
    ephemeris: Any,
    bodies: tuple[Body, ...],
    start_et: float,
    end_et: float,
    step_seconds: float = EPHEMERIS_SPLINE_STEP_SECONDS,
) -> EphemerisSplines:
    duration = end_et - start_et
    count = max(8, int(np.ceil(duration / step_seconds)) + 1)
    grid = np.linspace(0.0, duration, count)
    functions: dict[str, ca.Function] = {}
    for body in bodies:
        values = np.empty((count, 6), dtype=float)
        for index, elapsed in enumerate(grid):
            state = ephemeris.state_at_et(start_et + float(elapsed), body.key)
            values[index, :3] = state["position_km"]
            values[index, 3:] = state["velocity_km_s"]
        functions[body.key] = ca.interpolant(
            f"ephemeris_{body.key}",
            "bspline",
            [grid.tolist()],
            values.ravel(order="C").tolist(),
        )
    return EphemerisSplines(start_et=start_et, functions=functions)


def nbody_functions(
    bodies: tuple[Body, ...],
    splines: EphemerisSplines,
    time_scale_cap_seconds: float,
) -> tuple[ca.Function, ca.Function]:
    """Return ``(dynamics, clearance)`` CasADi functions in physical units.

    dynamics(r, v, m, elapsed, thrust_vector_N) -> (rates[8], g)
        rates = (v, a_grav + T/m, mdot placeholder 0, 1) per second; the mass
        rate is added by the caller because it depends on the throttle.
    clearance(r, elapsed) -> distances to each body (km), in ``bodies`` order.
    """
    position = ca.SX.sym("position", 3)
    velocity = ca.SX.sym("velocity", 3)
    mass = ca.SX.sym("mass")
    elapsed = ca.SX.sym("elapsed")
    thrust = ca.SX.sym("thrust", 3)
    acceleration = ca.SX.zeros(3, 1)
    inverse_time_squared = 1.0 / time_scale_cap_seconds**2
    distances = []
    for body in bodies:
        body_position = splines.state(body.key, elapsed)[:3]
        relative = position - body_position
        distance_squared = ca.dot(relative, relative) + 1e-12
        distance = ca.sqrt(distance_squared)
        distances.append(distance)
        inverse_cube = 1 / (distance_squared * distance)
        acceleration -= body.gravitational_parameter_km3_s2 * relative * inverse_cube
        inverse_time_squared += body.gravitational_parameter_km3_s2 * inverse_cube
    acceleration += thrust / (mass * 1000.0)
    time_scale = 1 / ca.sqrt(inverse_time_squared)
    dynamics = ca.Function(
        "nbody_dynamics",
        [position, velocity, mass, elapsed, thrust],
        [ca.vertcat(velocity, acceleration, 0, 1), time_scale],
        ["position", "velocity", "mass", "elapsed", "thrust"],
        ["rates", "time_scale"],
    )
    clearance = ca.Function(
        "nbody_clearance",
        [position, elapsed],
        [ca.vertcat(*distances)],
        ["position", "elapsed"],
        ["distances"],
    )
    return dynamics, clearance
