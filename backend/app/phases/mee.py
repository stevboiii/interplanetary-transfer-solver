"""Modified equinoctial elements and orbit-averaged low-thrust dynamics.

State convention: ``(p, f, g, h, k)`` with the true longitude ``L`` kept
separately, because the averaged phases do not resolve the fast angle.

    p = a (1 - e^2)
    f = e cos(omega + Omega),  g = e sin(omega + Omega)
    h = tan(i/2) cos(Omega),   k = tan(i/2) sin(Omega)
    L = Omega + omega + nu

Thrust steering in the averaged phases follows the locally optimal direction
for a weighted combination of element rates (see formulation section 9.3):

    u(L) = d(L) / sqrt(|d(L)|^2 + eps^2),
    d(L) = lambda_p (B_p / p) + lambda_f B_f + lambda_g B_g + lambda_h B_h + lambda_k B_k

where ``B_x`` is the row of the Gauss matrix (without the common sqrt(p/mu)
factor) that maps the radial-transverse-normal thrust acceleration to the
rate of element ``x``.
"""

from __future__ import annotations

from math import atan2, cos, pi, sin, sqrt, tan
from typing import Any

import casadi as ca
import numpy as np


AVERAGING_NODES = 20
"""Uniform true-longitude nodes for the periodic averaging quadrature."""

STEERING_SMOOTHING = 1e-3
"""Smoothing of the steering normalization; |u| >= 0.9999995 when |d| ~ 1."""


def keplerian_to_mee(
    semilatus_rectum: float,
    eccentricity: float,
    inclination_rad: float,
    raan_rad: float,
    argument_rad: float,
    true_anomaly_rad: float = 0.0,
) -> tuple[np.ndarray, float]:
    longitude_of_periapsis = raan_rad + argument_rad
    half_tan = tan(inclination_rad / 2)
    elements = np.array(
        [
            semilatus_rectum,
            eccentricity * cos(longitude_of_periapsis),
            eccentricity * sin(longitude_of_periapsis),
            half_tan * cos(raan_rad),
            half_tan * sin(raan_rad),
        ],
        dtype=float,
    )
    return elements, longitude_of_periapsis + true_anomaly_rad


def _equinoctial_frame(h: Any, k: Any) -> tuple[Any, Any, Any]:
    s2 = 1 + h**2 + k**2
    f_hat = ca.vertcat(1 - k**2 + h**2, 2 * h * k, -2 * k) / s2
    g_hat = ca.vertcat(2 * h * k, 1 + k**2 - h**2, 2 * h) / s2
    return f_hat, g_hat, s2


def mee_to_cartesian_expr(elements: Any, longitude: Any, mu: float) -> tuple[Any, Any]:
    """Body-centered position and velocity from MEE (symbolic or numeric)."""
    p, f, g, h, k = (elements[index] for index in range(5))
    f_hat, g_hat, _ = _equinoctial_frame(h, k)
    cos_l = ca.cos(longitude)
    sin_l = ca.sin(longitude)
    w = 1 + f * cos_l + g * sin_l
    radius = p / w
    position = radius * (cos_l * f_hat + sin_l * g_hat)
    speed = ca.sqrt(mu / p)
    velocity = speed * (-(sin_l + g) * f_hat + (cos_l + f) * g_hat)
    return position, velocity


def mee_to_cartesian(
    elements: np.ndarray, longitude: float, mu: float
) -> tuple[np.ndarray, np.ndarray]:
    position, velocity = mee_to_cartesian_expr(
        ca.DM(np.asarray(elements, dtype=float)), longitude, mu
    )
    return (
        np.asarray(ca.DM(position), dtype=float).reshape(3),
        np.asarray(ca.DM(velocity), dtype=float).reshape(3),
    )


def cartesian_to_mee(
    position: np.ndarray, velocity: np.ndarray, mu: float
) -> tuple[np.ndarray, float]:
    position = np.asarray(position, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    momentum = np.cross(position, velocity)
    momentum_norm = float(np.linalg.norm(momentum))
    if momentum_norm == 0:
        raise ValueError("Degenerate orbit: angular momentum is zero")
    unit_momentum = momentum / momentum_norm
    if unit_momentum[2] <= -1 + 1e-12:
        raise ValueError("Retrograde equatorial orbits are singular in MEE")
    p = momentum_norm**2 / mu
    h = -unit_momentum[1] / (1 + unit_momentum[2])
    k = unit_momentum[0] / (1 + unit_momentum[2])
    s2 = 1 + h**2 + k**2
    f_hat = np.array([1 - k**2 + h**2, 2 * h * k, -2 * k]) / s2
    g_hat = np.array([2 * h * k, 1 + k**2 - h**2, 2 * h]) / s2
    eccentricity_vector = (
        np.cross(velocity, momentum) / mu
        - position / float(np.linalg.norm(position))
    )
    f = float(eccentricity_vector @ f_hat)
    g = float(eccentricity_vector @ g_hat)
    longitude = atan2(float(position @ g_hat), float(position @ f_hat))
    return np.array([p, f, g, h, k], dtype=float), longitude


def gauss_matrix_rows(elements: Any, longitude: Any) -> tuple[Any, ...]:
    """Rows of the MEE Gauss matrix without the common sqrt(p/mu) factor.

    Returns ``(B_p, B_f, B_g, B_h, B_k, B_L_thrust, w)`` where each ``B`` is a
    1x3 row acting on the radial-transverse-normal acceleration.
    """
    p, f, g, h, k = (elements[index] for index in range(5))
    cos_l = ca.cos(longitude)
    sin_l = ca.sin(longitude)
    w = 1 + f * cos_l + g * sin_l
    s2 = 1 + h**2 + k**2
    node_term = h * sin_l - k * cos_l
    row_p = ca.horzcat(0, 2 * p / w, 0)
    row_f = ca.horzcat(
        sin_l,
        ((w + 1) * cos_l + f) / w,
        -node_term * g / w,
    )
    row_g = ca.horzcat(
        -cos_l,
        ((w + 1) * sin_l + g) / w,
        node_term * f / w,
    )
    row_h = ca.horzcat(0, 0, s2 * cos_l / (2 * w))
    row_k = ca.horzcat(0, 0, s2 * sin_l / (2 * w))
    row_l = ca.horzcat(0, 0, node_term / w)
    return row_p, row_f, row_g, row_h, row_k, row_l, w


def steering_direction_expr(
    elements: Any, longitude: Any, weights: Any, smoothing: float = STEERING_SMOOTHING
) -> Any:
    """Radial-transverse-normal unit thrust direction for steering weights."""
    row_p, row_f, row_g, row_h, row_k, _, _ = gauss_matrix_rows(elements, longitude)
    direction = (
        weights[0] * row_p / elements[0]
        + weights[1] * row_f
        + weights[2] * row_g
        + weights[3] * row_h
        + weights[4] * row_k
    ).T
    return direction / ca.sqrt(ca.dot(direction, direction) + smoothing**2)


def osculating_rates_expr(
    elements: Any, longitude: Any, acceleration_rtn: Any, mu: float
) -> tuple[Any, Any]:
    """Gauss variational equations: d(p,f,g,h,k)/dt and dL/dt."""
    row_p, row_f, row_g, row_h, row_k, row_l, w = gauss_matrix_rows(
        elements, longitude
    )
    p = elements[0]
    q = ca.sqrt(p / mu)
    rates = q * ca.vertcat(
        row_p @ acceleration_rtn,
        row_f @ acceleration_rtn,
        row_g @ acceleration_rtn,
        row_h @ acceleration_rtn,
        row_k @ acceleration_rtn,
    )
    longitude_rate = ca.sqrt(mu * p) * (w / p) ** 2 + q * (row_l @ acceleration_rtn)
    return rates, longitude_rate


def averaged_rates_function(
    nodes: int = AVERAGING_NODES,
    smoothing: float = STEERING_SMOOTHING,
) -> ca.Function:
    """Orbit-averaged element rates in units where mu = 1.

    Inputs: elements (p,f,g,h,k), steering weights (5), thrust acceleration
    magnitude. Output: mean d(p,f,g,h,k)/dt. The average over one Keplerian
    period uses dt = dL / Ldot_kepler with Ldot_kepler ∝ w^2, evaluated with
    the trapezoidal rule on uniform true-longitude nodes, which converges
    spectrally for these periodic integrands.
    """
    elements = ca.SX.sym("elements", 5)
    weights = ca.SX.sym("weights", 5)
    acceleration = ca.SX.sym("acceleration")
    total = ca.SX.zeros(5, 1)
    weight_sum = 0
    for node in range(nodes):
        longitude = 2 * pi * node / nodes
        direction = steering_direction_expr(elements, longitude, weights, smoothing)
        rates, _ = osculating_rates_expr(
            elements, longitude, acceleration * direction, 1.0
        )
        w = 1 + elements[1] * cos(longitude) + elements[2] * sin(longitude)
        node_weight = 1 / w**2
        total += node_weight * rates
        weight_sum += node_weight
    return ca.Function(
        "averaged_mee_rates",
        [elements, weights, acceleration],
        [total / weight_sum],
        ["elements", "weights", "acceleration"],
        ["rates"],
    )


def rtn_to_inertial_expr(position: Any, velocity: Any, vector_rtn: Any) -> Any:
    radial = position / ca.norm_2(position)
    normal = ca.cross(position, velocity)
    normal = normal / ca.norm_2(normal)
    transverse = ca.cross(normal, radial)
    return ca.horzcat(radial, transverse, normal) @ vector_rtn


def mean_motion(elements: np.ndarray, mu: float) -> float:
    p, f, g = float(elements[0]), float(elements[1]), float(elements[2])
    eccentricity_squared = min(f * f + g * g, 0.999)
    semimajor_axis = p / (1 - eccentricity_squared)
    return sqrt(mu / semimajor_axis**3)
