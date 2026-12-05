import math

import numpy as np
import pytest

from app.lambert import (
    LambertError,
    propagate_two_body,
    solve_lambert_zero_revolution,
)


def test_zero_revolution_lambert_recovers_quarter_circular_orbit() -> None:
    solution = solve_lambert_zero_revolution(
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        math.pi / 2,
        1.0,
    )

    np.testing.assert_allclose(
        solution.departure_velocity_km_s,
        [0.0, 1.0, 0.0],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        solution.arrival_velocity_km_s,
        [-1.0, 0.0, 0.0],
        atol=1e-8,
    )

    propagated = propagate_two_body(
        np.array([1.0, 0.0, 0.0]),
        solution.departure_velocity_km_s,
        np.array([math.pi / 2]),
        1.0,
    )[0]
    np.testing.assert_allclose(propagated[:3], [0.0, 1.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(propagated[3:], [-1.0, 0.0, 0.0], atol=1e-7)


def test_lambert_rejects_collinear_endpoints() -> None:
    with pytest.raises(LambertError, match="collinear"):
        solve_lambert_zero_revolution(
            np.array([1.0, 0.0, 0.0]),
            np.array([2.0, 0.0, 0.0]),
            1.0,
            1.0,
        )


def test_two_body_propagation_validates_sample_times() -> None:
    with pytest.raises(LambertError, match="inputs are invalid"):
        propagate_two_body(
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([-1.0]),
            1.0,
        )
