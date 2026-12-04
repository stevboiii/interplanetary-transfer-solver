from pathlib import Path
import sys

import numpy as np
from tudatpy.dynamics import environment_setup, propagation_setup, simulator
from tudatpy.interface import spice as tudat_spice

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

from app.ephemeris import BODY_BY_KEY, EphemerisService
from app.propagation import CartesianState, CoastPropagator


START_UTC = "2024-01-01T00:00:00Z"
DURATION_SECONDS = 3600.0
OUTPUT_STEP_SECONDS = 60.0
FORCE_BODIES = ("sun", "earth")
INITIAL_STATE = CartesianState(
    position_km=[-26000000.0, 132600000.0, 57500000.0],
    velocity_km_s=[-30.0, -5.0, -2.0],
    mass_kg=1000.0,
)
MAX_POSITION_DIFFERENCE_METERS = 1.0
MAX_VELOCITY_DIFFERENCE_METERS_PER_SECOND = 1e-3
MAX_ACCELERATION_DIFFERENCE_METERS_PER_SECOND_SQUARED = 1e-10


def main() -> None:
    ephemeris = EphemerisService(BACKEND_ROOT / "kernels")
    ephemeris.load()
    try:
        start_et = ephemeris.utc_to_et(START_UTC)
        end_et = start_et + DURATION_SECONDS
        scipy_result = CoastPropagator(ephemeris).propagate_et(
            start_et,
            end_et,
            INITIAL_STATE,
            OUTPUT_STEP_SECONDS,
            FORCE_BODIES,
            start_utc=START_UTC,
        )
        scipy_initial_acceleration = _point_mass_acceleration(
            ephemeris,
            start_et,
            INITIAL_STATE.position_km,
        )
        tudat_state, tudat_initial_acceleration = _propagate_with_tudat(
            start_et,
            end_et,
        )
    finally:
        ephemeris.unload()

    scipy_final = scipy_result["samples"][-1]
    position_difference = float(
        np.linalg.norm(
            np.asarray(scipy_final["position_km"]) * 1000.0
            - tudat_state[:3]
        )
    )
    velocity_difference = float(
        np.linalg.norm(
            np.asarray(scipy_final["velocity_km_s"]) * 1000.0
            - tudat_state[3:]
        )
    )
    acceleration_difference = float(
        np.linalg.norm(
            scipy_initial_acceleration * 1000.0 - tudat_initial_acceleration
        )
    )
    print(f"Final position difference: {position_difference:.6g} m")
    print(f"Final velocity difference: {velocity_difference:.6g} m/s")
    print(f"Initial acceleration difference: {acceleration_difference:.6g} m/s^2")
    if position_difference > MAX_POSITION_DIFFERENCE_METERS:
        raise AssertionError("TudatPy final position differs beyond tolerance")
    if velocity_difference > MAX_VELOCITY_DIFFERENCE_METERS_PER_SECOND:
        raise AssertionError("TudatPy final velocity differs beyond tolerance")
    if (
        acceleration_difference
        > MAX_ACCELERATION_DIFFERENCE_METERS_PER_SECOND_SQUARED
    ):
        raise AssertionError("TudatPy initial acceleration differs beyond tolerance")


def _point_mass_acceleration(
    ephemeris: EphemerisService,
    epoch: float,
    position_km: list[float],
) -> np.ndarray:
    acceleration = np.zeros(3)
    position = np.asarray(position_km)
    for key in FORCE_BODIES:
        body = BODY_BY_KEY[key]
        body_position = np.asarray(
            ephemeris.state_at_et(epoch, key)["position_km"],
        )
        relative_position = position - body_position
        distance = np.linalg.norm(relative_position)
        acceleration -= (
            body.gravitational_parameter_km3_s2
            * relative_position
            / distance**3
        )
    return acceleration


def _propagate_with_tudat(
    start_et: float,
    end_et: float,
) -> tuple[np.ndarray, np.ndarray]:
    tudat_spice.load_standard_kernels(
        [str(BACKEND_ROOT / "kernels" / "de440.bsp")]
    )
    try:
        body_names = {
            key: BODY_BY_KEY[key].name
            for key in FORCE_BODIES
        }
        bodies_to_create = list(body_names.values())
        body_settings = environment_setup.get_default_body_settings(
            bodies_to_create,
            "SSB",
            "J2000",
        )
        acceleration_settings = {}
        for key, name in body_names.items():
            body_settings.get(name).ephemeris_settings = (
                environment_setup.ephemeris.direct_spice(
                    frame_origin="SSB",
                    frame_orientation="J2000",
                )
            )
            body_settings.get(name).gravity_field_settings = (
                environment_setup.gravity_field.central(
                    BODY_BY_KEY[key].gravitational_parameter_km3_s2 * 1e9
                )
            )
            acceleration_settings[name] = [
                propagation_setup.acceleration.point_mass_gravity()
            ]
        body_settings.add_empty_settings("Spacecraft")
        bodies = environment_setup.create_system_of_bodies(body_settings)
        initial_state = np.asarray(
            INITIAL_STATE.position_km + INITIAL_STATE.velocity_km_s,
            dtype=float,
        ) * 1000.0
        acceleration_models = propagation_setup.create_acceleration_models(
            bodies,
            {"Spacecraft": acceleration_settings},
            ["Spacecraft"],
            ["SSB"],
        )
        integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
            1.0,
            propagation_setup.integrator.CoefficientSets.rk_4,
        )
        propagator_settings = propagation_setup.propagator.translational(
            ["SSB"],
            acceleration_models,
            ["Spacecraft"],
            initial_state,
            start_et,
            integrator_settings,
            propagation_setup.propagator.time_termination(end_et),
            output_variables=[
                propagation_setup.dependent_variable.total_acceleration(
                    "Spacecraft",
                )
            ],
        )
        simulation = simulator.create_dynamics_simulator(
            bodies,
            propagator_settings,
        )
        first_epoch = min(simulation.dependent_variable_history)
        final_epoch = max(simulation.state_history)
        return (
            np.asarray(simulation.state_history[final_epoch]),
            np.asarray(simulation.dependent_variable_history[first_epoch]),
        )
    finally:
        tudat_spice.clear_kernels()


if __name__ == "__main__":
    main()
