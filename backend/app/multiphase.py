"""Multi-phase low-thrust transcription for interplanetary transfers.

Phases (formulation section 9):

* E  escape spiral: departure-body-centered, orbit-averaged MEE, time as the
     independent variable, free duration.
* H  n-body phase: barycentric Cartesian with all force bodies, generalized
     Sundman independent variable, time as a state.
* C  capture spiral: arrival-body-centered, orbit-averaged MEE, free duration,
     ends on the target orbit with free phase.

A spiral phase is omitted when its switch orbit would not lie well above the
endpoint orbit (thrust too high for averaging, or a heliocentric endpoint); the
n-body phase then starts or ends on the endpoint orbit itself.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from math import ceil, degrees, pi, sqrt
from typing import Any, Callable

import casadi as ca
import numpy as np

from app.ephemeris import Body
from app.phases import mee
from app.phases.nbody import build_ephemeris_splines, nbody_functions
from app.phases.seed import (
    AveragedPhaseSeed,
    averaged_spiral_seed,
    cruise_seed,
    mass_after,
    spiral_delta_v,
)
from app.propulsion import (
    STANDARD_GRAVITY_M_S2,
    ConstantPerformanceEngine,
    VariablePerformanceEngine,
)
from app.screening import heliocentric_edelbaum_delta_v


COLLOCATION_DEGREE = 3
FEASIBILITY_TOLERANCE = 1e-7
# IPOPT "acceptable" termination (see the solver options in ``solve``).
ACCEPTABLE_TOLERANCE = 1e-4
ACCEPTABLE_ITERATIONS = 15
ACCEPTABLE_COMPLEMENTARITY = 1e-5
ACCEPTABLE_OBJECTIVE_CHANGE = 1e-7
CONVERGED_STATUSES = ("Solve_Succeeded", "Solved_To_Acceptable_Level")


def optimality_of(termination_status: str) -> str:
    """How far a stage-2 result's optimality is established."""
    if termination_status == "Solve_Succeeded":
        return "optimal"
    if termination_status == "Solved_To_Acceptable_Level":
        return "acceptable"
    return "not_proven"


NBODY_LENGTH_UNIT_KM = 1e6
NBODY_VELOCITY_UNIT_KM_S = 1.0
NBODY_TIME_UNIT_S = 1e6
MAXIMUM_NBODY_ELEMENTS = 400
ENDPOINT_CLEARANCE_RELIEF = 0.995
SPIRAL_MINIMUM_SWITCH_FACTOR = 1.2
SPIRAL_SWITCH_SOI_FRACTION = 0.1
SPIRAL_ECCENTRICITY_LIMIT = 0.7
SUNDMAN_STEP_FOR_SEED = 0.02
MAXIMUM_LOG_TIME_SCALE_CHANGE = 0.4
MINIMUM_THRUST_STAGE = "minimum_thrust"
MAXIMUM_MASS_STAGE = "maximum_final_mass"
THRUST_MULTIPLIER_FLOOR = 0.9
"""Stage 1 stops lowering k here: it only needs a feasible point with margin."""
SPIRAL_SEED_THROTTLE = 0.95
SEED_THRUST_SAMPLES = 9
SEED_DIRECTION_MINIMUM = 1e-9
"""Below this seed thrust fraction an element's direction seed is the seed
velocity direction instead of the (undefined) thrust direction."""
STEERING_SMOOTHING_WEIGHT = 1e-6
"""Weight of the steering-smoothness penalty (sum of squared changes of the
unit steering vectors between neighbouring elements) in the scaled objective."""
MAXIMUM_SEED_THRUST_CHANGE = 0.5
"""Largest change of the seed's required thrust within one n-body element,
as a fraction of the engine thrust."""
LONGITUDE_RANGE = 1.5 * pi
THRUST_MULTIPLIER_FEASIBLE = 1.0 + 1e-6
PATH_FRACTIONS = (0.25, 0.5, 0.75)
TRANSCRIPTION = "multi_phase_low_thrust"


@dataclass
class SpiralPhase:
    name: str
    body: Body
    mu: float
    length_unit: float
    time_unit: float
    fixed_elements: np.ndarray
    switch_p: float
    clearance_radius: float
    elements: int
    eccentricity_limit: float
    seed: AveragedPhaseSeed | None = None


@dataclass
class EngineLimits:
    thrust: float
    specific_impulse: float
    command: float | None


@dataclass
class Setup:
    duration: float
    escape: SpiralPhase | None
    capture: SpiralPhase | None
    departure_elements: np.ndarray
    departure_longitude: float
    target_elements: np.ndarray
    engine: EngineLimits
    splines: Any
    dynamics: ca.Function | None = None
    clearance: ca.Function | None = None
    time_scale_cap: float = 0.0
    nbody_elements: int = 0
    sundman_length: float = 0.0
    seed_times: dict[float, float] = field(default_factory=dict)
    cruise: Any = None
    nbody_mesh: np.ndarray | None = None
    seed_sundman: np.ndarray | None = None
    seed_elapsed: np.ndarray | None = None


def _maximum_thrust_point(propulsion: Any) -> EngineLimits:
    if isinstance(propulsion, ConstantPerformanceEngine):
        return EngineLimits(
            propulsion.thrust_newtons, propulsion.specific_impulse_seconds, None
        )
    if isinstance(propulsion, VariablePerformanceEngine):
        index = int(np.argmax([point.thrust_newtons for point in propulsion.points]))
        point = propulsion.points[index]
        return EngineLimits(
            point.thrust_newtons,
            point.specific_impulse_seconds,
            index / (len(propulsion.points) - 1),
        )
    raise ValueError("Unsupported propulsion model")


def switch_radius(
    mu: float,
    maximum_acceleration_km_s2: float,
    ratio: float,
    sphere_of_influence_km: float,
) -> float:
    """Radius where thrust/gravity reaches ``ratio`` (averaging validity)."""
    return min(
        sqrt(ratio * mu / maximum_acceleration_km_s2),
        SPIRAL_SWITCH_SOI_FRACTION * sphere_of_influence_km,
    )


class MultiPhaseTranscription:
    def __init__(self, optimizer: Any, request: Any, transfer: Any) -> None:
        self.optimizer = optimizer
        self.ephemeris = optimizer.ephemeris
        self.request = request
        self.transfer = transfer
        self.roots = [0.0, *ca.collocation_points(COLLOCATION_DEGREE, "radau")]
        self.coefficients, self.continuity = optimizer._collocation_coefficients(
            self.roots
        )

    # ------------------------------------------------------------------ setup
    def _sphere_of_influence(self, body: Body) -> float:
        sun = self.ephemeris.get_body("sun")
        body_state = self.ephemeris.state_at_et(self.transfer.start_et, body.key)
        sun_state = self.ephemeris.state_at_et(self.transfer.start_et, "sun")
        distance = float(
            np.linalg.norm(
                np.asarray(body_state["position_km"])
                - np.asarray(sun_state["position_km"])
            )
        )
        return distance * (
            body.gravitational_parameter_km3_s2 / sun.gravitational_parameter_km3_s2
        ) ** 0.4

    def _spiral_phase(
        self,
        name: str,
        body: Body,
        elements: np.ndarray,
        endpoint_eccentricity: float,
        endpoint_apoapsis: float,
        engine: EngineLimits,
    ) -> SpiralPhase | None:
        if body.key == "sun":
            return None
        mu = body.gravitational_parameter_km3_s2
        maximum_acceleration = engine.thrust / (self.request.dry_mass_kg * 1000.0)
        radius = switch_radius(
            mu,
            maximum_acceleration,
            self.request.spiral_switch_ratio,
            self._sphere_of_influence(body),
        )
        if radius < SPIRAL_MINIMUM_SWITCH_FACTOR * endpoint_apoapsis:
            return None
        periapsis = elements[0] / (1 + endpoint_eccentricity)
        length = float(elements[0])
        return SpiralPhase(
            name=name,
            body=body,
            mu=mu,
            length_unit=length,
            time_unit=sqrt(length**3 / mu),
            fixed_elements=elements,
            switch_p=radius,
            clearance_radius=min(
                ENDPOINT_CLEARANCE_RELIEF * periapsis,
                self.request.body_min_distance_factor * body.reference_radius_km,
            ),
            elements=self.request.spiral_mesh_elements,
            eccentricity_limit=max(
                SPIRAL_ECCENTRICITY_LIMIT, min(0.95, endpoint_eccentricity + 0.1)
            ),
        )

    def build_setup(self) -> Setup:
        request = self.request
        transfer = self.transfer
        engine = _maximum_thrust_point(transfer.propulsion)
        departure = request.departure_orbit
        departure_a = transfer.departure_body.reference_radius_km + departure.altitude_km
        departure_elements, departure_longitude = mee.keplerian_to_mee(
            departure_a * (1 - departure.eccentricity**2),
            departure.eccentricity,
            np.radians(departure.inclination_deg),
            np.radians(departure.raan_deg),
            np.radians(departure.argument_of_periapsis_deg),
            np.radians(departure.true_anomaly_deg or 0.0),
        )
        target = transfer.target_orbit
        target_a = transfer.arrival_body.reference_radius_km + target.altitude_km
        target_elements, _ = mee.keplerian_to_mee(
            target_a * (1 - target.eccentricity**2),
            target.eccentricity,
            np.radians(target.inclination_deg),
            np.radians(target.raan_deg),
            np.radians(target.argument_of_periapsis_deg),
        )
        escape = self._spiral_phase(
            "escape",
            transfer.departure_body,
            departure_elements,
            departure.eccentricity,
            departure_a * (1 + departure.eccentricity),
            engine,
        )
        capture = self._spiral_phase(
            "capture",
            transfer.arrival_body,
            target_elements,
            target.eccentricity,
            target_a * (1 + target.eccentricity),
            engine,
        )
        splines = build_ephemeris_splines(
            self.ephemeris,
            transfer.force_bodies,
            transfer.start_et,
            transfer.end_et,
        )
        return Setup(
            duration=transfer.end_et - transfer.start_et,
            escape=escape,
            capture=capture,
            departure_elements=departure_elements,
            departure_longitude=departure_longitude,
            target_elements=target_elements,
            engine=engine,
            splines=splines,
        )

    # ------------------------------------------------------------------ seed
    def build_seed(
        self,
        setup: Setup,
        longitude_seed: float,
        neighbor: dict[str, Any] | None = None,
    ) -> bool:
        """Build the seed of every phase and the n-body mesh.

        With ``neighbor`` (a neighbouring grid point's ``warm_start_data``)
        the spiral phases that fit are taken from it (durations, mean
        elements, masses, boundary longitudes) and the n-body seed is built
        between their end states. Returns whether a neighbour spiral was used;
        when a neighbour seed does not fit the transfer, nothing is changed
        and False is returned.
        """
        if neighbor is not None:
            escape = self._neighbor_spiral(setup.escape, neighbor, "escape")
            capture = self._neighbor_spiral(setup.capture, neighbor, "capture")
            if escape is None and capture is None:
                return False
            try:
                self._build_seed(setup, longitude_seed, neighbor, escape, capture)
            except ValueError:
                return False
            return True
        self._build_seed(setup, longitude_seed, None, None, None)
        return False

    def _build_seed(
        self,
        setup: Setup,
        longitude_seed: float,
        neighbor: dict[str, Any] | None,
        neighbor_escape: dict[str, Any] | None,
        neighbor_capture: dict[str, Any] | None,
    ) -> None:
        request = self.request
        transfer = self.transfer
        engine = setup.engine
        duration = setup.duration
        mass = request.initial_mass_kg
        exhaust = engine.specific_impulse
        sun = self.ephemeris.get_body("sun")

        escape_end_elapsed = 0.0
        if setup.escape is not None:
            phase = setup.escape
            escape_longitude = longitude_seed
            if neighbor_escape is not None:
                phase.seed = self._spiral_seed_from(phase, neighbor_escape, mass)
                if neighbor.get("longitude_escape") is not None:
                    escape_longitude = float(neighbor["longitude_escape"])
            else:
                phase.seed = averaged_spiral_seed(
                    mu=phase.mu,
                    elements=phase.fixed_elements,
                    mass=mass,
                    switch_p=phase.switch_p,
                    thrust_newtons=SPIRAL_SEED_THROTTLE * engine.thrust,
                    specific_impulse_seconds=exhaust,
                    backward=False,
                    maximum_duration=0.45 * duration,
                )
            escape_end_elapsed = phase.seed.duration
            escape_mass = phase.seed.mass_at(phase.seed.duration)
            escape_elements = phase.seed.elements_at(phase.seed.duration)
            position, velocity = mee.mee_to_cartesian(
                escape_elements, escape_longitude, phase.mu
            )
            body_state = setup.splines.state_numeric(
                transfer.departure_body.key, escape_end_elapsed
            )
            start_state = np.concatenate(
                (position + body_state[:3], velocity + body_state[3:], [escape_mass])
            )
        else:
            escape_mass = mass
            start_state = np.asarray(transfer.departure_state, dtype=float)

        # Mass guess at the start of the capture spiral (Edelbaum budget).
        departure_heliocentric = setup.splines.state_numeric(
            transfer.departure_body.key, 0.0
        ) - setup.splines.state_numeric("sun", 0.0)
        arrival_heliocentric = setup.splines.state_numeric(
            transfer.arrival_body.key, duration
        ) - setup.splines.state_numeric("sun", duration)
        cruise_delta_v = 0.0
        if transfer.departure_body.key != "sun" and transfer.arrival_body.key != "sun":
            cruise_delta_v = heliocentric_edelbaum_delta_v(
                departure_heliocentric,
                arrival_heliocentric,
                sun.gravitational_parameter_km3_s2,
            )
        tail_delta_v = 0.0
        if setup.escape is not None:
            tail_delta_v += sqrt(setup.escape.mu / setup.escape.switch_p)
        if setup.capture is not None:
            tail_delta_v += sqrt(setup.capture.mu / setup.capture.switch_p)
        capture_start_mass = max(
            request.dry_mass_kg,
            mass_after(escape_mass, cruise_delta_v + tail_delta_v, exhaust),
        )

        capture_start_elapsed = duration
        if setup.capture is not None:
            phase = setup.capture
            capture_delta_v = spiral_delta_v(
                phase.mu, phase.fixed_elements[0], phase.switch_p
            )
            final_mass = max(
                request.dry_mass_kg,
                mass_after(capture_start_mass, capture_delta_v, exhaust),
            )
            capture_longitude = longitude_seed
            if neighbor_capture is not None:
                phase.seed = self._spiral_seed_from(phase, neighbor_capture, mass)
                if neighbor.get("longitude_capture") is not None:
                    capture_longitude = float(neighbor["longitude_capture"])
            else:
                phase.seed = averaged_spiral_seed(
                    mu=phase.mu,
                    elements=phase.fixed_elements,
                    mass=final_mass,
                    switch_p=phase.switch_p,
                    thrust_newtons=SPIRAL_SEED_THROTTLE * engine.thrust,
                    specific_impulse_seconds=exhaust,
                    backward=True,
                    maximum_duration=0.45 * duration,
                )
            capture_start_elapsed = duration - phase.seed.duration
            capture_elements = phase.seed.elements_at(0.0)
            position, velocity = mee.mee_to_cartesian(
                capture_elements, capture_longitude, phase.mu
            )
            body_state = setup.splines.state_numeric(
                transfer.arrival_body.key, capture_start_elapsed
            )
            end_state = np.concatenate(
                (
                    position + body_state[:3],
                    velocity + body_state[3:],
                    [phase.seed.mass_at(0.0)],
                )
            )
        else:
            end_target = self.optimizer.target_state_numeric(
                transfer,
                transfer.arrival_body.reference_radius_km
                + transfer.target_orbit.altitude_km,
                longitude_seed,
            )
            end_state = np.concatenate((end_target, [capture_start_mass]))

        if capture_start_elapsed <= escape_end_elapsed:
            raise ValueError(
                "The spiral phases alone need longer than the transfer duration."
            )

        def body_state_function(key: str) -> Callable[[float], np.ndarray]:
            return lambda elapsed: setup.splines.state_numeric(key, elapsed)

        setup.cruise = cruise_seed(
            start_elapsed=escape_end_elapsed,
            start_state=start_state,
            end_elapsed=capture_start_elapsed,
            end_state=end_state,
            departure_mu=(
                transfer.departure_body.gravitational_parameter_km3_s2
                if transfer.departure_body.key != "sun"
                else None
            ),
            arrival_mu=(
                transfer.arrival_body.gravitational_parameter_km3_s2
                if transfer.arrival_body.key != "sun"
                else None
            ),
            departure_body_state=body_state_function(transfer.departure_body.key),
            arrival_body_state=body_state_function(transfer.arrival_body.key),
            sun_state=body_state_function("sun"),
            sun_mu=sun.gravitational_parameter_km3_s2,
            thrust_newtons=engine.thrust,
            specific_impulse_seconds=exhaust,
            dry_mass=request.dry_mass_kg,
        )

        # Mesh of the n-body phase: equal increments of the Sundman variable.
        elements_per_radian = request.elements_per_revolution / (2 * pi)
        bridge_span = max(
            setup.cruise.capture_start_elapsed - setup.cruise.escape_end_elapsed,
            86400.0,
        )
        setup.time_scale_cap = bridge_span * elements_per_radian / request.mesh_elements
        setup.dynamics, setup.clearance = nbody_functions(
            transfer.force_bodies, setup.splines, setup.time_scale_cap
        )
        elapsed_samples = [escape_end_elapsed]
        sundman_samples = [0.0]
        scale_samples: list[float] = []
        elapsed = escape_end_elapsed

        def time_scale_at(when: float) -> float:
            state = setup.cruise.state_at(when)
            _, scale = setup.dynamics(
                state[:3], state[3:6], state[6], when, np.zeros(3)
            )
            return float(scale)

        current_scale = time_scale_at(elapsed)
        scale_samples.append(current_scale)
        thrust_samples = [setup.cruise.thrust_at(elapsed) / engine.thrust]
        while elapsed < capture_start_elapsed:
            step = min(SUNDMAN_STEP_FOR_SEED * current_scale, capture_start_elapsed - elapsed)
            next_elapsed = elapsed + step
            next_scale = time_scale_at(next_elapsed)
            sundman_samples.append(
                sundman_samples[-1] + 0.5 * step * (1 / current_scale + 1 / next_scale)
            )
            elapsed_samples.append(next_elapsed)
            scale_samples.append(next_scale)
            thrust_samples.append(setup.cruise.thrust_at(next_elapsed) / engine.thrust)
            elapsed, current_scale = next_elapsed, next_scale
        setup.sundman_length = sundman_samples[-1]
        sundman_array = np.asarray(sundman_samples)
        elapsed_array = np.asarray(elapsed_samples)
        log_scale = np.log(np.asarray(scale_samples))
        setup.seed_sundman = sundman_array
        setup.seed_elapsed = elapsed_array

        # Element boundaries: at most 2*pi/elements_per_revolution of Sundman
        # length, at most MAXIMUM_LOG_TIME_SCALE_CHANGE of ln g, and at most
        # MAXIMUM_SEED_THRUST_CHANGE of seed thrust change per element. The
        # second rule refines the transition between planet-dominated and
        # Sun-dominated motion, where g grows by orders of magnitude; the third
        # lets the piecewise-constant thrust follow the seed's thrust profile.
        thrust_array = np.asarray(thrust_samples)
        step_limit = 1.0 / elements_per_radian
        log_limit = MAXIMUM_LOG_TIME_SCALE_CHANGE
        thrust_limit = MAXIMUM_SEED_THRUST_CHANGE
        while True:
            boundaries = [0.0]
            start_s, start_log, start_thrust = 0.0, log_scale[0], thrust_array[0]
            for s_value, log_value, thrust_value in zip(
                sundman_array[1:], log_scale[1:], thrust_array[1:]
            ):
                if (
                    s_value - start_s >= step_limit
                    or abs(log_value - start_log) >= log_limit
                    or np.linalg.norm(thrust_value - start_thrust) >= thrust_limit
                ):
                    boundaries.append(float(s_value))
                    start_s, start_log, start_thrust = s_value, log_value, thrust_value
            if setup.sundman_length - boundaries[-1] < 0.3 * step_limit and len(boundaries) > 1:
                boundaries[-1] = setup.sundman_length
            else:
                boundaries.append(setup.sundman_length)
            if len(boundaries) - 1 <= MAXIMUM_NBODY_ELEMENTS:
                break
            step_limit *= 1.25
            log_limit *= 1.25
            thrust_limit *= 1.25
        setup.nbody_mesh = np.asarray(boundaries) / setup.sundman_length
        setup.nbody_mesh[-1] = 1.0
        setup.nbody_elements = len(boundaries) - 1
        setup.seed_times = {}
        for element in range(setup.nbody_elements):
            for root in (*self.roots, *PATH_FRACTIONS):
                fraction = self._mesh_point(setup, element, root)
                setup.seed_times[fraction] = float(
                    np.interp(fraction * setup.sundman_length, sundman_array, elapsed_array)
                )
        setup.seed_times[1.0] = capture_start_elapsed

    @staticmethod
    def _seed_time(setup: Setup, fraction: float) -> float:
        return float(
            np.interp(
                fraction * setup.sundman_length,
                setup.seed_sundman,
                setup.seed_elapsed,
            )
        )

    @staticmethod
    def _mesh_point(setup: Setup, element: int, local: float) -> float:
        start = setup.nbody_mesh[element]
        width = setup.nbody_mesh[element + 1] - start
        return round(float(start + local * width), 14)

    # ------------------------------------------------------------- transcription
    def _engine(self, command: Any, thrust_curve: Any, isp_curve: Any) -> tuple[Any, Any]:
        propulsion = self.transfer.propulsion
        if isinstance(propulsion, ConstantPerformanceEngine):
            return propulsion.thrust_newtons, propulsion.specific_impulse_seconds
        return thrust_curve(command), isp_curve(command)

    def _polynomial(self, nodes: list[Any], fraction: float) -> Any:
        basis = self.optimizer._lagrange_values(self.roots, fraction)
        return sum((basis[index] * nodes[index] for index in range(len(nodes))), 0)

    def solve(
        self,
        setup: Setup,
        guess_index: int,
        stage: str = MAXIMUM_MASS_STAGE,
        warm_values: list[np.ndarray] | None = None,
        neighbor: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build and solve one NLP.

        ``MINIMUM_THRUST_STAGE`` adds a thrust multiplier k (scaling thrust
        acceleration, not mass flow) and minimizes it, so the seed's thrust
        demand is always attainable. ``MAXIMUM_MASS_STAGE`` fixes k = 1 and
        maximizes final mass, warm-started from the first stage.
        """
        build_started = time.perf_counter()
        request = self.request
        transfer = self.transfer
        mass_unit = request.initial_mass_kg
        dry_scaled = request.dry_mass_kg / mass_unit
        degree = COLLOCATION_DEGREE
        coefficients = self.coefficients
        continuity = self.continuity
        variable_engine = isinstance(transfer.propulsion, VariablePerformanceEngine)
        opti = ca.Opti()
        registry: list[Any] = []

        def new_variable(size: int = 1) -> Any:
            item = opti.variable(size)
            registry.append(item)
            return item

        minimum_thrust_stage = stage == MINIMUM_THRUST_STAGE
        multiplier: Any = opti.variable() if minimum_thrust_stage else 1.0
        thrust_curve = isp_curve = None
        if variable_engine:
            points = transfer.propulsion.points
            grid = np.linspace(0.0, 1.0, len(points)).tolist()
            thrust_curve = ca.interpolant(
                f"thrust_curve_{id(opti)}", "linear", [grid],
                [point.thrust_newtons for point in points],
            )
            isp_curve = ca.interpolant(
                f"isp_curve_{id(opti)}", "linear", [grid],
                [point.specific_impulse_seconds for point in points],
            )
        command_seed = setup.engine.command if variable_engine else None
        averaged_rates = mee.averaged_rates_function()

        equalities: list[Any] = []
        labels: list[dict[str, Any]] = []
        inequalities: list[Any] = []
        initial_values: list[tuple[Any, Any]] = []

        def add_equality(expression: Any, label: dict[str, Any]) -> None:
            equalities.append(expression)
            labels.append(label)

        spiral_rows = lambda phase: {  # noqa: E731
            "_names": ["p", "f", "g", "h", "k", "mass"],
            "_units": [phase.length_unit, 1, 1, 1, 1, mass_unit],
            "_unit_labels": ["km", "-", "-", "-", "-", "kg"],
            "_groups": ["semilatus_rectum", "equinoctial", "equinoctial",
                        "equinoctial", "equinoctial", "mass"],
        }
        nbody_scales = np.array(
            [NBODY_LENGTH_UNIT_KM] * 3
            + [NBODY_VELOCITY_UNIT_KM_S] * 3
            + [mass_unit, NBODY_TIME_UNIT_S]
        )
        nbody_rows = {
            "_names": ["r0", "r1", "r2", "v0", "v1", "v2", "mass", "time"],
            "_units": nbody_scales.tolist(),
            "_unit_labels": ["km"] * 3 + ["km/s"] * 3 + ["kg", "s"],
            "_groups": ["position"] * 3 + ["velocity"] * 3 + ["mass", "time"],
        }

        # ---------------------------------------------------- spiral phases
        def spiral_variables(phase: SpiralPhase) -> dict[str, Any]:
            count = phase.elements
            nodes = [new_variable(6) for _ in range(count + 1)]
            collocation = [[new_variable(6) for _ in range(degree)] for _ in range(count)]
            weights = [new_variable(5) for _ in range(count)]
            throttles = [new_variable() for _ in range(count)]
            commands = [new_variable() for _ in range(count)] if variable_engine else []
            duration_scaled = new_variable()
            duration_reference = phase.seed.duration
            duration = duration_reference * duration_scaled
            scale = np.array([phase.length_unit, 1, 1, 1, 1, mass_unit])
            for element in range(count):
                thrust, isp = self._engine(
                    commands[element] if commands else None, thrust_curve, isp_curve
                )
                element_nodes = [nodes[element], *collocation[element]]
                for point in range(1, degree + 1):
                    state = collocation[element][point - 1]
                    acceleration = (
                        throttles[element] * thrust
                        / (state[5] * mass_unit * 1000.0)
                        * phase.time_unit**2 / phase.length_unit
                    )
                    rates = averaged_rates(state[:5], weights[element], acceleration)
                    mass_rate = -throttles[element] * thrust / (isp * STANDARD_GRAVITY_M_S2)
                    derivative = ca.vertcat(
                        rates * duration / phase.time_unit,
                        mass_rate * duration / mass_unit,
                    )
                    polynomial_derivative = sum(
                        (coefficients[node, point] * element_nodes[node]
                         for node in range(degree + 1)),
                        0,
                    )
                    add_equality(
                        polynomial_derivative - derivative / count,
                        {"phase": phase.name, "kind": "collocation", "element": element,
                         "collocation_point": point, **spiral_rows(phase)},
                    )
                add_equality(
                    nodes[element + 1]
                    - sum((continuity[node] * element_nodes[node]
                           for node in range(degree + 1)), 0),
                    {"phase": phase.name, "kind": "continuity", "element": element,
                     **spiral_rows(phase)},
                )
                add_equality(
                    ca.dot(weights[element], weights[element]) - 1,
                    {"phase": phase.name, "kind": "steering_normalization",
                     "element": element, "_names": ["weights"], "_units": [1],
                     "_unit_labels": ["-"], "_groups": ["steering"]},
                )
                inequalities.extend((throttles[element], 1 - throttles[element]))
                # Box bounds (passed to IPOPT as variable bounds) keep Newton
                # steps in the weights bounded; the normalization alone leaves
                # tangent directions free.
                inequalities.extend((weights[element] + 1, 1 - weights[element]))
                if commands:
                    inequalities.extend((commands[element], 1 - commands[element]))
            inequalities.append(duration_scaled - 0.01)
            inequalities.append(setup.duration / duration_reference - duration_scaled)

            clearance = phase.clearance_radius / phase.length_unit

            def spiral_path(state: Any) -> None:
                # Periapsis p/(1+e) >= r_c, written without sqrt(f^2+g^2),
                # whose curvature is unbounded on circular orbits:
                # p - r_c >= 0 and (p - r_c)^2 >= r_c^2 (f^2 + g^2).
                eccentricity_squared = state[1] ** 2 + state[2] ** 2
                inequalities.append(state[5] - dry_scaled)
                inequalities.append(phase.eccentricity_limit**2 - eccentricity_squared)
                inequalities.append(state[0] - clearance)
                inequalities.append(
                    (state[0] - clearance) ** 2 - clearance**2 * eccentricity_squared
                )

            exempt = 0 if phase.name == "escape" else count
            for index, node in enumerate(nodes):
                if index != exempt:
                    spiral_path(node)
            for element in range(count):
                for state in collocation[element]:
                    spiral_path(state)

            # Seeds.
            seed = phase.seed
            initial_values.append((duration_scaled, 1.0))
            for index, node in enumerate(nodes):
                when = seed.duration * index / count
                initial_values.append(
                    (node, np.concatenate((seed.elements_at(when) / scale[:5],
                                           [seed.mass_at(when) / mass_unit])))
                )
            for element in range(count):
                for point, state in enumerate(collocation[element], start=1):
                    when = seed.duration * (element + self.roots[point]) / count
                    initial_values.append(
                        (state, np.concatenate((seed.elements_at(when) / scale[:5],
                                                [seed.mass_at(when) / mass_unit])))
                    )
                initial_values.append((weights[element], seed.weights))
                initial_values.append((throttles[element], SPIRAL_SEED_THROTTLE))
                if commands:
                    initial_values.append((commands[element], command_seed))
            return {
                "phase": phase,
                "nodes": nodes,
                "collocation": collocation,
                "weights": weights,
                "throttles": throttles,
                "commands": commands,
                "duration": duration,
                "duration_scaled": duration_scaled,
                "scale": scale,
            }

        escape = spiral_variables(setup.escape) if setup.escape else None
        capture = spiral_variables(setup.capture) if setup.capture else None

        if escape is not None:
            phase = setup.escape
            add_equality(
                escape["nodes"][0]
                - ca.DM(np.concatenate((phase.fixed_elements / escape["scale"][:5], [1.0]))),
                {"phase": "escape", "kind": "departure_orbit", **spiral_rows(phase)},
            )
            add_equality(
                escape["nodes"][-1][0] - phase.switch_p / phase.length_unit,
                {"phase": "escape", "kind": "switch_orbit", "_names": ["p"],
                 "_units": [phase.length_unit], "_unit_labels": ["km"],
                 "_groups": ["semilatus_rectum"]},
            )
        if capture is not None:
            phase = setup.capture
            add_equality(
                capture["nodes"][0][0] - phase.switch_p / phase.length_unit,
                {"phase": "capture", "kind": "switch_orbit", "_names": ["p"],
                 "_units": [phase.length_unit], "_unit_labels": ["km"],
                 "_groups": ["semilatus_rectum"]},
            )
            rows = spiral_rows(phase)
            add_equality(
                capture["nodes"][-1][:5] - ca.DM(phase.fixed_elements / capture["scale"][:5]),
                {"phase": "capture", "kind": "target_orbit",
                 **{key: value[:5] for key, value in rows.items()}},
            )

        # ------------------------------------------------------- n-body phase
        count = setup.nbody_elements
        nodes = [new_variable(8) for _ in range(count + 1)]
        collocation = [[new_variable(8) for _ in range(degree)] for _ in range(count)]
        thrust_directions = [new_variable(3) for _ in range(count)]
        throttles = [new_variable() for _ in range(count)]
        commands = [new_variable() for _ in range(count)] if variable_engine else []
        sundman_scaled = new_variable()
        cruise = setup.cruise
        required_thrust = []
        for element in range(count):
            # Time average of the required thrust over the element, so that a
            # piecewise-constant control reproduces the seed's velocity change.
            times = np.array([
                self._seed_time(setup, self._mesh_point(setup, element, fraction))
                for fraction in np.linspace(0.0, 1.0, SEED_THRUST_SAMPLES)
            ])
            thrusts = np.array([cruise.thrust_at(when) for when in times])
            if times[-1] > times[0]:
                average = np.trapezoid(thrusts, times, axis=0) / (times[-1] - times[0])
            else:
                average = thrusts[SEED_THRUST_SAMPLES // 2]
            required_thrust.append(average / setup.engine.thrust)
        seed_multiplier = max(
            1.0, 1.1 * max(float(np.linalg.norm(item)) for item in required_thrust)
        )
        widths = np.diff(setup.nbody_mesh)
        sundman_reference = setup.sundman_length
        sundman_length = sundman_reference * sundman_scaled
        scale_dm = ca.DM(nbody_scales)
        safe_distances = np.array(
            [
                (request.sun_min_distance_factor if body.key == "sun"
                 else request.body_min_distance_factor) * body.reference_radius_km
                for body in transfer.force_bodies
            ]
        )
        path_points: list[tuple[Any, str]] = []

        def physical(state: Any) -> tuple[Any, Any, Any, Any]:
            return (
                state[:3] * NBODY_LENGTH_UNIT_KM,
                state[3:6] * NBODY_VELOCITY_UNIT_KM_S,
                state[6] * mass_unit,
                state[7] * NBODY_TIME_UNIT_S,
            )

        def nbody_path(state: Any) -> None:
            position, _, _, elapsed = physical(state)
            inequalities.append(state[6] - dry_scaled)
            distances = setup.clearance(position, elapsed)
            inequalities.append(distances / ca.DM(safe_distances) - 1)
            path_points.append((state, "nbody"))

        for element in range(count):
            thrust, isp = self._engine(
                commands[element] if commands else None, thrust_curve, isp_curve
            )
            element_nodes = [nodes[element], *collocation[element]]
            for point in range(1, degree + 1):
                state = collocation[element][point - 1]
                position, velocity, mass, elapsed = physical(state)
                # Stage 1 scales thrust and mass flow alike (an engine of k
                # times the thrust at the same specific impulse), so its
                # solution maps exactly onto stage 2 by throttle <- k*throttle.
                delivered = multiplier * throttles[element]
                rates, time_scale = setup.dynamics(
                    position, velocity, mass, elapsed,
                    delivered * thrust * thrust_directions[element],
                )
                mass_rate = -delivered * thrust / (isp * STANDARD_GRAVITY_M_S2)
                full_rates = ca.vertcat(rates[:6], mass_rate, 1)
                derivative = sundman_length * time_scale * full_rates / scale_dm
                polynomial_derivative = sum(
                    (coefficients[node, point] * element_nodes[node]
                     for node in range(degree + 1)),
                    0,
                )
                add_equality(
                    polynomial_derivative - derivative * widths[element],
                    {"phase": "nbody", "kind": "collocation", "element": element,
                     "collocation_point": point, **nbody_rows},
                )
                nbody_path(state)
            add_equality(
                nodes[element + 1]
                - sum((continuity[node] * element_nodes[node]
                       for node in range(degree + 1)), 0),
                {"phase": "nbody", "kind": "continuity", "element": element, **nbody_rows},
            )
            add_equality(
                ca.dot(thrust_directions[element], thrust_directions[element]) - 1,
                {"phase": "nbody", "kind": "thrust_direction_normalization",
                 "element": element, "_names": ["direction"], "_units": [1],
                 "_unit_labels": ["-"], "_groups": ["steering"]},
            )
            inequalities.extend(
                (
                    throttles[element],
                    1 - throttles[element],
                    # Box bounds keep Newton steps in the direction bounded;
                    # the normalization alone leaves tangent directions free.
                    thrust_directions[element] + 1,
                    1 - thrust_directions[element],
                )
            )
            if commands:
                inequalities.extend((commands[element], 1 - commands[element]))
        for node in nodes:
            nbody_path(node)
        inequalities.append(sundman_scaled - 0.05)

        # ------------------------------------------------------- phase links
        escape_duration = escape["duration"] if escape else 0.0
        capture_duration = capture["duration"] if capture else 0.0
        if escape is not None:
            phase = setup.escape
            longitude_escape = new_variable()
            initial_values.append((longitude_escape, guess_longitude(guess_index)))
            inequalities.extend(
                (
                    longitude_escape - guess_longitude(guess_index) + LONGITUDE_RANGE,
                    guess_longitude(guess_index) + LONGITUDE_RANGE - longitude_escape,
                )
            )
            end_elements = escape["nodes"][-1][:5] * ca.DM(escape["scale"][:5])
            relative_position, relative_velocity = mee.mee_to_cartesian_expr(
                end_elements, longitude_escape, phase.mu
            )
            body_state = setup.splines.state(transfer.departure_body.key, escape_duration)
            expected = ca.vertcat(
                body_state[:3] + relative_position,
                body_state[3:6] + relative_velocity,
                escape["nodes"][-1][5] * mass_unit,
                escape_duration,
            )
        else:
            longitude_escape = None
            expected = ca.DM(
                np.concatenate((transfer.departure_state[:6], [request.initial_mass_kg, 0.0]))
            )
        add_equality(
            nodes[0] - expected / scale_dm,
            {"phase": "link", "kind": "escape_to_nbody", **nbody_rows},
        )

        arrival_phase = None
        if capture is not None:
            phase = setup.capture
            longitude_capture = new_variable()
            initial_values.append((longitude_capture, guess_longitude(guess_index)))
            inequalities.extend(
                (
                    longitude_capture - guess_longitude(guess_index) + LONGITUDE_RANGE,
                    guess_longitude(guess_index) + LONGITUDE_RANGE - longitude_capture,
                )
            )
            start_elements = capture["nodes"][0][:5] * ca.DM(capture["scale"][:5])
            relative_position, relative_velocity = mee.mee_to_cartesian_expr(
                start_elements, longitude_capture, phase.mu
            )
            capture_start = setup.duration - capture_duration
            body_state = setup.splines.state(transfer.arrival_body.key, capture_start)
            expected = ca.vertcat(
                body_state[:3] + relative_position,
                body_state[3:6] + relative_velocity,
                capture["nodes"][0][5] * mass_unit,
                capture_start,
            )
            add_equality(
                nodes[-1] - expected / scale_dm,
                {"phase": "link", "kind": "nbody_to_capture", **nbody_rows},
            )
            final_mass_scaled = capture["nodes"][-1][5]
        else:
            longitude_capture = None
            arrival_phase = new_variable()
            initial_values.append((arrival_phase, guess_longitude(guess_index)))
            target_a = (
                transfer.arrival_body.reference_radius_km
                + transfer.target_orbit.altitude_km
            )
            target_position_unit = target_a
            target_velocity_unit = sqrt(
                transfer.arrival_body.gravitational_parameter_km3_s2 / target_a
            )
            target = self._target_state_expr(arrival_phase, target_a)
            position, velocity, _, elapsed = physical(nodes[-1])
            add_equality(
                ca.vertcat(
                    (position - target[:3]) / target_position_unit,
                    (velocity - target[3:6]) / target_velocity_unit,
                    (elapsed - setup.duration) / NBODY_TIME_UNIT_S,
                ),
                {"phase": "nbody", "kind": "target_orbit",
                 "_names": ["r0", "r1", "r2", "v0", "v1", "v2", "time"],
                 "_units": [target_position_unit] * 3 + [target_velocity_unit] * 3
                 + [NBODY_TIME_UNIT_S],
                 "_unit_labels": ["km"] * 3 + ["km/s"] * 3 + ["s"],
                 "_groups": ["position"] * 3 + ["velocity"] * 3 + ["time"]},
            )
            inequalities.extend((arrival_phase, 2 * pi - arrival_phase))
            final_mass_scaled = nodes[-1][6]

        # Seeds of the n-body phase.
        cruise = setup.cruise
        initial_values.append((sundman_scaled, 1.0))
        for index, node in enumerate(nodes):
            when = self._seed_time(setup, float(setup.nbody_mesh[index]))
            initial_values.append((node, self._nbody_seed(cruise, when, nbody_scales)))
        for element in range(count):
            for point, state in enumerate(collocation[element], start=1):
                when = self._seed_time(
                    setup, self._mesh_point(setup, element, self.roots[point])
                )
                initial_values.append((state, self._nbody_seed(cruise, when, nbody_scales)))
        control_scale = seed_multiplier if minimum_thrust_stage else max(
            1.0, max(float(np.linalg.norm(item)) for item in required_thrust)
        )
        for element in range(count):
            thrust_seed = required_thrust[element] / control_scale
            activity = float(np.linalg.norm(thrust_seed))
            if activity > SEED_DIRECTION_MINIMUM:
                direction_seed = thrust_seed / activity
            else:
                # Ballistic seed arc: point along the seed velocity.
                when = self._seed_time(setup, float(setup.nbody_mesh[element]))
                direction_seed = unit_vector(cruise.state_at(when)[3:6])
            initial_values.append((thrust_directions[element], direction_seed))
            initial_values.append((throttles[element], min(1.0, activity)))
            if commands:
                initial_values.append((commands[element], command_seed))
        if minimum_thrust_stage:
            initial_values.append((multiplier, seed_multiplier))
            inequalities.append(multiplier - THRUST_MULTIPLIER_FLOOR)

        # Steering smoothness: a tiny penalty on the change of steering
        # between neighbouring elements. Where the engine coasts the steering
        # does not affect the dynamics, so without it those directions are
        # flat in the Lagrangian and IPOPT drifts along them; the penalty pins
        # them to their neighbours. Its weight keeps its effect on the final
        # mass far below the reported precision (Section 9.7 of the
        # formulation).
        steering_sequences = [thrust_directions]
        for info in (escape, capture):
            if info is not None:
                steering_sequences.append(info["weights"])
        steering_penalty = sum(
            (
                ca.sumsqr(sequence[index + 1] - sequence[index])
                for sequence in steering_sequences
                for index in range(len(sequence) - 1)
            ),
            ca.MX(0),
        )
        objective = multiplier if minimum_thrust_stage else -final_mass_scaled

        opti.subject_to(ca.vertcat(*equalities) == 0)
        opti.subject_to(ca.vertcat(*inequalities) >= 0)
        opti.minimize(objective + STEERING_SMOOTHING_WEIGHT * steering_penalty)
        if neighbor is not None:
            initial_values.extend(
                self._neighbor_initial_values(
                    neighbor,
                    {"escape": escape, "capture": capture},
                    {"longitude_escape": longitude_escape,
                     "longitude_capture": longitude_capture},
                )
            )
        for variable, value in initial_values:
            opti.set_initial(variable, value)
        if warm_values is not None:
            for variable, value in zip(registry, warm_values):
                opti.set_initial(variable, value)

        initial_guess_diagnostics = {
            "method": (
                "minimum_thrust_stage_solution" if warm_values is not None
                else "neighboring_grid_solution" if neighbor is not None
                else "edelbaum_spirals_with_tangential_tails_and_bridge_cruise"
            ),
            **self._defect_diagnostics(
                lambda expression: opti.value(expression, opti.initial()),
                equalities,
                labels,
            ),
        }
        solver_options: dict[str, Any] = {
            "print_time": False,
            "detect_simple_bounds": True,
            "ipopt.print_level": 0,
            "ipopt.max_iter": request.max_iterations,
            "ipopt.nlp_scaling_method": "gradient-based",
            "ipopt.nlp_scaling_max_gradient": 10.0,
            "ipopt.tol": 1e-9,
            "ipopt.constr_viol_tol": FEASIBILITY_TOLERANCE,
            # Coast arcs make the throttle cone and the spiral steering
            # degenerate (zero gradients where the engine is off), so IPOPT
            # can stall with a feasible iterate and a dual residual just above
            # the barrier tolerance. Accept such a point once it meets the
            # physical feasibility requirement and the objective has stopped
            # changing.
            "ipopt.acceptable_tol": ACCEPTABLE_TOLERANCE,
            "ipopt.acceptable_iter": ACCEPTABLE_ITERATIONS,
            "ipopt.acceptable_constr_viol_tol": FEASIBILITY_TOLERANCE,
            "ipopt.acceptable_compl_inf_tol": ACCEPTABLE_COMPLEMENTARITY,
            "ipopt.acceptable_obj_change_tol": ACCEPTABLE_OBJECTIVE_CHANGE,
        }
        stop_callback = None
        if minimum_thrust_stage:
            # Stage 1 only has to find a feasible transfer at k <= 1; stop at
            # the first such iterate instead of converging the minimum of k.
            stop_callback = FeasibleThrustStop(
                opti.x, opti.g, opti.lbg, opti.ubg, multiplier
            )
            solver_options["iteration_callback"] = stop_callback
            # CasADi's simple-bound detection moves single-variable rows of g
            # into variable bounds, and the iteration callback then receives
            # arrays that do not match its declared (full) sizes: an
            # out-of-bounds read that crashed the process (access violation)
            # depending on memory layout. Keep every row in g for this stage.
            solver_options["detect_simple_bounds"] = False
        opti.solver("ipopt", solver_options)
        variables = {
            "escape": escape,
            "capture": capture,
            "nbody": {
                "nodes": nodes,
                "collocation": collocation,
                "thrust_directions": thrust_directions,
                "throttles": throttles,
                "commands": commands,
                "sundman_length": sundman_length,
            },
            "longitude_escape": longitude_escape,
            "longitude_capture": longitude_capture,
            "arrival_phase": arrival_phase,
            "final_mass_scaled": final_mass_scaled,
            "path_points": path_points,
        }
        build_seconds = time.perf_counter() - build_started
        solve_started = time.perf_counter()
        try:
            solution = opti.solve()
            value_of = solution.value
            stats = solution.stats()
            error = None
        except RuntimeError as exc:
            value_of = opti.debug.value
            stats = opti.stats()
            solution = None
            error = str(exc)

        solve_seconds = time.perf_counter() - solve_started
        attempt = {
            "initial_guess_index": guess_index,
            "stage": stage,
            "timing_seconds": {"nlp_build": build_seconds, "ipopt": solve_seconds},
            "initial_guess_method": initial_guess_diagnostics["method"],
            "initial_guess_fallback_reason": None,
            "solver_converged": bool(stats.get("success", False))
            or str(stats.get("return_status")) in CONVERGED_STATUSES,
            "termination_status": str(stats.get("return_status", "unknown")),
            "iterations": int(stats.get("iter_count", 0)),
            "final_iteration": self.optimizer._final_iteration_diagnostics(stats),
            "iteration_trace": self.optimizer._iteration_trace(stats),
            "initial_guess_diagnostics": initial_guess_diagnostics,
            "final_defect_diagnostics": self._defect_diagnostics(
                value_of, equalities, labels
            ),
            "scaling": self._scaling(setup),
            "feasible": False,
            "maximum_constraint_violation": None,
        }
        if error is not None:
            attempt["error"] = error
        try:
            attempt["steering_smoothness_penalty"] = STEERING_SMOOTHING_WEIGHT * float(
                np.asarray(value_of(steering_penalty), dtype=float).reshape(-1)[0]
            )
        except (RuntimeError, ValueError):
            attempt["steering_smoothness_penalty"] = None
        if minimum_thrust_stage:
            attempt["stopped_at_feasible_thrust"] = bool(
                stop_callback is not None and stop_callback.stopped
            )
            attempt["seed_thrust_multiplier"] = seed_multiplier
            attempt["thrust_multiplier"] = float(
                np.asarray(value_of(multiplier), dtype=float).reshape(-1)[0]
            )
        if minimum_thrust_stage:
            # Stage 1 only needs a feasible point: keep an unconverged iterate
            # when it satisfies every constraint.
            try:
                violation = max(
                    float(np.max(np.abs(np.concatenate(batch_values(value_of, equalities))))),
                    max(0.0, -float(np.min(np.concatenate(
                        batch_values(value_of, inequalities)
                    )))),
                )
            except (RuntimeError, ValueError):
                violation = float("inf")
            attempt["maximum_constraint_violation"] = violation
            attempt["feasible"] = violation <= FEASIBILITY_TOLERANCE
            if solution is None and not attempt["feasible"]:
                return {"attempt": attempt, "candidate": None, "values": None}
        if minimum_thrust_stage:
            # Stage 2 uses k = 1: the stage-1 transfer is kept exactly by
            # scaling the n-body throttles by k (thrust and mass flow).
            scaled_ids = {id(item) for item in throttles}
            return {
                "attempt": attempt,
                "candidate": None,
                "values": batch_values(value_of, registry),
                "thrust_scaled_positions": [
                    index for index, item in enumerate(registry) if id(item) in scaled_ids
                ],
            }

        # An unconverged final iterate (for example Maximum_Iterations_Exceeded
        # after a stall) is still kept when it satisfies every constraint: it
        # is a valid transfer whose optimality is not proven.
        def evaluate(values: Callable[[Any], Any]) -> tuple[dict[str, Any], float, bool] | None:
            try:
                equality_values = np.concatenate(batch_values(values, equalities))
                inequality_values = np.concatenate(batch_values(values, inequalities))
                violation = max(
                    float(np.max(np.abs(equality_values))),
                    max(0.0, -float(np.min(inequality_values))),
                )
                if not np.isfinite(violation):
                    raise ValueError("non-finite constraint values")
                result = self._candidate(setup, variables, values)
            except (RuntimeError, ValueError):
                return None
            ok = (
                violation <= FEASIBILITY_TOLERANCE
                and result["minimum_mass_kg"] >= request.dry_mass_kg - 1e-6
                and result["minimum_distance_margin_km"] >= -1e-3
            )
            return result, violation, ok

        evaluated = evaluate(value_of)
        if evaluated is None and solution is not None:
            raise RuntimeError("A converged stage-2 solution could not be evaluated.")
        attempt["optimality"] = optimality_of(attempt["termination_status"])
        source = "maximum_final_mass_stage"
        if (evaluated is None or not evaluated[2]) and warm_values is not None:
            # Stage 2 lost feasibility (for example it diverged before the
            # iteration limit). The stage-1 transfer it started from, with the
            # n-body throttles scaled by k, is itself a feasible transfer at
            # the available thrust: return it, flagged as not optimal.
            assignments = [
                ca.vec(variable) == ca.DM(np.asarray(value, dtype=float).reshape(-1))
                for variable, value in zip(registry, warm_values)
            ]
            fallback = evaluate(lambda expression: opti.value(expression, assignments))
            if fallback is not None and fallback[2]:
                evaluated = fallback
                source = "minimum_thrust_stage"
                attempt["optimality"] = "not_proven"
        if evaluated is None:
            return {"attempt": attempt, "candidate": None, "values": None}
        candidate, maximum_violation, feasible = evaluated
        candidate["optimality"] = attempt["optimality"]
        candidate["source"] = source
        attempt.update(
            {
                "feasible": feasible,
                "candidate_source": source,
                "maximum_constraint_violation": maximum_violation,
                "terminal_position_residual_km": candidate["terminal_position_residual_km"],
                "terminal_velocity_residual_km_s": candidate["terminal_velocity_residual_km_s"],
                "minimum_mass_kg": candidate["minimum_mass_kg"],
                "minimum_distance_margin_km": candidate["minimum_distance_margin_km"],
                "maximum_direction_norm_error": candidate["maximum_direction_norm_error"],
            }
        )
        candidate["feasible"] = feasible
        candidate["maximum_constraint_violation"] = maximum_violation
        candidate["attempt"] = attempt
        return {"attempt": attempt, "candidate": candidate, "values": None}

    # ------------------------------------------------------ neighbour seeding
    def _warm_start_data(
        self,
        variables: dict[str, Any],
        vector: Callable[[Any], np.ndarray],
        scalar: Callable[[Any], float],
    ) -> dict[str, Any]:
        """The spiral phases of this solution, to seed a neighbouring grid
        point (same endpoint orbits, nearby epochs).

        States are kept scaled; their scales depend only on the endpoint
        orbits, which every point of a grid shares.
        """
        transfer = self.transfer

        def spiral(info: dict[str, Any] | None) -> dict[str, Any] | None:
            if info is None:
                return None
            return {
                "elements": info["phase"].elements,
                "length_unit_km": info["phase"].length_unit,
                "duration_seconds": scalar(info["duration"]),
                "nodes": [vector(item).tolist() for item in info["nodes"]],
                "collocation": [[vector(item).tolist() for item in element]
                                for element in info["collocation"]],
                "weights": [vector(item).tolist() for item in info["weights"]],
                "throttles": [scalar(item) for item in info["throttles"]],
                "commands": [scalar(item) for item in info["commands"]],
            }

        return {
            "transcription": TRANSCRIPTION,
            "initial_mass_kg": self.request.initial_mass_kg,
            "departure_body": transfer.departure_body.key,
            "arrival_body": transfer.arrival_body.key,
            "escape": spiral(variables["escape"]),
            "capture": spiral(variables["capture"]),
            "longitude_escape": (
                scalar(variables["longitude_escape"])
                if variables["longitude_escape"] is not None else None
            ),
            "longitude_capture": (
                scalar(variables["longitude_capture"])
                if variables["longitude_capture"] is not None else None
            ),
        }

    def _neighbor_spiral(
        self, phase: SpiralPhase | None, data: dict[str, Any], key: str
    ) -> dict[str, Any] | None:
        """The neighbour's spiral for ``phase`` if it fits this point."""
        saved = data.get(key)
        if phase is None or not isinstance(saved, dict):
            return None
        variable_engine = isinstance(self.transfer.propulsion, VariablePerformanceEngine)
        try:
            fits = (
                data.get("transcription") == TRANSCRIPTION
                and abs(float(data["initial_mass_kg"]) - self.request.initial_mass_kg) <= 1e-9
                and data.get("departure_body") == self.transfer.departure_body.key
                and data.get("arrival_body") == self.transfer.arrival_body.key
                and int(saved["elements"]) == phase.elements
                and abs(float(saved["length_unit_km"]) - phase.length_unit)
                <= 1e-9 * phase.length_unit
                and bool(saved["commands"]) == variable_engine
                and 0.0 < float(saved["duration_seconds"])
                and len(saved["nodes"]) == phase.elements + 1
                and np.all(np.isfinite(np.asarray(saved["nodes"], dtype=float)))
            )
        except (KeyError, TypeError, ValueError):
            return None
        return saved if fits else None

    @staticmethod
    def _spiral_seed_from(phase: SpiralPhase, saved: dict[str, Any], mass_unit: float) -> AveragedPhaseSeed:
        nodes = np.asarray(saved["nodes"], dtype=float)
        duration = float(saved["duration_seconds"])
        times = np.linspace(0.0, duration, len(nodes))
        scale = np.array([phase.length_unit, 1, 1, 1, 1])

        def elements_at(when: float) -> np.ndarray:
            return np.array([
                np.interp(when, times, nodes[:, column]) for column in range(5)
            ]) * scale

        def mass_at(when: float) -> float:
            return float(np.interp(when, times, nodes[:, 5]) * mass_unit)

        return AveragedPhaseSeed(
            duration=duration,
            elements_at=elements_at,
            mass_at=mass_at,
            weights=np.asarray(saved["weights"][0], dtype=float),
        )

    def _neighbor_initial_values(
        self, data: dict[str, Any], spirals: dict[str, Any], extras: dict[str, Any]
    ) -> list[tuple[Any, Any]]:
        """Initial values of the spiral phases copied from a neighbouring grid
        point (``build_seed`` already used its spiral durations, end states
        and boundary longitudes, so the n-body seed connects to them)."""
        values: list[tuple[Any, Any]] = []

        def phase_weights(info: dict[str, Any]) -> np.ndarray:
            return np.asarray(info["phase"].seed.weights, dtype=float)

        for key in ("escape", "capture"):
            info = spirals[key]
            saved = self._neighbor_spiral(info["phase"] if info else None, data, key)
            if saved is None:
                continue
            values.append((info["duration_scaled"], 1.0))
            for variable, value in zip(info["nodes"], saved["nodes"]):
                values.append((variable, np.asarray(value, dtype=float)))
            for element, saved_element in zip(info["collocation"], saved["collocation"]):
                for variable, value in zip(element, saved_element):
                    values.append((variable, np.asarray(value, dtype=float)))
            for variable, value in zip(info["weights"], saved["weights"]):
                weight = np.asarray(value, dtype=float)
                norm = float(np.linalg.norm(weight))
                values.append((variable, weight / norm if norm > 0 else phase_weights(info)))
            for variable, value in zip(info["throttles"], saved["throttles"]):
                values.append((variable, float(np.clip(value, 0.0, 1.0))))
            for variable, value in zip(info["commands"], saved["commands"]):
                values.append((variable, float(np.clip(value, 0.0, 1.0))))
            longitude = extras.get(f"longitude_{key}")
            if longitude is not None and data.get(f"longitude_{key}") is not None:
                values.append((longitude, float(data[f"longitude_{key}"])))
        return values

    # --------------------------------------------------------------- helpers
    def _target_state_expr(self, phase: Any, semimajor_axis: float) -> Any:
        transfer = self.transfer
        eccentricity = transfer.target_orbit.eccentricity
        semilatus_rectum = semimajor_axis * (1 - eccentricity**2)
        radius = semilatus_rectum / (1 + eccentricity * ca.cos(phase))
        position = ca.vertcat(radius * ca.cos(phase), radius * ca.sin(phase), 0)
        speed = sqrt(transfer.arrival_body.gravitational_parameter_km3_s2 / semilatus_rectum)
        velocity = speed * ca.vertcat(-ca.sin(phase), eccentricity + ca.cos(phase), 0)
        from app.orbits import perifocal_transform

        rotation = ca.DM(
            perifocal_transform(
                transfer.target_orbit.inclination_deg,
                transfer.target_orbit.raan_deg,
                transfer.target_orbit.argument_of_periapsis_deg,
            )
        )
        return ca.vertcat(
            ca.DM(transfer.arrival_body_position_km) + rotation @ position,
            ca.DM(transfer.arrival_body_velocity_km_s) + rotation @ velocity,
        )

    @staticmethod
    def _nbody_seed(cruise: Any, elapsed: float, scales: np.ndarray) -> np.ndarray:
        state = cruise.state_at(elapsed)
        return np.concatenate((state, [elapsed])) / scales

    def _scaling(self, setup: Setup) -> dict[str, Any]:
        def spiral(phase: SpiralPhase | None) -> dict[str, Any] | None:
            if phase is None:
                return None
            return {
                "length_unit_km": phase.length_unit,
                "time_unit_seconds": phase.time_unit,
                "state_coordinates": "p/length_unit, f, g, h, k, m/initial_mass",
            }

        return {
            "transcription": TRANSCRIPTION,
            "mass_scale_kg": self.request.initial_mass_kg,
            "escape": spiral(setup.escape),
            "capture": spiral(setup.capture),
            "nbody": {
                "length_unit_km": NBODY_LENGTH_UNIT_KM,
                "velocity_unit_km_s": NBODY_VELOCITY_UNIT_KM_S,
                "time_unit_seconds": NBODY_TIME_UNIT_S,
                "independent_variable": (
                    "generalized Sundman s: dt/ds = (sum mu_b/d_b^3 + 1/T_cap^2)^(-1/2)"
                ),
                "time_scale_cap_seconds": setup.time_scale_cap,
                "state_coordinates": "r/L, v/V, m/initial_mass, (t - t0)/T",
            },
            "objective": "-final_mass / initial_mass",
        }

    @staticmethod
    def _defect_diagnostics(
        value_of: Callable[[Any], Any],
        equalities: list[Any],
        labels: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Worst equality residuals, scaled and physical, per phase and quantity."""
        maximum_scaled = 0.0
        maximum_location: dict[str, Any] | None = None
        worst: dict[str, dict[str, Any]] = {}
        try:
            all_values = batch_values(value_of, equalities)
        except (RuntimeError, ValueError):
            return {"available": False}
        for values, raw_label in zip(all_values, labels):
            label = {key: value for key, value in raw_label.items() if not key.startswith("_")}
            names = raw_label.get("_names", [])
            for row, scaled_value in enumerate(values):
                magnitude = abs(float(scaled_value))
                name = names[row] if row < len(names) else str(row)
                if magnitude > maximum_scaled:
                    maximum_scaled = magnitude
                    maximum_location = {**label, "component": name}
                group = raw_label["_groups"][row] if row < len(raw_label.get("_groups", [])) else "other"
                key = f"{label.get('phase', 'unknown')}.{group}"
                physical = magnitude * float(raw_label["_units"][row])
                if physical > worst.get(key, {}).get("physical", -1.0):
                    worst[key] = {
                        **label,
                        "component": name,
                        "scaled": magnitude,
                        "physical": physical,
                        "unit": raw_label["_unit_labels"][row],
                    }
        return {
            "available": True,
            "maximum_scaled_residual": maximum_scaled,
            "maximum_scaled_location": maximum_location,
            "worst_by_quantity": worst,
        }

    def _candidate(
        self,
        setup: Setup,
        variables: dict[str, Any],
        value_of: Callable[[Any], Any],
    ) -> dict[str, Any]:
        request = self.request
        transfer = self.transfer
        mass_unit = request.initial_mass_kg
        nbody = variables["nbody"]
        count = setup.nbody_elements
        propulsion = transfer.propulsion

        registered: list[Any] = []

        def register(item: Any) -> None:
            if isinstance(item, (list, tuple)):
                for child in item:
                    register(child)
            elif isinstance(item, (ca.MX, ca.SX)):
                registered.append(item)

        for key in ("escape", "capture"):
            info = variables[key]
            if info is not None:
                register([info["nodes"], info["collocation"], info["weights"],
                          info["throttles"], info["commands"], info["duration"]])
        register([nbody["nodes"], nbody["collocation"], nbody["thrust_directions"],
                  nbody["throttles"], nbody["commands"], nbody["sundman_length"],
                  variables["final_mass_scaled"]])
        for key in ("longitude_escape", "longitude_capture", "arrival_phase"):
            if variables[key] is not None:
                register(variables[key])
        cache = {
            id(item): value
            for item, value in zip(registered, batch_values(value_of, registered))
        }

        def vector(expression: Any) -> np.ndarray:
            return cache[id(expression)]

        def scalar(expression: Any) -> float:
            return float(cache[id(expression)][0])

        trajectory: list[dict[str, Any]] = []
        controls: list[dict[str, Any]] = []
        phases: dict[str, Any] = {}
        minimum_mass = request.initial_mass_kg
        spiral_margins: list[float] = []

        def spiral_output(
            info: dict[str, Any] | None,
            start_elapsed: float,
            boundary_longitude: float,
            backward: bool,
        ) -> None:
            nonlocal minimum_mass
            if info is None:
                return
            phase: SpiralPhase = info["phase"]
            element_count = phase.elements
            duration = scalar(info["duration"])
            scale = info["scale"]
            node_values = [vector(node) for node in info["nodes"]]
            collocation_values = [[vector(state) for state in element]
                                  for element in info["collocation"]]
            weights = [vector(weight) for weight in info["weights"]]
            throttles = [scalar(throttle) for throttle in info["throttles"]]
            commands = [float(np.clip(scalar(command), 0, 1)) for command in info["commands"]]

            fractions = [0.0, *PATH_FRACTIONS]
            sample_times: list[float] = []
            sample_states: list[np.ndarray] = []
            sample_elements: list[int] = []
            for element in range(element_count):
                element_nodes = [node_values[element], *collocation_values[element]]
                for fraction in fractions:
                    state = self._polynomial(element_nodes, fraction)
                    sample_times.append(duration * (element + fraction) / element_count)
                    sample_states.append(np.asarray(state, dtype=float))
                    sample_elements.append(element)
            sample_times.append(duration)
            sample_states.append(node_values[-1])
            sample_elements.append(element_count - 1)
            physical_elements = [state[:5] * scale[:5] for state in sample_states]
            rates = np.array([mee.mean_motion(item, phase.mu) for item in physical_elements])
            increments = np.concatenate(
                ([0.0], np.cumsum(0.5 * (rates[1:] + rates[:-1]) * np.diff(sample_times)))
            )
            if backward:
                longitudes = boundary_longitude + increments
            else:
                longitudes = boundary_longitude - (increments[-1] - increments)

            for index, (when, state) in enumerate(zip(sample_times, sample_states)):
                element = sample_elements[index]
                command = commands[element] if commands else None
                performance = propulsion.operating_point(command)
                relative_position, relative_velocity = mee.mee_to_cartesian(
                    physical_elements[index], float(longitudes[index]), phase.mu
                )
                body_state = setup.splines.state_numeric(
                    phase.body.key, start_elapsed + when
                )
                direction_rtn = np.asarray(
                    ca.DM(mee.steering_direction_expr(
                        ca.DM(physical_elements[index] / [phase.length_unit, 1, 1, 1, 1]),
                        float(longitudes[index]),
                        ca.DM(weights[element]),
                    )),
                    dtype=float,
                ).reshape(3)
                direction = np.asarray(
                    ca.DM(mee.rtn_to_inertial_expr(
                        ca.DM(relative_position), ca.DM(relative_velocity),
                        ca.DM(direction_rtn),
                    )),
                    dtype=float,
                ).reshape(3)
                mass = float(state[5] * mass_unit)
                minimum_mass = min(minimum_mass, mass)
                if index < len(sample_times) - 1:
                    trajectory.append(
                        {
                            "phase": f"{phase.name}_spiral",
                            "representation": "mean_elements",
                            "elapsed_seconds": start_elapsed + when,
                            "et_seconds": transfer.start_et + start_elapsed + when,
                            "position_km": (body_state[:3] + relative_position).tolist(),
                            "velocity_km_s": (body_state[3:] + relative_velocity).tolist(),
                            "mass_kg": mass,
                            "thrust_newtons": throttles[element] * performance.thrust_newtons,
                            "specific_impulse_seconds": performance.specific_impulse_seconds,
                            "thrust_direction": direction.tolist(),
                            "engine_activity_fraction": throttles[element],
                            "operating_command": command,
                        }
                    )
                eccentricity = float(np.hypot(state[1], state[2]))
                if not (
                    (phase.name == "escape" and when == 0.0)
                    or (phase.name == "capture" and index == len(sample_times) - 1)
                ):
                    spiral_margins.append(
                        physical_elements[index][0] / (1 + eccentricity)
                        - phase.clearance_radius
                    )

            for element in range(element_count):
                command = commands[element] if commands else None
                performance = propulsion.operating_point(command)
                controls.append(
                    {
                        "phase": f"{phase.name}_spiral",
                        "start_seconds": start_elapsed + duration * element / element_count,
                        "end_seconds": start_elapsed + duration * (element + 1) / element_count,
                        "thrust_newtons": throttles[element] * performance.thrust_newtons,
                        "specific_impulse_seconds": performance.specific_impulse_seconds,
                        "thrust_direction": None,
                        "steering_law": "orbit_averaged_locally_optimal",
                        "steering_weights": weights[element].tolist(),
                        "engine_activity_fraction": throttles[element],
                        "operating_command": command,
                    }
                )
            phases[phase.name] = {
                "kind": "orbit_averaged_mee_spiral",
                "body": phase.body.key,
                "start_elapsed_seconds": start_elapsed,
                "end_elapsed_seconds": start_elapsed + duration,
                "duration_seconds": duration,
                "mesh_elements": element_count,
                "switch_semilatus_rectum_km": phase.switch_p,
                "clearance_radius_km": phase.clearance_radius,
                "length_unit_km": phase.length_unit,
                "time_unit_seconds": phase.time_unit,
                "boundary_longitude_rad": boundary_longitude,
                "node_elements": [
                    (value[:5] * scale[:5]).tolist() for value in node_values
                ],
                "node_masses_kg": [float(value[5] * mass_unit) for value in node_values],
                "steering_weights": [weight.tolist() for weight in weights],
                "throttles": throttles,
                "operating_commands": commands or None,
                "start_true_longitude_rad": float(longitudes[0]),
                "end_true_longitude_rad": float(longitudes[-1]),
            }

        escape_duration = scalar(variables["escape"]["duration"]) if variables["escape"] else 0.0
        capture_duration = (
            scalar(variables["capture"]["duration"]) if variables["capture"] else 0.0
        )
        if variables["escape"] is not None:
            spiral_output(
                variables["escape"], 0.0, scalar(variables["longitude_escape"]), False
            )

        # n-body phase.
        node_values = [vector(node) for node in nbody["nodes"]]
        collocation_values = [[vector(state) for state in element]
                              for element in nbody["collocation"]]
        direction_values = [vector(item) for item in nbody["thrust_directions"]]
        throttle_values = [scalar(throttle) for throttle in nbody["throttles"]]
        command_values = [float(np.clip(scalar(command), 0, 1)) for command in nbody["commands"]]
        scales = np.array([NBODY_LENGTH_UNIT_KM] * 3 + [NBODY_VELOCITY_UNIT_KM_S] * 3
                          + [mass_unit, NBODY_TIME_UNIT_S])
        nbody_trace = []
        for element in range(count):
            command = command_values[element] if command_values else None
            performance = propulsion.operating_point(command)
            activity = float(np.clip(throttle_values[element], 0.0, 1.0))
            direction = (
                unit_vector(direction_values[element]) if activity > 1e-12 else np.zeros(3)
            )
            element_nodes = [node_values[element], *collocation_values[element]]
            for fraction in (0.0, *PATH_FRACTIONS):
                state = np.asarray(self._polynomial(element_nodes, fraction), dtype=float) * scales
                minimum_mass = min(minimum_mass, float(state[6]))
                trajectory.append(
                    {
                        "phase": "nbody",
                        "representation": "osculating_cartesian",
                        "elapsed_seconds": float(state[7]),
                        "et_seconds": transfer.start_et + float(state[7]),
                        "position_km": state[:3].tolist(),
                        "velocity_km_s": state[3:6].tolist(),
                        "mass_kg": float(state[6]),
                        "thrust_newtons": activity * performance.thrust_newtons,
                        "specific_impulse_seconds": performance.specific_impulse_seconds,
                        "thrust_direction": direction.tolist(),
                        "engine_activity_fraction": activity,
                        "operating_command": command,
                    }
                )
            start = node_values[element] * scales
            end = node_values[element + 1] * scales
            controls.append(
                {
                    "phase": "nbody",
                    "start_seconds": float(start[7]),
                    "end_seconds": float(end[7]),
                    "thrust_newtons": activity * performance.thrust_newtons,
                    "specific_impulse_seconds": performance.specific_impulse_seconds,
                    "thrust_direction": direction.tolist(),
                    "engine_activity_fraction": activity,
                    "operating_command": command,
                }
            )
            nbody_trace.append(float(start[7]))
        nbody_start = node_values[0] * scales
        nbody_end = node_values[-1] * scales
        minimum_mass = min(minimum_mass, float(nbody_end[6]))
        phases["nbody"] = {
            "kind": "regularized_nbody",
            "start_elapsed_seconds": float(nbody_start[7]),
            "end_elapsed_seconds": float(nbody_end[7]),
            "mesh_elements": count,
            "sundman_length_rad": scalar(nbody["sundman_length"]),
            "time_scale_cap_seconds": setup.time_scale_cap,
            "start_state": nbody_start[:7].tolist(),
            "end_state": nbody_end[:7].tolist(),
            "element_start_elapsed_seconds": nbody_trace + [float(nbody_end[7])],
        }

        if variables["capture"] is not None:
            spiral_output(
                variables["capture"],
                setup.duration - capture_duration,
                scalar(variables["longitude_capture"]),
                True,
            )
        final_mass = float(scalar(variables["final_mass_scaled"]) * mass_unit)
        minimum_mass = min(minimum_mass, final_mass)

        # Final sample and terminal residuals.
        target_a = transfer.arrival_body.reference_radius_km + transfer.target_orbit.altitude_km
        if variables["capture"] is not None:
            capture_phase = phases["capture"]
            final_elements = np.asarray(capture_phase["node_elements"][-1])
            final_longitude = capture_phase["end_true_longitude_rad"]
            relative_position, relative_velocity = mee.mee_to_cartesian(
                final_elements, final_longitude, setup.capture.mu
            )
            target_position, target_velocity = mee.mee_to_cartesian(
                setup.target_elements, final_longitude, setup.capture.mu
            )
            arrival_true_anomaly = (
                final_longitude
                - np.radians(transfer.target_orbit.raan_deg)
                - np.radians(transfer.target_orbit.argument_of_periapsis_deg)
            )
            final_position = transfer.arrival_body_position_km + relative_position
            final_velocity = transfer.arrival_body_velocity_km_s + relative_velocity
            terminal_position_residual = float(np.linalg.norm(relative_position - target_position))
            terminal_velocity_residual = float(np.linalg.norm(relative_velocity - target_velocity))
            phase_definition = (
                "True anomaly on the target orbit estimated from the mean longitude of "
                "the orbit-averaged capture spiral; the averaged model does not resolve "
                "the fast angle, so the arrival phase is free"
            )
            final_command = phases["capture"]["operating_commands"]
            final_performance = propulsion.operating_point(
                final_command[-1] if final_command else None
            )
            final_activity = phases["capture"]["throttles"][-1]
        else:
            arrival_true_anomaly = scalar(variables["arrival_phase"])
            target = self.optimizer.target_state_numeric(transfer, target_a, arrival_true_anomaly)
            final_position = nbody_end[:3]
            final_velocity = nbody_end[3:6]
            terminal_position_residual = float(np.linalg.norm(final_position - target[:3]))
            terminal_velocity_residual = float(np.linalg.norm(final_velocity - target[3:]))
            phase_definition = "Osculating target-orbit true anomaly at the arrival epoch"
            final_performance = propulsion.operating_point(
                command_values[-1] if command_values else None
            )
            final_activity = float(np.clip(throttle_values[-1], 0.0, 1.0))
        trajectory.append(
            {
                "phase": "arrival",
                "representation": (
                    "mean_elements" if variables["capture"] is not None
                    else "osculating_cartesian"
                ),
                "elapsed_seconds": setup.duration,
                "et_seconds": transfer.end_et,
                "position_km": np.asarray(final_position).tolist(),
                "velocity_km_s": np.asarray(final_velocity).tolist(),
                "mass_kg": final_mass,
                "thrust_newtons": final_activity * final_performance.thrust_newtons,
                "specific_impulse_seconds": final_performance.specific_impulse_seconds,
                "thrust_direction": [0.0, 0.0, 0.0],
                "engine_activity_fraction": final_activity,
                "operating_command": None,
            }
        )
        trajectory.sort(key=lambda sample: sample["elapsed_seconds"])
        controls.sort(key=lambda control: control["start_seconds"])

        # Clearance in the n-body phase (all bodies, every node and collocation point).
        minimum_by_body = {body.key: float("inf") for body in transfer.force_bodies}
        for state, _ in variables["path_points"]:
            values = vector(state) * scales
            distances = np.asarray(
                setup.clearance(values[:3], values[7]), dtype=float
            ).reshape(-1)
            for body, distance in zip(transfer.force_bodies, distances):
                minimum_by_body[body.key] = min(minimum_by_body[body.key], float(distance))
        limits = {
            body.key: (
                request.sun_min_distance_factor if body.key == "sun"
                else request.body_min_distance_factor
            ) * body.reference_radius_km
            for body in transfer.force_bodies
        }
        margins = [minimum_by_body[key] - limits[key] for key in minimum_by_body]
        margins.extend(spiral_margins)
        limiting_body = min(minimum_by_body, key=minimum_by_body.get)
        maximum_direction_norm_error = max(
            (abs(float(np.linalg.norm(direction)) - 1.0) for direction in direction_values),
            default=0.0,
        )
        warm_start_data = self._warm_start_data(variables, vector, scalar)
        return {
            "warm_start_data": warm_start_data,
            "final_mass_kg": final_mass,
            "minimum_mass_kg": minimum_mass,
            "minimum_distance_margin_km": float(min(margins)),
            "minimum_distance": {
                "minimum_distance_km": minimum_by_body[limiting_body],
                "limiting_body": limiting_body,
                "by_body_km": minimum_by_body,
                "required_minimum_distance_km": limits,
                "scope": (
                    "n-body phase nodes and collocation points; spiral phases are "
                    "checked by periapsis against their clearance radius"
                ),
                "spiral_minimum_periapsis_margin_km": (
                    float(min(spiral_margins)) if spiral_margins else None
                ),
            },
            "terminal_position_residual_km": terminal_position_residual,
            "terminal_velocity_residual_km_s": terminal_velocity_residual,
            "maximum_direction_norm_error": maximum_direction_norm_error,
            "arrival_true_anomaly_deg": degrees(arrival_true_anomaly) % 360,
            "arrival_phase_definition": phase_definition,
            "trajectory": trajectory,
            "control_history": controls,
            "phases": phases,
            "phase_durations_seconds": {
                "escape": escape_duration,
                "nbody": float(nbody_end[7] - nbody_start[7]),
                "capture": capture_duration,
            },
        }


class FeasibleThrustStop(ca.Callback):
    """IPOPT iteration callback: stop once every constraint holds to
    ``FEASIBILITY_TOLERANCE`` and the thrust multiplier is at most 1.

    It reads the constraint values ``g`` that IPOPT passes in and compares
    them with the (constant) bounds, and reads k straight from ``x`` by index.
    Reading g avoids re-evaluating the whole constraint graph each iteration.
    The solver must run without ``detect_simple_bounds`` so that the arrays
    IPOPT passes match the sizes declared here (see ``solve``)."""

    def __init__(self, x: Any, g: Any, lower: Any, upper: Any, multiplier: Any) -> None:
        ca.Callback.__init__(self)
        self._sizes = (x.numel(), g.numel())
        self._lower = np.asarray(ca.evalf(lower), dtype=float).reshape(-1)
        self._upper = np.asarray(ca.evalf(upper), dtype=float).reshape(-1)
        columns = ca.jacobian(multiplier, x).sparsity().get_col()
        if len(columns) != 1:
            raise ValueError("The thrust multiplier must be a single decision variable.")
        self._multiplier_index = int(columns[0])
        names = ca.nlpsol_out()
        self._x_index = names.index("x")
        self._g_index = names.index("g")
        self.stopped = False
        self.construct("feasible_thrust_stop", {})

    def get_n_in(self) -> int:
        return ca.nlpsol_n_out()

    def get_n_out(self) -> int:
        return 1

    def get_name_in(self, index: int) -> str:
        return ca.nlpsol_out(index)

    def get_name_out(self, index: int) -> str:
        return "stop"

    def get_sparsity_in(self, index: int) -> Any:
        name = ca.nlpsol_out(index)
        if name == "f":
            return ca.Sparsity.scalar()
        if name in ("x", "lam_x"):
            return ca.Sparsity.dense(self._sizes[0])
        if name in ("g", "lam_g"):
            return ca.Sparsity.dense(self._sizes[1])
        return ca.Sparsity(0, 0)

    def eval(self, arguments: list[Any]) -> list[Any]:
        x = np.asarray(arguments[self._x_index], dtype=float).reshape(-1)
        g = np.asarray(arguments[self._g_index], dtype=float).reshape(-1)
        violation = float(np.max(np.maximum(self._lower - g, g - self._upper), initial=0.0))
        multiplier = float(x[self._multiplier_index])
        self.stopped = (
            violation <= FEASIBILITY_TOLERANCE
            and multiplier <= THRUST_MULTIPLIER_FEASIBLE
        )
        return [1 if self.stopped else 0]


def unit_vector(vector: Any) -> np.ndarray:
    values = np.asarray(vector, dtype=float).reshape(-1)
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm <= 0.0:
        return np.array([1.0, 0.0, 0.0])
    return values / norm


def batch_values(
    value_of: Callable[[Any], Any], expressions: list[Any]
) -> list[np.ndarray]:
    """Evaluate many expressions with one CasADi function evaluation."""
    if not expressions:
        return []
    flat = [ca.vec(ca.MX(expression)) for expression in expressions]
    sizes = [item.numel() for item in flat]
    values = np.asarray(value_of(ca.vertcat(*flat)), dtype=float).reshape(-1)
    offsets = np.concatenate(([0], np.cumsum(sizes)))
    return [values[offsets[i]:offsets[i + 1]] for i in range(len(expressions))]


def guess_longitude(guess_index: int) -> float:
    return (0.0, pi, pi / 2)[guess_index % 3]


def solve_multiphase(
    optimizer: Any,
    request: Any,
    transfer: Any,
    screening_estimate: dict[str, Any],
    warm_start: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Solve one transfer; ``warm_start`` may carry a neighbouring grid
    point's ``warm_start_data``, tried before the cold seed of guess 0."""
    transcription = MultiPhaseTranscription(optimizer, request, transfer)
    setup = transcription.build_setup()
    attempts: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    reasons: list[str] = []

    def attempt_pair(guess_index: int, neighbor: dict[str, Any] | None) -> bool:
        """Stage 1 then stage 2; True when a feasible candidate was found."""
        first = transcription.solve(
            setup, guess_index, MINIMUM_THRUST_STAGE, neighbor=neighbor
        )
        attempts.append(first["attempt"])
        multiplier = first["attempt"].get("thrust_multiplier")
        if first["values"] is None:
            reasons.append(
                "The minimum-thrust stage stopped "
                f"({first['attempt']['termination_status']}) without reaching a "
                "feasible point; a feasible transfer is not ruled out."
            )
            return False
        if multiplier > THRUST_MULTIPLIER_FEASIBLE:
            if first["attempt"]["solver_converged"]:
                reasons.append(
                    f"The transfer needs {multiplier:.3g} times the available thrust "
                    "for this time of flight (minimum-thrust stage)."
                )
            else:
                reasons.append(
                    "The minimum-thrust stage stopped "
                    f"({first['attempt']['termination_status']}) at a feasible "
                    f"transfer needing {multiplier:.3g} times the available thrust; "
                    "a lower multiple was not ruled out."
                )
            return False
        # Keep the stage-1 trajectory at k = 1: throttle sigma becomes k*sigma.
        warm_values = [np.array(value, copy=True) for value in first["values"]]
        for position in first["thrust_scaled_positions"]:
            # k <= 1 + 1e-6, so clipping to the throttle bound changes nothing
            # beyond the feasibility tolerance.
            warm_values[position] = np.minimum(warm_values[position] * multiplier, 1.0)
        outcome = transcription.solve(
            setup, guess_index, MAXIMUM_MASS_STAGE, warm_values=warm_values
        )
        outcome["attempt"]["continuation"] = {
            "minimum_thrust_stage": first["attempt"],
        }
        attempts.append(outcome["attempt"])
        candidate = outcome["candidate"]
        if candidate is not None and candidate["feasible"]:
            candidates.append(candidate)
            return True
        return False

    neighbor = warm_start.get("warm_start_data") if isinstance(warm_start, dict) else None
    neighbor_solved = False
    if isinstance(neighbor, dict) and transcription.build_seed(
        setup, guess_longitude(0), neighbor=neighbor
    ):
        neighbor_solved = attempt_pair(0, neighbor)
    for guess_index in range(request.initial_guess_count):
        if guess_index == 0 and neighbor_solved:
            continue
        transcription.build_seed(setup, guess_longitude(guess_index))
        attempt_pair(guess_index, None)

    best = max(candidates, key=lambda item: item["final_mass_kg"]) if candidates else None
    if best is not None:
        status = "optimized"
        optimization_status = (
            "converged" if best["optimality"] != "not_proven" else "feasible_unconverged"
        )
    else:
        status = (
            "infeasible" if any(item["solver_converged"] for item in attempts) else "failed"
        )
        optimization_status = status
    reason = None if best is not None else (" ".join(dict.fromkeys(reasons)) or None)
    if best is not None and best.get("source") == "minimum_thrust_stage":
        reason = (
            f"The maximum-final-mass stage stopped ({best['attempt']['termination_status']}) "
            "without a feasible iterate; the returned transfer is the feasible "
            "minimum-thrust-stage solution at the available thrust, so its final "
            "mass is not optimized."
        )
    elif best is not None and best["optimality"] == "not_proven":
        reason = (
            f"IPOPT stopped ({best['attempt']['termination_status']}) before proving "
            "optimality; the returned transfer satisfies every constraint, but a "
            "higher final mass may exist."
        )
    solver_attempt = best["attempt"] if best is not None else attempts[-1]
    phase_summary = {
        "escape": (
            {"present": True, "body": setup.escape.body.key,
             "switch_semilatus_rectum_km": setup.escape.switch_p,
             "mesh_elements": setup.escape.elements}
            if setup.escape else {"present": False}
        ),
        "nbody": {"present": True, "mesh_elements": setup.nbody_elements,
                  "elements_per_revolution": request.elements_per_revolution,
                  "cruise_mesh_elements": request.mesh_elements},
        "capture": (
            {"present": True, "body": setup.capture.body.key,
             "switch_semilatus_rectum_km": setup.capture.switch_p,
             "mesh_elements": setup.capture.elements}
            if setup.capture else {"present": False}
        ),
    }
    return {
        "status": status,
        "optimization_status": optimization_status,
        "verification_status": "not_performed",
        "reason": reason,
        "departure_utc": request.departure_utc,
        "arrival_utc": request.arrival_utc,
        "departure_body": transfer.departure_body.key,
        "arrival_body": transfer.arrival_body.key,
        "frame": "J2000",
        "origin": "SOLAR SYSTEM BARYCENTER",
        "force_bodies": [body.key for body in transfer.force_bodies],
        "optimizer": {
            "method": "direct collocation",
            "transcription": TRANSCRIPTION,
            "scheme": "Radau",
            "degree": COLLOCATION_DEGREE,
            "mesh_elements": request.mesh_elements,
            "phases": phase_summary,
            "initial_guess_method": solver_attempt.get("initial_guess_method", "unknown"),
            "engine_control_model": "throttle_times_unit_direction",
            "spiral_steering_model": "orbit_averaged_locally_optimal_weights",
            "path_constraint_samples_per_element": COLLOCATION_DEGREE + 1,
            "scaling": solver_attempt["scaling"],
        },
        "solver": {
            "name": "IPOPT",
            "termination_status": solver_attempt["termination_status"],
            "converged": solver_attempt["solver_converged"],
            "optimality": solver_attempt.get("optimality"),
            "iterations": solver_attempt["iterations"],
            "final_iteration": solver_attempt["final_iteration"],
            "iteration_trace": solver_attempt["iteration_trace"],
            "nlp_scaling": {"method": "gradient-based", "maximum_gradient": 10.0},
            "initial_guess_diagnostics": solver_attempt["initial_guess_diagnostics"],
            "final_defect_diagnostics": solver_attempt.get("final_defect_diagnostics"),
            "attempts": [
                {
                    "initial_guess_index": item["initial_guess_index"],
                    "termination_status": item["termination_status"],
                    "iterations": item["iterations"],
                    "converged": item["solver_converged"],
                    "final_iteration": item["final_iteration"],
                    "iteration_trace": item["iteration_trace"],
                    "initial_guess_diagnostics": item["initial_guess_diagnostics"],
                    "final_defect_diagnostics": item.get("final_defect_diagnostics"),
                }
                for item in attempts
            ],
        },
        "feasibility": {
            "passed": best is not None,
            "maximum_constraint_violation": best["maximum_constraint_violation"] if best else None,
            "terminal_position_residual_km": best["terminal_position_residual_km"] if best else None,
            "terminal_velocity_residual_km_s": (
                best["terminal_velocity_residual_km_s"] if best else None
            ),
            "minimum_mass_kg": best["minimum_mass_kg"] if best else None,
            "minimum_distance_margin_km": best["minimum_distance_margin_km"] if best else None,
            "tolerance": FEASIBILITY_TOLERANCE,
        },
        "initial_guess_attempts": attempts,
        "metrics": (
            {
                "initial_mass_kg": request.initial_mass_kg,
                "dry_mass_kg": request.dry_mass_kg,
                "final_mass_kg": best["final_mass_kg"],
                "propellant_consumed_kg": request.initial_mass_kg - best["final_mass_kg"],
                "phase_durations_seconds": best["phase_durations_seconds"],
            }
            if best else None
        ),
        "arrival_phase": (
            {
                "true_anomaly_deg": best["arrival_true_anomaly_deg"],
                "definition": best["arrival_phase_definition"],
            }
            if best else None
        ),
        "minimum_distance": best["minimum_distance"] if best else None,
        "control_history": best["control_history"] if best else None,
        "phases": best["phases"] if best else None,
        "warm_start_data": best["warm_start_data"] if best else None,
        "propulsion": {
            "kind": transfer.propulsion.kind,
            "standard_gravity_m_s2": STANDARD_GRAVITY_M_S2,
            "variable_performance_interpolation": (
                "piecewise linear over uniformly spaced normalized commands"
                if transfer.propulsion.kind == "variable" else None
            ),
        },
        "trajectory": best["trajectory"] if best else None,
        "screening": screening_estimate,
    }
