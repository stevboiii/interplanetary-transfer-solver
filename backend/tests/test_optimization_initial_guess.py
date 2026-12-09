import math

import numpy as np
import pytest

from app.ephemeris import Body
from app.optimization import TransferOptimizer
from app.orbits import OrbitService
from app.schemas import TransferOptimizationRequest
from app import multiphase
from app.multiphase import MultiPhaseTranscription
from app.screening import ScreeningResult


SUN = Body("sun", "Sun", 10, 10, 132712440041.27942, 696340.0)
EARTH = Body("earth", "Earth", 399, 399, 398600.435436, 6378.1366)
MARS = Body("mars", "Mars", 499, 4, 42828.375816, 3389.5)


class CircularEphemeris:
    def __init__(self) -> None:
        self.bodies = {body.key: body for body in (SUN, EARTH, MARS)}
        self.orbits = {
            "earth": (149597870.7, 0.0),
            "mars": (227939200.0, 0.7),
        }

    def utc_to_et(self, utc: str) -> float:
        return float(utc)

    def get_body(self, body_key: str) -> Body:
        return self.bodies[body_key.lower()]

    def validate_et(self, _: float, body_key: str) -> Body:
        return self.get_body(body_key)

    def state_at(self, utc: str, body_key: str) -> dict[str, object]:
        return self.state_at_et(self.utc_to_et(utc), body_key)

    def state_at_et(self, et: float, body_key: str) -> dict[str, object]:
        body = self.get_body(body_key)
        if body_key == "sun":
            position = np.zeros(3)
            velocity = np.zeros(3)
        else:
            radius, phase_at_epoch = self.orbits[body_key]
            mean_motion = math.sqrt(SUN.gravitational_parameter_km3_s2 / radius**3)
            phase = phase_at_epoch + mean_motion * et
            position = np.array(
                [radius * math.cos(phase), radius * math.sin(phase), 0.0]
            )
            velocity = mean_motion * np.array(
                [-radius * math.sin(phase), radius * math.cos(phase), 0.0]
            )
        return {
            "body": body.key,
            "et_seconds": et,
            "position_km": position.tolist(),
            "velocity_km_s": velocity.tolist(),
        }


def build_request() -> TransferOptimizationRequest:
    return TransferOptimizationRequest.model_validate(
        {
            "departure_utc": "0",
            "arrival_utc": "10000000",
            "departure_body": "earth",
            "arrival_body": "mars",
            "departure_orbit": {
                "altitude_km": 300,
                "eccentricity": 0,
                "inclination_deg": 0,
                "raan_deg": 0,
                "argument_of_periapsis_deg": 0,
                "true_anomaly_deg": 0,
            },
            "target_orbit": {
                "altitude_km": 500,
                "eccentricity": 0,
                "inclination_deg": 0,
                "raan_deg": 0,
                "argument_of_periapsis_deg": 0,
            },
            "initial_mass_kg": 1000,
            "dry_mass_kg": 900,
            "propulsion": {
                "kind": "constant",
                "thrust_newtons": 0.5,
                "specific_impulse_seconds": 3000,
            },
            "force_bodies": ["sun", "earth", "mars"],
            "mesh_elements": 12,
        }
    )


def multiphase_request() -> TransferOptimizationRequest:
    return build_request().model_copy(
        update={"arrival_utc": str(600 * 86400), "dry_mass_kg": 500.0}
    )


def test_multiphase_setup_places_spirals_between_endpoint_orbits_and_switch() -> None:
    ephemeris = CircularEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
    request = multiphase_request()
    transfer = optimizer.prepare_transfer(request)
    transcription = MultiPhaseTranscription(optimizer, request, transfer)

    setup = transcription.build_setup()
    transcription.build_seed(setup, 0.0)

    escape, capture = setup.escape, setup.capture
    assert escape is not None and capture is not None
    max_acceleration = 0.5 / (request.dry_mass_kg * 1000)
    assert escape.switch_p == pytest.approx(
        math.sqrt(0.01 * EARTH.gravitational_parameter_km3_s2 / max_acceleration)
    )
    # The default 1.1 R clearance lies above a 300 km parking orbit, so the
    # spiral is only required to stay above (almost) its starting periapsis.
    assert escape.clearance_radius == pytest.approx(0.995 * (EARTH.reference_radius_km + 300))
    assert capture.clearance_radius == pytest.approx(1.1 * MARS.reference_radius_km)
    assert escape.seed.elements_at(escape.seed.duration)[0] == pytest.approx(
        escape.switch_p, rel=1e-6
    )
    np.testing.assert_allclose(
        capture.seed.elements_at(capture.seed.duration), capture.fixed_elements, atol=1e-9
    )
    assert capture.seed.elements_at(0.0)[0] == pytest.approx(capture.switch_p, rel=1e-6)
    assert request.initial_mass_kg > escape.seed.mass_at(escape.seed.duration)
    assert capture.seed.mass_at(capture.seed.duration) >= request.dry_mass_kg
    cruise = setup.cruise
    assert 0 < cruise.escape_end_elapsed < cruise.capture_start_elapsed
    assert setup.nbody_elements >= request.mesh_elements
    times = [setup.seed_times[key] for key in sorted(setup.seed_times)]
    assert all(later >= earlier for earlier, later in zip(times, times[1:]))
    assert times[0] == pytest.approx(escape.seed.duration)
    assert times[-1] == pytest.approx(600 * 86400 - capture.seed.duration)


def test_neighbor_spirals_seed_the_spiral_phases_and_cruise_ends() -> None:
    ephemeris = CircularEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
    request = multiphase_request()
    transfer = optimizer.prepare_transfer(request)
    transcription = MultiPhaseTranscription(optimizer, request, transfer)
    setup = transcription.build_setup()
    transcription.build_seed(setup, 0.0)
    escape = setup.escape
    count = escape.elements
    scale = np.array([escape.length_unit, 1, 1, 1, 1])

    def spiral(phase, duration):
        nodes = [
            np.concatenate((
                phase.seed.elements_at(phase.seed.duration * index / count) / scale,
                [phase.seed.mass_at(phase.seed.duration * index / count) / request.initial_mass_kg],
            )).tolist()
            for index in range(count + 1)
        ]
        return {
            "elements": count, "length_unit_km": phase.length_unit,
            "duration_seconds": duration, "nodes": nodes,
            "collocation": [[node] * 3 for node in nodes[:-1]],
            "weights": [[2.0, 0, 0, 0, 0]] * count, "throttles": [0.9] * count,
            "commands": [],
        }

    neighbor = {
        "transcription": multiphase.TRANSCRIPTION,
        "initial_mass_kg": request.initial_mass_kg,
        "departure_body": "earth", "arrival_body": "mars",
        "escape": spiral(escape, 1.2 * escape.seed.duration),
        "capture": None,
        "longitude_escape": 1.0, "longitude_capture": None,
    }
    assert transcription.build_seed(setup, 0.0, neighbor=neighbor)
    assert setup.escape.seed.duration == pytest.approx(neighbor["escape"]["duration_seconds"])
    assert setup.cruise.start_elapsed == pytest.approx(setup.escape.seed.duration)

    mismatched = {**neighbor, "escape": {**neighbor["escape"], "elements": count + 1}}
    assert not transcription.build_seed(setup, 0.0, neighbor=mismatched)


def test_optimizer_screens_out_underpowered_interplanetary_transfer() -> None:
    ephemeris = CircularEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
    request = build_request().model_copy(
        update={"mesh_elements": 4, "max_iterations": 100}
    )

    result = optimizer.optimize(request)

    assert result["status"] == "infeasible"
    assert result["optimization_status"] == "screened"
    assert result["solver"]["termination_status"] == "not_run"
    assert result["metrics"] is None
    assert "propellant-limited delta-v" in result["reason"]
    assert result["screening"]["estimated_delta_v_km_s"] > (
        result["screening"]["available_delta_v_km_s"]
    )


def _fake_attempt(stage: str, multiplier: float | None, converged: bool = True) -> dict:
    return {
        "initial_guess_index": 0,
        "initial_guess_method": "multi_phase_spiral_bridge",
        "termination_status": (
            "Solve_Succeeded" if converged else "Maximum_Iterations_Exceeded"
        ),
        "solver_converged": converged,
        "iterations": 10,
        "final_iteration": None,
        "iteration_trace": [],
        "initial_guess_diagnostics": {},
        "scaling": {},
        "stage": stage,
        "thrust_multiplier": multiplier,
    }


@pytest.mark.parametrize(
    ("multiplier", "converged"), [(3.0, True), (0.8, True), (1.7, False)]
)
def test_multiphase_thrust_continuation_orchestration(
    monkeypatch: pytest.MonkeyPatch, multiplier: float, converged: bool
) -> None:
    from app import multiphase

    ephemeris = CircularEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
    monkeypatch.setattr(
        optimizer,
        "screen",
        lambda request, transfer: ScreeningResult(True, None, {"applied": False}),
    )
    calls: list[tuple[str, object]] = []

    def fake_solve(self, setup, guess_index, stage=multiphase.MAXIMUM_MASS_STAGE,
                   warm_values=None, neighbor=None):
        calls.append((stage, warm_values))
        if stage == multiphase.MINIMUM_THRUST_STAGE:
            return {
                "attempt": _fake_attempt(stage, multiplier, converged),
                "candidate": None,
                "values": [np.array([1.0, 2.0]), np.array([5.0])],
                "thrust_scaled_positions": [0],
            }
        return {"attempt": _fake_attempt(stage, None), "candidate": None}

    monkeypatch.setattr(multiphase.MultiPhaseTranscription, "solve", fake_solve)

    result = optimizer.optimize(multiphase_request())

    assert result["optimizer"]["transcription"] == multiphase.TRANSCRIPTION
    assert result["status"] == ("infeasible" if converged else "failed")
    assert result["metrics"] is None
    if multiplier > 1:
        assert [stage for stage, _ in calls] == [multiphase.MINIMUM_THRUST_STAGE]
        assert f"{multiplier:.3g} times the available thrust" in result["reason"]
        assert ("not ruled out" in result["reason"]) is (not converged)
    else:
        assert [stage for stage, _ in calls] == [
            multiphase.MINIMUM_THRUST_STAGE,
            multiphase.MAXIMUM_MASS_STAGE,
        ]
        warm = calls[1][1]
        np.testing.assert_allclose(warm[0], [0.8, 1.6])
        np.testing.assert_allclose(warm[1], [5.0])
        continuation = result["initial_guess_attempts"][1]["continuation"]
        assert continuation["minimum_thrust_stage"]["thrust_multiplier"] == 0.8


@pytest.mark.parametrize("neighbor_feasible", [True, False])
def test_multiphase_tries_neighbor_seed_before_cold_seed(
    monkeypatch: pytest.MonkeyPatch, neighbor_feasible: bool
) -> None:
    from app import multiphase

    ephemeris = CircularEphemeris()
    optimizer = TransferOptimizer(ephemeris, OrbitService(ephemeris))
    monkeypatch.setattr(
        optimizer,
        "screen",
        lambda request, transfer: ScreeningResult(True, None, {"applied": False}),
    )
    seeds: list[object] = []

    def fake_solve(self, setup, guess_index, stage=multiphase.MAXIMUM_MASS_STAGE,
                   warm_values=None, neighbor=None):
        if stage == multiphase.MINIMUM_THRUST_STAGE:
            seeds.append(neighbor)
            multiplier = 0.95 if (neighbor is not None and neighbor_feasible) else 2.0
            return {
                "attempt": _fake_attempt(stage, multiplier),
                "candidate": None,
                "values": [np.array([1.0])],
                "thrust_scaled_positions": [0],
            }
        return {
            "attempt": _fake_attempt(stage, None),
            "candidate": {
                "feasible": True, "final_mass_kg": 700.0, "optimality": "optimal",
                "maximum_constraint_violation": 0.0,
                "terminal_position_residual_km": 0.0,
                "terminal_velocity_residual_km_s": 0.0, "minimum_mass_kg": 700.0,
                "minimum_distance_margin_km": 1.0, "phase_durations_seconds": {},
                "arrival_true_anomaly_deg": 0.0, "arrival_phase_definition": "",
                "minimum_distance": {}, "control_history": [], "phases": {},
                "trajectory": [], "warm_start_data": {"marker": 1},
                "attempt": _fake_attempt(stage, None),
            },
        }

    monkeypatch.setattr(multiphase.MultiPhaseTranscription, "solve", fake_solve)
    monkeypatch.setattr(
        multiphase.MultiPhaseTranscription,
        "build_seed",
        lambda self, setup, longitude, neighbor=None: neighbor is not None,
    )
    neighbor = {"transcription": multiphase.TRANSCRIPTION}
    result = optimizer.optimize(
        multiphase_request(), warm_start={"warm_start_data": neighbor}
    )

    if neighbor_feasible:
        # The neighbour seed solved the point: the cold seed is not run.
        assert seeds == [neighbor]
        assert result["status"] == "optimized"
        assert result["warm_start_data"] == {"marker": 1}
    else:
        assert seeds == [neighbor, None]
        assert result["status"] == "infeasible"


def test_final_ipopt_iteration_diagnostics_use_last_iteration_and_log_mu() -> None:
    diagnostics = TransferOptimizer._final_iteration_diagnostics(
        {
            "iterations": {
                "inf_pr": [3.0, 0.02],
                "inf_du": [4.0, 0.03],
                "obj": [-0.8, -0.9],
                "mu": [0.1, 0.01],
                "alpha_pr": [0.5, 0.75],
                "alpha_du": [0.6, 0.8],
            }
        }
    )

    assert diagnostics == {
        "inf_pr": 0.02,
        "inf_du": 0.03,
        "objective": -0.9,
        "lg(mu)": pytest.approx(-2.0),
        "alpha_pr": 0.75,
        "alpha_du": 0.8,
    }


def test_optimizer_request_defaults_to_5000_iterations() -> None:
    assert build_request().max_iterations == 5000


def test_feasible_thrust_stop_reads_ipopt_constraint_values() -> None:
    import casadi as ca
    from app.multiphase import FeasibleThrustStop, optimality_of

    opti = ca.Opti()
    x = opti.variable(2)
    multiplier = opti.variable()
    # Bound-like rows (x >= 0) stay in g because the solve disables
    # simple-bound detection, as the minimum-thrust stage does.
    opti.subject_to(ca.vertcat(x[0] + x[1] - 1) == 0)
    opti.subject_to(ca.vertcat(x, multiplier - 0.5) >= 0)
    opti.minimize(multiplier + ca.sumsqr(x))
    stop = FeasibleThrustStop(opti.x, opti.g, opti.lbg, opti.ubg, multiplier)
    opti.solver("ipopt", {
        "iteration_callback": stop,
        "detect_simple_bounds": False,
        "print_time": False,
        "ipopt.print_level": 0,
    })
    opti.set_initial(x, [0.5, 0.5])
    opti.set_initial(multiplier, 3.0)
    try:
        opti.solve()
    except RuntimeError:
        pass  # User_Requested_Stop raises in Opti
    assert stop.stopped
    assert opti.stats()["return_status"] == "User_Requested_Stop"
    assert opti.debug.value(multiplier) <= 1.0 + 1e-6

    assert optimality_of("Solve_Succeeded") == "optimal"
    assert optimality_of("Solved_To_Acceptable_Level") == "acceptable"
    assert optimality_of("Maximum_Iterations_Exceeded") == "not_proven"
