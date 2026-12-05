import pytest
from fastapi.testclient import TestClient

from app.main import app, get_app


client = TestClient(app)


def test_health_and_kernels() -> None:
    with client:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["kernels"]["loaded"] is True
        assert body["kernels"]["frame"] == "J2000"


@pytest.mark.parametrize(
    "origin",
    [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://interplanetary-transfer-solver.vercel.app",
    ],
)
def test_default_cors_allows_local_and_production_frontends(
    monkeypatch: pytest.MonkeyPatch,
    origin: str,
) -> None:
    monkeypatch.delenv("BACKEND_CORS_ORIGINS", raising=False)
    test_app = get_app()
    headers = {
        "Origin": origin,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    }

    with TestClient(test_app) as test_client:
        response = test_client.options("/optimization/grid/batch", headers=headers)

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


def test_time_conversion() -> None:
    with client:
        response = client.post(
            "/time/convert",
            json={"utc": "2000-01-01T12:00:00Z"},
        )
        assert response.status_code == 200
        assert abs(response.json()["et_seconds"] - 64.183927) < 0.001


def test_ephemeris_and_body_catalog() -> None:
    with client:
        state = client.post(
            "/ephemeris/state",
            json={"utc": "2024-01-01T00:00:00Z", "body": "earth"},
        )
        assert state.status_code == 200
        assert state.json()["frame"] == "J2000"

        catalog = client.get("/bodies")
        assert catalog.status_code == 200
        assert all(body["ephemeris_available"] for body in catalog.json()["bodies"])


def test_orbit_round_trip_and_optional_arrival_phase() -> None:
    with client:
        resolved = client.post(
            "/orbits/resolve",
            json={
                "utc": "2024-01-01T00:00:00Z",
                "body": "earth",
                "orbit": {
                    "altitude_km": 1000,
                    "eccentricity": 0.2,
                    "inclination_deg": 28.5,
                    "raan_deg": 35,
                    "argument_of_periapsis_deg": 80,
                    "true_anomaly_deg": 45,
                },
            },
        )
        assert resolved.status_code == 200
        state = resolved.json()
        assert state["semi_major_axis_km"] == 7378.1366

        reconstructed = client.post(
            "/orbits/reconstruct",
            json={
                "body": "earth",
                "position_km": state["body_centered_position_km"],
                "velocity_km_s": state["body_centered_velocity_km_s"],
            },
        )
        assert reconstructed.status_code == 200
        elements = reconstructed.json()["elements"]
        assert abs(elements["semi_major_axis_km"] - 7378.1366) < 1e-6
        assert abs(elements["eccentricity"] - 0.2) < 1e-8
        assert abs(elements["inclination_deg"] - 28.5) < 1e-8
        assert abs(elements["raan_deg"] - 35.0) < 1e-8
        assert abs(elements["argument_of_periapsis_deg"] - 80.0) < 1e-8
        assert abs(elements["true_anomaly_deg"] - 45.0) < 1e-8

        target = client.post(
            "/orbits/resolve",
            json={
                "utc": "2024-01-01T00:00:00Z",
                "body": "mars",
                "orbit": {
                    "altitude_km": 500,
                    "eccentricity": 0.1,
                    "inclination_deg": 15,
                    "raan_deg": 20,
                    "argument_of_periapsis_deg": 25,
                },
            },
        )
        assert target.status_code == 200
        assert target.json()["true_anomaly_deg"] == 0.0


def test_coast_propagation_api() -> None:
    with client:
        response = client.post(
            "/propagation/coast",
            json={
                "start_utc": "2024-01-01T00:00:00Z",
                "end_utc": "2024-01-01T01:00:00Z",
                "position_km": [-26000000, 132600000, 57500000],
                "velocity_km_s": [-30, -5, -2],
                "mass_kg": 1000,
                "output_step_seconds": 1800,
                "force_bodies": ["Sun", "EARTH"],
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "propagated"
        assert body["force_bodies"] == ["sun", "earth"]
        assert len(body["samples"]) == 3
        assert body["samples"][0]["mass_kg"] == 1000
        assert abs(body["samples"][-1]["elapsed_seconds"] - 3600) < 1e-4


def test_finite_thrust_propagation_api() -> None:
    with client:
        response = client.post(
            "/propagation/finite-thrust",
            json={
                "start_utc": "2024-01-01T00:00:00Z",
                "end_utc": "2024-01-01T00:01:00Z",
                "position_km": [-26000000, 132600000, 57500000],
                "velocity_km_s": [-30, -5, -2],
                "mass_kg": 1000,
                "dry_mass_kg": 900,
                "output_step_seconds": 60,
                "force_bodies": ["Sun"],
                "propulsion": {
                    "kind": "variable",
                    "performance_points": [
                        {
                            "thrust_newtons": 100,
                            "specific_impulse_seconds": 1000,
                        },
                        {
                            "thrust_newtons": 200,
                            "specific_impulse_seconds": 2000,
                        },
                    ],
                },
                "control_segments": [
                    {
                        "start_seconds": 0,
                        "end_seconds": 60,
                        "thrust_direction": [1, 0, 0],
                        "engine_on": True,
                        "operating_command": 0.5,
                    }
                ],
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "propagated"
        assert body["propulsion"]["kind"] == "variable"
        assert body["propulsion"]["performance_curve_interpolation"].startswith(
            "piecewise linear"
        )
        assert body["samples"][-1]["mass_kg"] < body["samples"][0]["mass_kg"]


def test_finite_thrust_api_requires_variable_engine_command() -> None:
    with client:
        response = client.post(
            "/propagation/finite-thrust",
            json={
                "start_utc": "2024-01-01T00:00:00Z",
                "end_utc": "2024-01-01T00:01:00Z",
                "position_km": [-26000000, 132600000, 57500000],
                "velocity_km_s": [-30, -5, -2],
                "mass_kg": 1000,
                "dry_mass_kg": 900,
                "output_step_seconds": 60,
                "force_bodies": ["Sun"],
                "propulsion": {
                    "kind": "variable",
                    "performance_points": [
                        {
                            "thrust_newtons": 100,
                            "specific_impulse_seconds": 1000,
                        },
                        {
                            "thrust_newtons": 200,
                            "specific_impulse_seconds": 2000,
                        },
                    ],
                },
                "control_segments": [
                    {
                        "start_seconds": 0,
                        "end_seconds": 60,
                        "thrust_direction": [1, 0, 0],
                        "engine_on": True,
                    }
                ],
            },
        )

        assert response.status_code == 422


def test_finite_thrust_propagation_api_accepts_constant_engine() -> None:
    with client:
        response = client.post(
            "/propagation/finite-thrust",
            json={
                "start_utc": "2024-01-01T00:00:00Z",
                "end_utc": "2024-01-01T00:01:00Z",
                "position_km": [-26000000, 132600000, 57500000],
                "velocity_km_s": [-30, -5, -2],
                "mass_kg": 1000,
                "dry_mass_kg": 900,
                "output_step_seconds": 60,
                "force_bodies": ["Sun"],
                "propulsion": {
                    "kind": "constant",
                    "thrust_newtons": 100,
                    "specific_impulse_seconds": 1000,
                },
                "control_segments": [
                    {
                        "start_seconds": 0,
                        "end_seconds": 60,
                        "thrust_direction": [1, 0, 0],
                        "engine_on": True,
                    }
                ],
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["propulsion"]["kind"] == "constant"
        assert body["samples"][-1]["mass_kg"] < body["samples"][0]["mass_kg"]


def test_optimization_api_requires_departure_orbit_phase() -> None:
    with client:
        response = client.post(
            "/optimization/transfer",
            json={
                "departure_utc": "2024-01-01T00:00:00Z",
                "arrival_utc": "2024-01-02T00:00:00Z",
                "departure_body": "earth",
                "arrival_body": "mars",
                "departure_orbit": {
                    "altitude_km": 300,
                    "eccentricity": 0.01,
                    "inclination_deg": 28.5,
                    "raan_deg": 35,
                    "argument_of_periapsis_deg": 80,
                },
                "target_orbit": {
                    "altitude_km": 500,
                    "eccentricity": 0.1,
                    "inclination_deg": 15,
                    "raan_deg": 20,
                    "argument_of_periapsis_deg": 25,
                },
                "initial_mass_kg": 1000,
                "dry_mass_kg": 900,
                "propulsion": {
                    "kind": "constant",
                    "thrust_newtons": 100,
                    "specific_impulse_seconds": 1000,
                },
                "force_bodies": ["sun"],
            },
        )

        assert response.status_code == 422
        assert "initial true anomaly" in response.text


def test_optimization_api_returns_feasible_transfer() -> None:
    with client:
        response = client.post(
            "/optimization/transfer",
            json={
                "departure_utc": "2024-01-01T00:00:00Z",
                "arrival_utc": "2024-01-01T00:05:00Z",
                "departure_body": "earth",
                "arrival_body": "earth",
                "departure_orbit": {
                    "altitude_km": 1000,
                    "eccentricity": 0,
                    "inclination_deg": 0,
                    "raan_deg": 0,
                    "argument_of_periapsis_deg": 0,
                    "true_anomaly_deg": 0,
                },
                "target_orbit": {
                    "altitude_km": 1000,
                    "eccentricity": 0,
                    "inclination_deg": 0,
                    "raan_deg": 0,
                    "argument_of_periapsis_deg": 0,
                },
                "initial_mass_kg": 1000,
                "dry_mass_kg": 900,
                "propulsion": {
                    "kind": "constant",
                    "thrust_newtons": 0.1,
                    "specific_impulse_seconds": 3000,
                },
                "force_bodies": ["sun", "earth"],
                "mesh_elements": 4,
                "initial_guess_count": 1,
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "optimized"
        assert body["solver"]["name"] == "IPOPT"
        assert body["feasibility"]["passed"] is True
        assert body["verification_status"] == "not_performed"
