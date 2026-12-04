import math
from dataclasses import dataclass

import numpy as np

from app.ephemeris import EphemerisService, FRAME


@dataclass(frozen=True)
class OrbitElements:
    altitude_km: float
    eccentricity: float
    inclination_deg: float
    raan_deg: float
    argument_of_periapsis_deg: float
    true_anomaly_deg: float | None = None


def rotation_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((1, 0, 0), (0, c, -s), (0, s, c)), dtype=float)


def rotation_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)), dtype=float)


def perifocal_transform(inclination: float, raan: float, argument: float) -> np.ndarray:
    return (
        rotation_z(math.radians(raan))
        @ rotation_x(math.radians(inclination))
        @ rotation_z(math.radians(argument))
    )


class OrbitService:
    def __init__(self, ephemeris: EphemerisService) -> None:
        self.ephemeris = ephemeris

    def resolve(self, utc: str, body_key: str, orbit: OrbitElements) -> dict[str, object]:
        if orbit.altitude_km < 0:
            raise ValueError("Altitude must be non-negative")
        if not 0 <= orbit.eccentricity < 1:
            raise ValueError("Milestone 3 supports elliptic eccentricity 0 <= e < 1")

        body = self.ephemeris.get_body(body_key)
        semi_major_axis = body.reference_radius_km + orbit.altitude_km
        eccentricity = orbit.eccentricity
        true_anomaly_deg = orbit.true_anomaly_deg
        if true_anomaly_deg is None:
            true_anomaly_deg = 0.0

        semi_latus_rectum = semi_major_axis * (1 - eccentricity**2)
        true_anomaly = math.radians(true_anomaly_deg)
        radius = semi_latus_rectum / (1 + eccentricity * math.cos(true_anomaly))
        perifocal_position = radius * np.array(
            (math.cos(true_anomaly), math.sin(true_anomaly), 0), dtype=float
        )
        velocity_scale = math.sqrt(
            body.gravitational_parameter_km3_s2 / semi_latus_rectum
        )
        perifocal_velocity = velocity_scale * np.array(
            (-math.sin(true_anomaly), eccentricity + math.cos(true_anomaly), 0),
            dtype=float,
        )
        transform = perifocal_transform(
            orbit.inclination_deg,
            orbit.raan_deg,
            orbit.argument_of_periapsis_deg,
        )
        body_position = transform @ perifocal_position
        body_velocity = transform @ perifocal_velocity

        body_state = self.ephemeris.state_at(utc, body_key)
        center_position = np.array(body_state["position_km"], dtype=float)
        center_velocity = np.array(body_state["velocity_km_s"], dtype=float)

        return {
            "utc": utc,
            "body": body.key,
            "reference_frame": FRAME,
            "origin": "SOLAR SYSTEM BARYCENTER",
            "origin_id": 0,
            "spherical_reference_radius_km": body.reference_radius_km,
            "altitude_km": orbit.altitude_km,
            "semi_major_axis_km": semi_major_axis,
            "eccentricity": eccentricity,
            "inclination_deg": orbit.inclination_deg,
            "raan_deg": orbit.raan_deg,
            "argument_of_periapsis_deg": orbit.argument_of_periapsis_deg,
            "true_anomaly_deg": true_anomaly_deg,
            "body_centered_position_km": body_position.tolist(),
            "body_centered_velocity_km_s": body_velocity.tolist(),
            "barycentric_position_km": (center_position + body_position).tolist(),
            "barycentric_velocity_km_s": (center_velocity + body_velocity).tolist(),
        }

    def reconstruct_elements(
        self,
        body_key: str,
        position_km: list[float] | np.ndarray,
        velocity_km_s: list[float] | np.ndarray,
    ) -> dict[str, float]:
        body = self.ephemeris.get_body(body_key)
        position = np.asarray(position_km, dtype=float)
        velocity = np.asarray(velocity_km_s, dtype=float)
        if position.shape != (3,) or velocity.shape != (3,):
            raise ValueError("Position and velocity must contain three components")

        radius = float(np.linalg.norm(position))
        mu = body.gravitational_parameter_km3_s2
        speed_squared = float(np.dot(velocity, velocity))
        inverse_axis = 2 / radius - speed_squared / mu
        if abs(inverse_axis) < 1e-12:
            raise ValueError("Parabolic orbit reconstruction is not supported")
        semi_major_axis = 1 / inverse_axis
        if semi_major_axis <= 0:
            raise ValueError("Orbit reconstruction requires an elliptic orbit")

        angular_momentum = np.cross(position, velocity)
        h_magnitude = float(np.linalg.norm(angular_momentum))
        if h_magnitude == 0:
            raise ValueError("Degenerate orbit: angular momentum is zero")
        eccentricity_vector = (
            (speed_squared - mu / radius) * position
            - np.dot(position, velocity) * velocity
        ) / mu
        eccentricity = float(np.linalg.norm(eccentricity_vector))

        node_vector = np.cross(np.array((0, 0, 1)), angular_momentum)
        node_magnitude = float(np.linalg.norm(node_vector))
        inclination = math.degrees(
            math.acos(np.clip(angular_momentum[2] / h_magnitude, -1, 1))
        )
        if node_magnitude < 1e-12:
            raan = 0.0
        else:
            raan = math.degrees(math.acos(np.clip(node_vector[0] / node_magnitude, -1, 1)))
            if node_vector[1] < 0:
                raan = 360 - raan

        if node_magnitude < 1e-12 or eccentricity < 1e-12:
            argument = 0.0
        else:
            argument = math.degrees(
                math.acos(
                    np.clip(
                        np.dot(node_vector, eccentricity_vector)
                        / (node_magnitude * eccentricity),
                        -1,
                        1,
                    )
                )
            )
            if eccentricity_vector[2] < 0:
                argument = 360 - argument

        if eccentricity < 1e-12:
            true_anomaly = 0.0
        else:
            true_anomaly = math.degrees(
                math.acos(
                    np.clip(
                        np.dot(eccentricity_vector, position)
                        / (eccentricity * radius),
                        -1,
                        1,
                    )
                )
            )
            if np.dot(position, velocity) < 0:
                true_anomaly = 360 - true_anomaly

        return {
            "semi_major_axis_km": float(semi_major_axis),
            "eccentricity": eccentricity,
            "inclination_deg": inclination,
            "raan_deg": raan,
            "argument_of_periapsis_deg": argument,
            "true_anomaly_deg": true_anomaly,
        }
