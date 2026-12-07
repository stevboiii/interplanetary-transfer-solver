from datetime import date
from math import hypot, isfinite
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, model_validator

STANDARD_GRAVITY_M_S2 = 9.80665
MAXIMUM_LOW_THRUST_TO_WEIGHT = 1e-2
"""Interplanetary transfers use the low-thrust (averaged-spiral) transcription."""


class TimeConversionRequest(BaseModel):
    utc: str


class EphemerisStateRequest(BaseModel):
    utc: str
    body: str


class OrbitElementsRequest(BaseModel):
    altitude_km: float = Field(ge=0)
    eccentricity: float = Field(ge=0, lt=1)
    inclination_deg: float = Field(ge=-180, le=180)
    raan_deg: float = Field(ge=-360, le=360)
    argument_of_periapsis_deg: float = Field(ge=-360, le=360)
    true_anomaly_deg: float | None = Field(default=None, ge=-360, le=360)


class OrbitResolutionRequest(BaseModel):
    utc: str
    body: str
    orbit: OrbitElementsRequest


class OrbitReconstructionRequest(BaseModel):
    body: str
    position_km: list[float] = Field(min_length=3, max_length=3)
    velocity_km_s: list[float] = Field(min_length=3, max_length=3)


class CoastPropagationRequest(BaseModel):
    start_utc: str
    end_utc: str
    position_km: list[float] = Field(min_length=3, max_length=3)
    velocity_km_s: list[float] = Field(min_length=3, max_length=3)
    mass_kg: float = Field(gt=0)
    output_step_seconds: float = Field(gt=0, le=86400)
    force_bodies: list[str] = Field(default_factory=lambda: [
        "sun",
        "mercury",
        "venus",
        "earth",
        "moon",
        "mars",
        "jupiter",
        "saturn",
        "uranus",
        "neptune",
    ])


class EngineOperatingPointRequest(BaseModel):
    thrust_newtons: float = Field(gt=0)
    specific_impulse_seconds: float = Field(gt=0)


class ConstantPropulsionRequest(BaseModel):
    kind: Literal["constant"]
    thrust_newtons: float = Field(gt=0)
    specific_impulse_seconds: float = Field(gt=0)


class VariablePropulsionRequest(BaseModel):
    kind: Literal["variable"]
    performance_points: list[EngineOperatingPointRequest] = Field(min_length=2)


PropulsionRequest = Annotated[
    Union[ConstantPropulsionRequest, VariablePropulsionRequest],
    Field(discriminator="kind"),
]


class EngineControlSegmentRequest(BaseModel):
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    thrust_direction: list[float] = Field(min_length=3, max_length=3)
    engine_on: bool
    operating_command: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def validate_segment(self) -> "EngineControlSegmentRequest":
        if not isfinite(self.start_seconds) or not isfinite(self.end_seconds):
            raise ValueError("Control segment times must be finite")
        if self.end_seconds <= self.start_seconds:
            raise ValueError("Control segment end must be after its start")
        if not all(isfinite(value) for value in self.thrust_direction):
            raise ValueError("Thrust direction values must be finite")
        if self.engine_on and hypot(*self.thrust_direction) == 0:
            raise ValueError("An engine-on segment requires a nonzero thrust direction")
        if not self.engine_on and self.operating_command is not None:
            raise ValueError("Engine-off segments cannot specify an operating command")
        return self


class FiniteThrustPropagationRequest(BaseModel):
    start_utc: str
    end_utc: str
    position_km: list[float] = Field(min_length=3, max_length=3)
    velocity_km_s: list[float] = Field(min_length=3, max_length=3)
    mass_kg: float = Field(gt=0)
    dry_mass_kg: float = Field(gt=0)
    output_step_seconds: float = Field(gt=0, le=86400)
    force_bodies: list[str] = Field(default_factory=lambda: [
        "sun",
        "mercury",
        "venus",
        "earth",
        "moon",
        "mars",
        "jupiter",
        "saturn",
        "uranus",
        "neptune",
    ])
    propulsion: PropulsionRequest
    control_segments: list[EngineControlSegmentRequest] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_propulsion_controls(self) -> "FiniteThrustPropagationRequest":
        if self.mass_kg < self.dry_mass_kg:
            raise ValueError("Initial spacecraft mass cannot be below dry mass")
        is_variable_engine = isinstance(self.propulsion, VariablePropulsionRequest)
        for segment in self.control_segments:
            if not segment.engine_on:
                continue
            if is_variable_engine and segment.operating_command is None:
                raise ValueError(
                    "Engine-on variable-performance segments require an operating command"
                )
            if not is_variable_engine and segment.operating_command is not None:
                raise ValueError(
                    "Constant-performance segments cannot specify an operating command"
                )
        return self


class TargetOrbitRequest(BaseModel):
    altitude_km: float = Field(ge=0)
    eccentricity: float = Field(ge=0, lt=1)
    inclination_deg: float = Field(ge=-180, le=180)
    raan_deg: float = Field(ge=-360, le=360)
    argument_of_periapsis_deg: float = Field(ge=-360, le=360)


class TransferOptimizationRequest(BaseModel):
    departure_utc: str
    arrival_utc: str
    departure_body: str
    arrival_body: str
    departure_orbit: OrbitElementsRequest
    target_orbit: TargetOrbitRequest
    initial_mass_kg: float = Field(gt=0)
    dry_mass_kg: float = Field(gt=0)
    propulsion: PropulsionRequest
    force_bodies: list[str] = Field(
        default_factory=lambda: [
            "sun",
            "mercury",
            "venus",
            "earth",
            "moon",
            "mars",
            "jupiter",
            "saturn",
            "uranus",
            "neptune",
        ],
        min_length=1,
    )
    mesh_elements: int = Field(default=12, ge=2, le=40)
    initial_guess_count: int = Field(default=1, ge=1, le=3)
    max_iterations: int = Field(default=5000, ge=100, le=5000)
    body_min_distance_factor: float = Field(default=1.1, ge=1)
    sun_min_distance_factor: float = Field(default=25, ge=1)
    # Multi-phase low-thrust transcription (interplanetary transfers only).
    spiral_switch_ratio: float = Field(default=0.01, gt=0, le=0.05)
    spiral_mesh_elements: int = Field(default=12, ge=4, le=40)
    elements_per_revolution: int = Field(default=8, ge=4, le=16)

    @model_validator(mode="after")
    def validate_optimization_setup(self) -> "TransferOptimizationRequest":
        if self.departure_orbit.true_anomaly_deg is None:
            raise ValueError(
                "Departure orbit requires an initial true anomaly for optimization"
            )
        if self.initial_mass_kg < self.dry_mass_kg:
            raise ValueError("Initial spacecraft mass cannot be below dry mass")
        if self.departure_body.lower() != self.arrival_body.lower():
            if isinstance(self.propulsion, ConstantPropulsionRequest):
                maximum_thrust = self.propulsion.thrust_newtons
            else:
                maximum_thrust = max(
                    point.thrust_newtons
                    for point in self.propulsion.performance_points
                )
            thrust_to_weight = maximum_thrust / (
                self.initial_mass_kg * STANDARD_GRAVITY_M_S2
            )
            if thrust_to_weight > MAXIMUM_LOW_THRUST_TO_WEIGHT:
                raise ValueError(
                    "Interplanetary optimization supports low-thrust engines only: "
                    f"thrust-to-weight {thrust_to_weight:.3g} exceeds "
                    f"{MAXIMUM_LOW_THRUST_TO_WEIGHT:g}"
                )
        return self


class TrajectoryVerificationRequest(BaseModel):
    optimization_request: TransferOptimizationRequest
    optimization_result: dict[str, Any]
    maximum_integration_step_seconds: float = Field(default=60, gt=0, le=3600)
    trajectory_position_tolerance_m: float = Field(default=10000, gt=0)
    trajectory_velocity_tolerance_m_s: float = Field(default=0.1, gt=0)
    terminal_position_tolerance_m: float = Field(default=1000, gt=0)
    terminal_velocity_tolerance_m_s: float = Field(default=0.1, gt=0)
    mass_tolerance_kg: float = Field(default=0.01, gt=0)
    minimum_distance_tolerance_km: float = Field(default=0.001, ge=0)
    spiral_element_tolerance: float = Field(default=0.02, gt=0)

    @model_validator(mode="after")
    def validate_finite_tolerances(self) -> "TrajectoryVerificationRequest":
        settings = (
            self.spiral_element_tolerance,
            self.maximum_integration_step_seconds,
            self.trajectory_position_tolerance_m,
            self.trajectory_velocity_tolerance_m_s,
            self.terminal_position_tolerance_m,
            self.terminal_velocity_tolerance_m_s,
            self.mass_tolerance_kg,
            self.minimum_distance_tolerance_km,
        )
        if not all(isfinite(value) for value in settings):
            raise ValueError("Verification settings must be finite")
        return self


class PorkchopGridBatchRequest(BaseModel):
    mission: TransferOptimizationRequest
    departure_window_start: date
    departure_window_end: date
    arrival_window_start: date
    arrival_window_end: date
    batch_offset: int = Field(default=0, ge=0, lt=25)
    batch_size: int = Field(default=1, ge=1, le=5)

    @model_validator(mode="after")
    def validate_date_windows(self) -> "PorkchopGridBatchRequest":
        if self.departure_window_end <= self.departure_window_start:
            raise ValueError("Departure window end must be after its start")
        if self.arrival_window_end <= self.arrival_window_start:
            raise ValueError("Arrival window end must be after its start")
        return self
