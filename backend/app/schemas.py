from pydantic import BaseModel, Field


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
