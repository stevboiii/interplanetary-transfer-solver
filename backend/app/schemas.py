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
