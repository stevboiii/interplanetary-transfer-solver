from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import spiceypy as spice


FRAME = "J2000"
ORIGIN = "SOLAR SYSTEM BARYCENTER"
ORIGIN_ID = 0


@dataclass(frozen=True)
class Body:
    key: str
    name: str
    naif_id: int
    ephemeris_id: int
    gravitational_parameter_km3_s2: float
    reference_radius_km: float


BODIES = (
    Body("sun", "Sun", 10, 10, 132712440041.27942, 696340.0),
    Body("mercury", "Mercury", 199, 1, 22031.86855, 2439.7),
    Body("venus", "Venus", 299, 2, 324858.59200, 6051.8),
    Body("earth", "Earth", 399, 399, 398600.435436, 6378.1366),
    Body("moon", "Moon", 301, 301, 4902.800066, 1737.4),
    Body("mars", "Mars", 499, 4, 42828.375816, 3389.5),
    Body("jupiter", "Jupiter", 599, 5, 126712764.100, 69911.0),
    Body("saturn", "Saturn", 699, 6, 37940585.200, 58232.0),
    Body("uranus", "Uranus", 799, 7, 5794549.000, 25362.0),
    Body("neptune", "Neptune", 899, 8, 6836529.000, 24622.0),
)
BODY_BY_KEY = {body.key: body for body in BODIES}


class EphemerisService:
    def __init__(self, kernel_directory: Path) -> None:
        self.kernel_directory = kernel_directory
        self.kernel_files = (
            kernel_directory / "naif0012.tls",
            kernel_directory / "de440.bsp",
        )
        self.loaded = False
        self.coverage: dict[str, tuple[float, float]] = {}

    def load(self) -> None:
        missing = [str(path) for path in self.kernel_files if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing SPICE kernels: " + ", ".join(missing))
        for path in self.kernel_files:
            spice.furnsh(str(path))
        for body in BODIES:
            coverage = self._coverage(
                str(self.kernel_directory / "de440.bsp"),
                body.ephemeris_id,
            )
            if coverage is not None:
                self.coverage[body.key] = coverage
        self.loaded = True

    def unload(self) -> None:
        if self.loaded:
            for path in self.kernel_files:
                spice.unload(str(path))
        self.loaded = False
        self.coverage.clear()

    def _coverage(self, kernel: str, body_id: int) -> tuple[float, float] | None:
        coverage_window = spice.cell_double(2000)
        try:
            spice.spkcov(kernel, body_id, coverage_window)
        except spice.SpiceyError:
            return None
        if spice.wncard(coverage_window) == 0:
            return None
        return (
            float(spice.wnfetd(coverage_window, 0)[0]),
            float(spice.wnfetd(coverage_window, spice.wncard(coverage_window) - 1)[1]),
        )

    def utc_to_et(self, utc: str) -> float:
        if not self.loaded:
            raise RuntimeError("Ephemeris kernels are not loaded")
        parsed = datetime.fromisoformat(utc.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("UTC epoch must include Z or an explicit offset")
        parsed = parsed.astimezone(timezone.utc)
        return float(spice.utc2et(parsed.isoformat().replace("+00:00", "Z")))

    def validate_epoch(self, utc: str, body_key: str) -> tuple[float, Body]:
        body = self.get_body(body_key)
        et = self.utc_to_et(utc)
        self.validate_et(et, body_key)
        return et, body

    def validate_et(self, et: float, body_key: str) -> Body:
        body = self.get_body(body_key)
        if not self.loaded:
            raise RuntimeError("Ephemeris kernels are not loaded")
        coverage = self.coverage.get(body.key)
        if coverage is None:
            raise ValueError(f"No ephemeris coverage is available for {body.name}")
        if et < coverage[0] or et > coverage[1]:
            raise ValueError(f"Epoch is outside {body.name} ephemeris coverage")
        return body

    def get_body(self, body_key: str) -> Body:
        try:
            return BODY_BY_KEY[body_key.lower()]
        except KeyError as exc:
            raise KeyError(f"Unsupported body: {body_key}") from exc

    def state_at(self, utc: str, body_key: str) -> dict[str, object]:
        et, body = self.validate_epoch(utc, body_key)
        state = self.state_at_et(et, body.key)
        state["utc"] = utc
        return state

    def state_at_et(self, et: float, body_key: str) -> dict[str, object]:
        body = self.validate_et(et, body_key)
        state, _ = spice.spkezr(
            str(body.ephemeris_id), et, FRAME, "NONE", str(ORIGIN_ID)
        )
        return {
            "body": body.key,
            "et_seconds": et,
            "frame": FRAME,
            "origin": ORIGIN,
            "origin_id": ORIGIN_ID,
            "position_km": [float(value) for value in state[:3]],
            "velocity_km_s": [float(value) for value in state[3:]],
        }

    def available_bodies(self) -> list[dict[str, object]]:
        return [
            {
                "key": body.key,
                "name": body.name,
                "naif_id": body.naif_id,
                "ephemeris_id": body.ephemeris_id,
                "gravitational_parameter_km3_s2": body.gravitational_parameter_km3_s2,
                "reference_radius_km": body.reference_radius_km,
                "ephemeris_available": body.key in self.coverage,
            }
            for body in BODIES
        ]
