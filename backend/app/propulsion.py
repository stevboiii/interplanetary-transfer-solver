from dataclasses import dataclass
from math import isfinite
from typing import ClassVar, Literal, TypeAlias


STANDARD_GRAVITY_M_S2 = 9.80665


@dataclass(frozen=True)
class EnginePerformance:
    thrust_newtons: float
    specific_impulse_seconds: float


@dataclass(frozen=True)
class OperatingPoint:
    thrust_newtons: float
    specific_impulse_seconds: float

    def __post_init__(self) -> None:
        if not isfinite(self.thrust_newtons) or self.thrust_newtons <= 0:
            raise ValueError("Engine thrust must be a positive finite value")
        if (
            not isfinite(self.specific_impulse_seconds)
            or self.specific_impulse_seconds <= 0
        ):
            raise ValueError("Specific impulse must be a positive finite value")


@dataclass(frozen=True)
class ConstantPerformanceEngine:
    thrust_newtons: float
    specific_impulse_seconds: float

    kind: ClassVar[Literal["constant"]] = "constant"

    def __post_init__(self) -> None:
        OperatingPoint(self.thrust_newtons, self.specific_impulse_seconds)

    def operating_point(self, command: float | None) -> EnginePerformance:
        if command is not None:
            raise ValueError("Constant-performance engines do not accept an operating command")
        return EnginePerformance(self.thrust_newtons, self.specific_impulse_seconds)


@dataclass(frozen=True)
class VariablePerformanceEngine:
    points: tuple[OperatingPoint, ...]

    kind: ClassVar[Literal["variable"]] = "variable"

    def __post_init__(self) -> None:
        if len(self.points) < 2:
            raise ValueError("Variable-performance engines require at least two points")
        for point in self.points:
            OperatingPoint(point.thrust_newtons, point.specific_impulse_seconds)

    def operating_point(self, command: float | None) -> EnginePerformance:
        if command is None or not isfinite(command) or not 0 <= command <= 1:
            raise ValueError("Operating command must be a finite value between 0 and 1")
        scaled_command = command * (len(self.points) - 1)
        lower_index = min(int(scaled_command), len(self.points) - 2)
        fraction = scaled_command - lower_index
        lower = self.points[lower_index]
        upper = self.points[lower_index + 1]
        return EnginePerformance(
            thrust_newtons=lower.thrust_newtons
            + fraction * (upper.thrust_newtons - lower.thrust_newtons),
            specific_impulse_seconds=lower.specific_impulse_seconds
            + fraction
            * (upper.specific_impulse_seconds - lower.specific_impulse_seconds),
        )


PropulsionModel: TypeAlias = ConstantPerformanceEngine | VariablePerformanceEngine


@dataclass(frozen=True)
class EngineControlSegment:
    start_seconds: float
    end_seconds: float
    thrust_direction: tuple[float, float, float]
    engine_on: bool
    operating_command: float | None = None
