"use client";

import { useEffect, useState } from "react";
import { getBackendBaseUrl } from "@/lib/backend";
import type { PorkchopGridCell } from "./porkchop-types";

const ASTRONOMICAL_UNIT_KM = 149597870.7;
const MAP_CENTER = 260;
const MAP_SCALE = 37;

const DISPLAY_BODIES = [
  { key: "mercury", name: "Mercury", orbitAu: 0.387, color: "#a8a9ad", angle: 10 },
  { key: "venus", name: "Venus", orbitAu: 0.723, color: "#d99b60", angle: 68 },
  { key: "earth", name: "Earth", orbitAu: 1, color: "#4e9bd7", angle: 160 },
  { key: "mars", name: "Mars", orbitAu: 1.524, color: "#cf6651", angle: 236 },
  { key: "jupiter", name: "Jupiter", orbitAu: 5.203, color: "#c89b72", angle: 310 },
  { key: "saturn", name: "Saturn", orbitAu: 9.537, color: "#d6c285", angle: 120 },
  { key: "uranus", name: "Uranus", orbitAu: 19.191, color: "#78bfc2", angle: 210 },
  { key: "neptune", name: "Neptune", orbitAu: 30.069, color: "#6588cc", angle: 36 },
] as const;
const EPHEMERIS_BODIES = [
  { key: "sun", name: "Sun" },
  ...DISPLAY_BODIES.map(({ key, name }) => ({ key, name })),
];

type BodyPosition = {
  key: string;
  name: string;
  positionKm: number[];
};
type BodyLoad = {
  departureUtc: string;
  positions?: BodyPosition[];
  error?: string;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function readPositionKm(value: unknown): number[] {
  if (!isRecord(value) || !Array.isArray(value.position_km)) {
    throw new Error("Ephemeris response is missing position_km.");
  }
  const position = value.position_km;
  if (
    position.length !== 3 ||
    !position.every(
      (coordinate) => typeof coordinate === "number" && Number.isFinite(coordinate),
    )
  ) {
    throw new Error("Ephemeris response contains an invalid body position.");
  }
  return position;
}

function project(positionKm: number[]) {
  const radiusKm = Math.hypot(positionKm[0], positionKm[1]);
  if (radiusKm === 0) return { x: MAP_CENTER, y: MAP_CENTER };
  const radiusAu = radiusKm / ASTRONOMICAL_UNIT_KM;
  const displayRadius = Math.sqrt(radiusAu) * MAP_SCALE;
  return {
    x: MAP_CENTER + (positionKm[0] / radiusKm) * displayRadius,
    y: MAP_CENTER - (positionKm[1] / radiusKm) * displayRadius,
  };
}

function schematicPosition(orbitAu: number, angleDegrees: number) {
  const angle = (angleDegrees * Math.PI) / 180;
  const radius = Math.sqrt(orbitAu) * MAP_SCALE;
  return {
    x: MAP_CENTER + Math.cos(angle) * radius,
    y: MAP_CENTER - Math.sin(angle) * radius,
  };
}

export function TrajectoryMap({
  selectedPoint,
}: {
  selectedPoint: PorkchopGridCell | null;
}) {
  const [bodyLoad, setBodyLoad] = useState<BodyLoad | null>(null);

  useEffect(() => {
    const solution = selectedPoint?.optimizationResult;
    if (!solution || !selectedPoint) return;

    const departureUtc = selectedPoint.departureUtc;
    if (bodyLoad?.departureUtc === departureUtc) return;

    const controller = new AbortController();
    const backendUrl = getBackendBaseUrl();

    Promise.all(
      EPHEMERIS_BODIES.map(async (body) => {
        const response = await fetch(`${backendUrl}/ephemeris/state`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            utc: departureUtc,
            body: body.key,
          }),
          cache: "no-store",
          signal: controller.signal,
        });
        if (!response.ok) {
          throw new Error(
            `Ephemeris request for ${body.name} failed (HTTP ${response.status}).`,
          );
        }
        const state: unknown = await response.json();
        return {
          key: body.key,
          name: body.name,
          positionKm: readPositionKm(state),
        };
      }),
    )
      .then((positions) => {
        setBodyLoad({ departureUtc, positions });
      })
      .catch((fetchError: unknown) => {
        if (
          fetchError instanceof DOMException &&
          fetchError.name === "AbortError"
        ) {
          return;
        }
        setBodyLoad({
          departureUtc,
          error:
            fetchError instanceof Error
              ? fetchError.message
              : "Unable to load ephemeris positions.",
        });
      });

    return () => controller.abort();
  }, [bodyLoad, selectedPoint]);

  const solution = selectedPoint?.optimizationResult;
  const matchingBodyLoad =
    bodyLoad?.departureUtc === selectedPoint?.departureUtc ? bodyLoad : null;
  const bodyPositions = matchingBodyLoad?.positions ?? null;
  const loading = Boolean(solution && !matchingBodyLoad);
  const error = matchingBodyLoad?.error ?? "";
  const trajectory = solution?.trajectory ?? [];
  const trajectoryPoints = trajectory
    .map((sample) => project(sample.position_km))
    .map((point) => `${point.x},${point.y}`)
    .join(" ");
  const departurePosition =
    trajectory.length > 0 ? project(trajectory[0].position_km) : null;
  const arrivalPosition =
    trajectory.length > 0
      ? project(trajectory[trajectory.length - 1].position_km)
      : null;
  const positionsByKey = new Map(
    bodyPositions?.map((body) => [body.key, body.positionKm]) ?? [],
  );
  const sunPositionKm = positionsByKey.get("sun");
  const sunPosition = sunPositionKm
    ? project(sunPositionKm)
    : { x: MAP_CENTER - 4, y: MAP_CENTER + 2 };
  const hasSelectedSolution = Boolean(solution);

  return (
    <div className="trajectory-map">
      <svg
        viewBox="0 0 520 520"
        role="img"
        aria-label={
          solution
            ? `Barycentric XY trajectory projection for ${solution.departure_body} to ${solution.arrival_body}.`
            : "Schematic solar-system map showing the Sun, barycenter, and eight planets."
        }
      >
        <rect className="trajectory-map-background" x="0" y="0" width="520" height="520" />
        <line x1="30" y1={MAP_CENTER} x2="490" y2={MAP_CENTER} className="map-axis" />
        <line x1={MAP_CENTER} y1="30" x2={MAP_CENTER} y2="490" className="map-axis" />
        <text x="486" y={MAP_CENTER - 7} className="map-coordinate-label" textAnchor="end">
          X
        </text>
        <text x={MAP_CENTER + 8} y="39" className="map-coordinate-label">
          Y
        </text>

        {DISPLAY_BODIES.map((body) => {
          const radius = Math.sqrt(body.orbitAu) * MAP_SCALE;
          return (
            <circle
              key={`orbit-${body.key}`}
              cx={MAP_CENTER}
              cy={MAP_CENTER}
              r={radius}
              className="map-orbit"
            >
              <title>{`${body.name} schematic orbit`}</title>
            </circle>
          );
        })}
        <circle cx={MAP_CENTER} cy={MAP_CENTER} r="3" className="map-barycenter">
          <title>Solar-system barycenter</title>
        </circle>
        <text x={MAP_CENTER + 6} y={MAP_CENTER + 12} className="map-label map-label-center">
          SSB
        </text>
        {DISPLAY_BODIES.map((body) => {
          const positionKm = positionsByKey.get(body.key);
          const position = positionKm
            ? project(positionKm)
            : schematicPosition(body.orbitAu, body.angle);
          const isDeparture = body.key === solution?.departure_body;
          const isArrival = body.key === solution?.arrival_body;
          return (
            <g key={body.key}>
              {(isDeparture || isArrival) && (
                <circle
                  cx={position.x}
                  cy={position.y}
                  r="7"
                  className="map-selected-body-ring"
                />
              )}
              <circle
                cx={position.x}
                cy={position.y}
                r={body.key === "earth" ? 4.5 : 3.5}
                fill={body.color}
                className="map-body"
              >
                <title>{`${body.name}${positionKm ? " at departure epoch" : " schematic position"}`}</title>
              </circle>
            </g>
          );
        })}
        <circle
          cx={sunPosition.x}
          cy={sunPosition.y}
          r="6"
          className="map-sun"
        >
          <title>{sunPositionKm ? "Sun at departure epoch" : "Sun schematic marker"}</title>
        </circle>
        {trajectoryPoints && (
          <polyline
            points={trajectoryPoints}
            className="map-transfer-path"
          >
            <title>Stored optimized transfer trajectory</title>
          </polyline>
        )}
        {departurePosition && (
          <circle
            cx={departurePosition.x}
            cy={departurePosition.y}
            r="5"
            className="map-departure-marker"
          >
            <title>Spacecraft departure</title>
          </circle>
        )}
        {arrivalPosition && (
          <circle
            cx={arrivalPosition.x}
            cy={arrivalPosition.y}
            r="5"
            className="map-arrival-marker"
          >
            <title>Spacecraft arrival</title>
          </circle>
        )}
      </svg>
      <div className="trajectory-map-caption">
        <span>
          {hasSelectedSolution
            ? `${solution?.departure_body} → ${solution?.arrival_body} · ${trajectory.length} stored states`
            : "Sun · solar-system barycenter · eight major planets"}
        </span>
        <span>
          {loading
            ? "Loading departure-epoch positions…"
            : error || "XY · schematic radial √AU scale · no moons"}
        </span>
      </div>
    </div>
  );
}
