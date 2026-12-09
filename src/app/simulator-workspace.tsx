"use client";

import { useRef, useState, type FormEvent } from "react";
import { getBackendBaseUrl } from "@/lib/backend";
import { BackendStatus } from "./backend-status";
import { PorkchopPlot } from "./porkchop-plot";
import { TrajectoryMap } from "./trajectory-map";
import type {
  GridPointStatus,
  PorkchopBatchResult,
  PorkchopGridCell,
  StoredOptimizationResult,
  TrajectorySample,
} from "./porkchop-types";

const bodies = [
  "Mercury",
  "Venus",
  "Earth",
  "Moon",
  "Mars",
  "Jupiter",
  "Saturn",
  "Uranus",
  "Neptune",
];
const gridSize = 5;
const totalGridPoints = gridSize * gridSize;
// A status poll should answer in milliseconds; give up on one after 30 s and
// end the analysis only if polls keep failing for two minutes.
const GRID_POLL_TIMEOUT_MS = 30_000;
const GRID_POLL_GIVE_UP_MS = 120_000;
// A grid point that is running when the backend restarts this many times is
// marked failed and skipped.
const GRID_MAX_RESTARTS_PER_POINT = 2;

// Network errors, timeouts and 5xx answers (thrown as TypeError) are
// transient: the backend may be busy or restarting.
function isTransientRequestError(error: unknown): boolean {
  return (
    error instanceof TypeError ||
    (error instanceof DOMException &&
      (error.name === "TimeoutError" || error.name === "AbortError"))
  );
}

function Field({
  label,
  value,
  unit,
  name,
  type = "number",
  min,
  step,
  required = true,
}: {
  label: string;
  value: string;
  unit?: string;
  name: string;
  type?: string;
  min?: string;
  step?: string;
  required?: boolean;
}) {
  return (
    <label className="field">
      <span>{label}</span>
      <span className="field-input-wrap">
        <input
          name={name}
          type={type}
          defaultValue={value}
          min={min}
          step={step}
          required={required}
        />
        {unit && <span className="field-unit">{unit}</span>}
      </span>
    </label>
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function readNumber(value: unknown, label: string) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`The grid response contains an invalid ${label}.`);
  }
  return value;
}

function readString(value: unknown, label: string) {
  if (typeof value !== "string" || value.length === 0) {
    throw new Error(`The grid response is missing ${label}.`);
  }
  return value;
}

function readVector(value: unknown, label: string) {
  if (
    !Array.isArray(value) ||
    value.length !== 3 ||
    !value.every(
      (coordinate) => typeof coordinate === "number" && Number.isFinite(coordinate),
    )
  ) {
    throw new Error(`The grid response contains an invalid ${label}.`);
  }
  return value;
}

function parseTrajectorySample(value: unknown): TrajectorySample {
  if (!isRecord(value)) {
    throw new Error("The grid response contains an invalid trajectory sample.");
  }
  return {
    elapsed_seconds: readNumber(value.elapsed_seconds, "trajectory time"),
    position_km: readVector(value.position_km, "trajectory position"),
    velocity_km_s: readVector(value.velocity_km_s, "trajectory velocity"),
    mass_kg: readNumber(value.mass_kg, "trajectory mass"),
  };
}

function parseOptimizationResult(value: unknown): StoredOptimizationResult {
  if (!isRecord(value) || !isRecord(value.metrics)) {
    throw new Error("The verified grid point is missing its stored solution.");
  }
  if (!Array.isArray(value.trajectory)) {
    throw new Error("The stored solution is missing its trajectory.");
  }
  return {
    departure_body: readString(value.departure_body, "departure body"),
    arrival_body: readString(value.arrival_body, "arrival body"),
    departure_utc: readString(value.departure_utc, "departure epoch"),
    arrival_utc: readString(value.arrival_utc, "arrival epoch"),
    trajectory: value.trajectory.map(parseTrajectorySample),
    control_history: Array.isArray(value.control_history)
      ? value.control_history.filter(isRecord)
      : [],
    metrics: {
      initial_mass_kg: readNumber(value.metrics.initial_mass_kg, "initial mass"),
      dry_mass_kg: readNumber(value.metrics.dry_mass_kg, "dry mass"),
      final_mass_kg: readNumber(value.metrics.final_mass_kg, "final mass"),
      propellant_consumed_kg: readNumber(
        value.metrics.propellant_consumed_kg,
        "propellant consumption",
      ),
    },
  };
}

function parseGridBatch(value: unknown): PorkchopBatchResult {
  if (!isRecord(value) || !Array.isArray(value.points)) {
    throw new Error("The backend returned an invalid grid batch.");
  }
  const allowedStatuses: GridPointStatus[] = [
    "verified",
    "unverified",
    "infeasible",
    "failed",
  ];
  const points = value.points.map((entry) => {
    if (!isRecord(entry) || !allowedStatuses.includes(entry.status as GridPointStatus)) {
      throw new Error("The grid batch contains an unknown point status.");
    }
    if (typeof entry.feasible !== "boolean") {
      throw new Error("The grid batch contains an invalid feasibility result.");
    }
    const status = entry.status as PorkchopBatchResult["points"][number]["status"];
    const optimizationStatus = readString(
      entry.optimization_status,
      "optimization status",
    );
    const verificationStatus = readString(
      entry.verification_status,
      "verification status",
    );
    const optimizationResult =
      entry.optimization_result === undefined
        ? undefined
        : parseOptimizationResult(entry.optimization_result);
    const propellant =
      entry.propellant_consumed_kg === undefined
        ? undefined
        : readNumber(entry.propellant_consumed_kg, "propellant consumption");
    const finalMass =
      entry.final_mass_kg === undefined
        ? undefined
        : readNumber(entry.final_mass_kg, "final mass");
    if (
      status === "verified" &&
      (!entry.feasible ||
        verificationStatus !== "verified" ||
        !optimizationResult ||
        propellant === undefined ||
        finalMass === undefined)
    ) {
      throw new Error("A verified grid point is missing its verified result metrics.");
    }
    if (status === "unverified" && entry.feasible) {
      throw new Error("A grid point that failed verification cannot be feasible.");
    }
    if (
      status !== "verified" &&
      status !== "unverified" &&
      (propellant !== undefined || finalMass !== undefined)
    ) {
      throw new Error("A failed or infeasible grid point cannot include mass metrics.");
    }
    return {
      flat_index: readNumber(entry.flat_index, "point index"),
      departure_index: readNumber(entry.departure_index, "departure index"),
      arrival_index: readNumber(entry.arrival_index, "arrival index"),
      departure_utc: readString(entry.departure_utc, "departure epoch"),
      arrival_utc: readString(entry.arrival_utc, "arrival epoch"),
      status,
      optimization_status: optimizationStatus,
      verification_status: verificationStatus,
      feasible: entry.feasible,
      ...(finalMass !== undefined ? { final_mass_kg: finalMass } : {}),
      ...(propellant !== undefined
        ? { propellant_consumed_kg: propellant }
        : {}),
      ...(typeof entry.reason === "string" ? { reason: entry.reason } : {}),
      ...(isRecord(entry.solver_diagnostics)
        ? { solver_diagnostics: entry.solver_diagnostics }
        : {}),
      ...(optimizationResult ? { optimization_result: optimizationResult } : {}),
      ...(isRecord(entry.verification_result)
        ? { verification_result: entry.verification_result }
        : {}),
    };
  });
  if (
    value.grid_size !== gridSize ||
    value.total_points !== totalGridPoints ||
    typeof value.batch_offset !== "number" ||
    typeof value.next_offset !== "number" ||
    typeof value.complete !== "boolean"
  ) {
    throw new Error(
      `Grid API version mismatch: this UI expects ${gridSize} × ${gridSize} (${totalGridPoints} points), ` +
        `but the backend returned grid_size=${String(value.grid_size)}, ` +
        `total_points=${String(value.total_points)}, ` +
        `batch_offset=${String(value.batch_offset)}, ` +
        `next_offset=${String(value.next_offset)}. Restart or redeploy the backend ` +
        "from the same project revision as this UI.",
    );
  }
  return {
    grid_size: value.grid_size,
    total_points: value.total_points,
    batch_offset: value.batch_offset,
    next_offset: value.next_offset,
    complete: value.complete,
    points,
  };
}

function sampleEpoch(start: string, end: string, index: number) {
  const startSeconds = Date.parse(`${start}T00:00:00Z`) / 1000;
  const endSeconds = Date.parse(`${end}T00:00:00Z`) / 1000;
  const seconds = Math.round(
    startSeconds + ((endSeconds - startSeconds) * index) / (gridSize - 1),
  );
  return new Date(seconds * 1000).toISOString().replace(".000Z", "Z");
}

function createPendingGrid(
  departureStart: string,
  departureEnd: string,
  arrivalStart: string,
  arrivalEnd: string,
): PorkchopGridCell[] {
  return Array.from({ length: totalGridPoints }, (_, flatIndex) => {
    const departureIndex = Math.floor(flatIndex / gridSize);
    const arrivalIndex = flatIndex % gridSize;
    return {
      flatIndex,
      departureIndex,
      arrivalIndex,
      departureUtc: sampleEpoch(
        departureStart,
        departureEnd,
        departureIndex,
      ),
      arrivalUtc: sampleEpoch(arrivalStart, arrivalEnd, arrivalIndex),
      status: "pending" as const,
      optimizationStatus: "pending",
      verificationStatus: "pending",
      feasible: false,
    };
  });
}

function mapGridPoint(
  point: PorkchopBatchResult["points"][number],
): PorkchopGridCell {
  return {
    flatIndex: point.flat_index,
    departureIndex: point.departure_index,
    arrivalIndex: point.arrival_index,
    departureUtc: point.departure_utc,
    arrivalUtc: point.arrival_utc,
    status: point.status,
    optimizationStatus: point.optimization_status,
    verificationStatus: point.verification_status,
    feasible: point.feasible,
    ...(point.final_mass_kg !== undefined
      ? { finalMassKg: point.final_mass_kg }
      : {}),
    ...(point.propellant_consumed_kg !== undefined
      ? { propellantConsumedKg: point.propellant_consumed_kg }
      : {}),
    ...(point.reason ? { reason: point.reason } : {}),
    ...(point.solver_diagnostics
      ? { solverDiagnostics: point.solver_diagnostics }
      : {}),
    ...(point.optimization_result
      ? { optimizationResult: point.optimization_result }
      : {}),
    ...(point.verification_result
      ? { verificationResult: point.verification_result }
      : {}),
  };
}

async function responseError(response: Response) {
  const body = await response.text();
  if (!body) return `Backend request failed (HTTP ${response.status}).`;
  try {
    const parsed: unknown = JSON.parse(body);
    if (isRecord(parsed) && typeof parsed.detail === "string") {
      return parsed.detail;
    }
  } catch {
    return body;
  }
  return body;
}

export function SimulatorWorkspace() {
  const [departureBody, setDepartureBody] = useState("Earth");
  const [arrivalBody, setArrivalBody] = useState("Mars");
  const [notice, setNotice] = useState("");
  const [gridError, setGridError] = useState("");
  const [cells, setCells] = useState<PorkchopGridCell[]>([]);
  const [selectedPoint, setSelectedPoint] = useState<PorkchopGridCell | null>(
    null,
  );
  const [gridRunning, setGridRunning] = useState(false);
  const [stopPending, setStopPending] = useState(false);
  const [completedPoints, setCompletedPoints] = useState(0);
  const stopRequested = useRef(false);

  function updateDeparture(body: string) {
    setDepartureBody(body);
    if (body === arrivalBody) {
      setArrivalBody(departureBody);
      setNotice("Departure and arrival bodies must be different.");
    } else {
      setNotice("");
    }
  }

  function updateArrival(body: string) {
    setArrivalBody(body);
    if (body === departureBody) {
      setDepartureBody(arrivalBody);
      setNotice("Departure and arrival bodies must be different.");
    } else {
      setNotice("");
    }
  }

  async function runAnalysis(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const formData = new FormData(event.currentTarget);
    const readFormString = (name: string) => {
      const value = formData.get(name);
      if (typeof value !== "string" || value.length === 0) {
        throw new Error(`Enter a value for ${name}.`);
      }
      return value;
    };
    const readFormNumber = (name: string) => {
      const value = Number(readFormString(name));
      if (!Number.isFinite(value)) {
        throw new Error(`Enter a finite number for ${name}.`);
      }
      return value;
    };

    let requestBody: Record<string, unknown>;
    let pendingCells: ReturnType<typeof createPendingGrid>;
    try {
      const departureStart = readFormString("departureWindowStart");
      const departureEnd = readFormString("departureWindowEnd");
      const arrivalStart = readFormString("arrivalWindowStart");
      const arrivalEnd = readFormString("arrivalWindowEnd");
      if (departureEnd <= departureStart || arrivalEnd <= arrivalStart) {
        throw new Error("Each date window must end after it starts.");
      }
      const initialMass = readFormNumber("initialMass");
      const dryMass = readFormNumber("dryMass");
      if (initialMass < dryMass) {
        throw new Error("Initial wet mass cannot be below dry mass.");
      }

      requestBody = {
        mission: {
          departure_utc: `${departureStart}T00:00:00Z`,
          arrival_utc: `${arrivalStart}T00:00:00Z`,
          departure_body: departureBody.toLowerCase(),
          arrival_body: arrivalBody.toLowerCase(),
          departure_orbit: {
            altitude_km: readFormNumber("departureAltitude"),
            eccentricity: readFormNumber("departureEccentricity"),
            inclination_deg: readFormNumber("departureInclination"),
            raan_deg: readFormNumber("departureRaan"),
            argument_of_periapsis_deg: readFormNumber(
              "departureArgumentOfPeriapsis",
            ),
            true_anomaly_deg: readFormNumber("departureTrueAnomaly"),
          },
          target_orbit: {
            altitude_km: readFormNumber("targetAltitude"),
            eccentricity: readFormNumber("targetEccentricity"),
            inclination_deg: readFormNumber("targetInclination"),
            raan_deg: readFormNumber("targetRaan"),
            argument_of_periapsis_deg: readFormNumber(
              "targetArgumentOfPeriapsis",
            ),
          },
          initial_mass_kg: initialMass,
          dry_mass_kg: dryMass,
          propulsion: {
            kind: "constant",
            thrust_newtons: readFormNumber("thrust"),
            specific_impulse_seconds: readFormNumber("specificImpulse"),
          },
          force_bodies: [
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
        },
        departure_window_start: departureStart,
        departure_window_end: departureEnd,
        arrival_window_start: arrivalStart,
        arrival_window_end: arrivalEnd,
        batch_offset: 0,
        batch_size: 1,
      };
      pendingCells = createPendingGrid(
        departureStart,
        departureEnd,
        arrivalStart,
        arrivalEnd,
      );
    } catch (error) {
      setGridError(
        error instanceof Error ? error.message : "Invalid mission configuration.",
      );
      return;
    }

    stopRequested.current = false;
    setStopPending(false);
    setGridRunning(true);
    setGridError("");
    setNotice("");
    setSelectedPoint(null);
    setCompletedPoints(0);
    setCells(pendingCells);
    const backendUrl = getBackendBaseUrl();

    try {
      // Start a backend job at `offset`. While the backend restarts, the
      // proxy answers 502/503, so keep retrying for a while.
      const startJob = async (offset: number): Promise<string> => {
        let failingSince: number | null = null;
        while (true) {
          try {
            const startResponse = await fetch(
              `${backendUrl}/optimization/grid/jobs`,
              {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ ...requestBody, batch_offset: offset }),
                cache: "no-store",
                signal: AbortSignal.timeout(GRID_POLL_TIMEOUT_MS),
              },
            );
            if (startResponse.status >= 500) {
              throw new TypeError(await responseError(startResponse));
            }
            if (!startResponse.ok) {
              throw new Error(await responseError(startResponse));
            }
            const started = await startResponse.json();
            if (!isRecord(started) || typeof started.job_id !== "string") {
              throw new Error("The backend returned an invalid grid job.");
            }
            return started.job_id;
          } catch (startError) {
            if (!isTransientRequestError(startError)) throw startError;
            failingSince ??= Date.now();
            if (Date.now() - failingSince > GRID_POLL_GIVE_UP_MS) {
              throw new TypeError("Could not start the grid job.");
            }
            await new Promise((resolve) => setTimeout(resolve, 3000));
          }
        }
      };

      // A backend restart loses its in-memory job (the status poll then
      // returns 404). Completed points are kept here, so resume with a new
      // job at the point that was running. A point that is running during
      // GRID_MAX_RESTARTS_PER_POINT restarts is marked failed and skipped, so
      // one point that takes the backend down cannot loop forever.
      const restartsAtPoint = new Map<number, number>();
      let jobId = await startJob(0);
      let runningOffset: number | null = null;
      let stopSent = false;
      let pollFailingSince: number | null = null;
      while (true) {
        if (stopRequested.current && !stopSent) {
          const stopResponse = await fetch(
            `${backendUrl}/optimization/grid/jobs/${jobId}/stop`,
            { method: "POST", cache: "no-store" },
          );
          if (stopResponse.ok) {
            stopSent = true;
          } else if (stopResponse.status !== 404) {
            throw new Error(await responseError(stopResponse));
          }
        }
        // The job keeps running on the backend between polls, so one slow or
        // dropped status request is not a failure: time it out and try again,
        // and give up only after the backend has been unreachable for a while.
        let job: unknown;
        try {
          const statusResponse = await fetch(
            `${backendUrl}/optimization/grid/jobs/${jobId}`,
            {
              cache: "no-store",
              signal: AbortSignal.timeout(GRID_POLL_TIMEOUT_MS),
            },
          );
          if (statusResponse.status === 404) {
            if (stopRequested.current) break;
            const resumeAt =
              runningOffset ??
              pendingCells.find(
                (cell) => cell.status === "pending" || cell.status === "running",
              )?.flatIndex ??
              totalGridPoints;
            let nextOffset = resumeAt;
            if (resumeAt < totalGridPoints) {
              const restarts = (restartsAtPoint.get(resumeAt) ?? 0) + 1;
              restartsAtPoint.set(resumeAt, restarts);
              if (restarts >= GRID_MAX_RESTARTS_PER_POINT) {
                pendingCells = pendingCells.map((cell) =>
                  cell.flatIndex === resumeAt
                    ? {
                        ...cell,
                        status: "failed",
                        optimizationStatus: "backend_restarted",
                        verificationStatus: "not_performed",
                        feasible: false,
                        reason: `The backend restarted ${restarts} times while computing this grid point, most likely because it ran out of memory. The point was skipped.`,
                      }
                    : cell,
                );
                setCells(pendingCells);
                nextOffset = resumeAt + 1;
              }
            }
            if (nextOffset >= totalGridPoints) break;
            setNotice(
              "The backend restarted during the analysis; resuming from the first unfinished point. Completed results are kept.",
            );
            jobId = await startJob(nextOffset);
            runningOffset = null;
            pollFailingSince = null;
            continue;
          }
          if (statusResponse.status >= 500) {
            throw new TypeError(await responseError(statusResponse));
          }
          if (!statusResponse.ok) {
            throw new Error(await responseError(statusResponse));
          }
          job = await statusResponse.json();
          pollFailingSince = null;
        } catch (pollError) {
          if (!isTransientRequestError(pollError)) throw pollError;
          pollFailingSince ??= Date.now();
          if (Date.now() - pollFailingSince > GRID_POLL_GIVE_UP_MS) {
            throw new TypeError("Grid job status unavailable.");
          }
          await new Promise((resolve) => setTimeout(resolve, 3000));
          continue;
        }
        if (!isRecord(job)) {
          throw new Error("The backend returned an invalid grid job status.");
        }
        const batch = parseGridBatch({
          grid_size: gridSize,
          total_points: totalGridPoints,
          batch_offset: 0,
          next_offset: job.next_offset,
          complete: job.status === "complete",
          points: job.points,
        });
        pendingCells = pendingCells.map((cell) => {
          const point = batch.points.find(
            (result) => result.flat_index === cell.flatIndex,
          );
          return point ? mapGridPoint(point) : cell;
        });
        runningOffset =
          typeof job.current_offset === "number" ? job.current_offset : null;
        if (runningOffset !== null) {
          pendingCells = pendingCells.map((cell) =>
            cell.flatIndex === runningOffset
              ? { ...cell, status: "running" as const }
              : cell,
          );
        }
        setCells(pendingCells);
        setCompletedPoints(
          pendingCells.filter(
            (cell) => cell.status !== "pending" && cell.status !== "running",
          ).length,
        );
        if (job.status === "failed") {
          throw new Error(
            typeof job.error === "string"
              ? job.error
              : "The grid analysis failed on the backend.",
          );
        }
        if (job.status === "complete" || job.status === "stopped") break;
        await new Promise((resolve) => setTimeout(resolve, 1500));
      }
      if (stopRequested.current) {
        const stoppedAfter = pendingCells.filter(
          (cell) => cell.status !== "pending" && cell.status !== "running",
        ).length;
        setNotice(
          `Analysis paused after ${stoppedAfter} of ${totalGridPoints} points. Completed results remain available.`,
        );
      }
    } catch (error) {
      const errorMessage =
        error instanceof TypeError
          ? `The connection to the API at ${backendUrl} was interrupted while computing this grid point. The backend may still be online; check its logs and retry the analysis. If this happens consistently, check the hosting request timeout and CORS configuration.`
          : error instanceof Error
          ? error.message
          : "The grid analysis request failed.";
      const runningPoint = pendingCells.find(
        (cell) => cell.status === "running",
      );
      if (runningPoint) {
        pendingCells = pendingCells.map((cell) =>
          cell.flatIndex === runningPoint.flatIndex
            ? {
                ...cell,
                status: "failed",
                optimizationStatus: "request_failed",
                verificationStatus: "not_performed",
                feasible: false,
                reason: errorMessage,
              }
            : cell,
        );
        setCells(pendingCells);
        setCompletedPoints(
          pendingCells.filter(
            (cell) => cell.status !== "pending" && cell.status !== "running",
          ).length,
        );
      }
      setGridError(errorMessage);
    } finally {
      setGridRunning(false);
      setStopPending(false);
    }
  }

  const verifiedCount = cells.filter((cell) => cell.status === "verified").length;
  const unverifiedCount = cells.filter(
    (cell) => cell.status === "unverified",
  ).length;
  const selectedSolution = selectedPoint?.optimizationResult;
  const flightDays =
    selectedPoint && selectedSolution
      ? (Date.parse(selectedPoint.arrivalUtc) -
          Date.parse(selectedPoint.departureUtc)) /
        86400000
      : undefined;
  const statusLabel = gridRunning
    ? "RUNNING"
    : gridError
      ? "ERROR"
      : completedPoints === totalGridPoints
        ? "COMPLETE"
        : completedPoints > 0
          ? "PAUSED"
          : cells.length > 0
            ? "READY"
            : "NOT RUN";

  return (
    <main className="simulator">
      <header className="topbar">
        <div className="brand">
          <div className="brand-name">Interplanetary Transfer Solver</div>
        </div>
        <nav className="topnav" aria-label="Primary">
          <a className="nav-active" href="#mission">
            Mission
          </a>
          <a href="#trajectory">Analysis</a>
          <a href="#system-status">System</a>
        </nav>
        <BackendStatus />
      </header>

      <div className="workspace-heading">
        <div>
          <div className="eyebrow">MISSION WORKSPACE / UNTITLED</div>
          <h1>Transfer design</h1>
        </div>
        <div className="workspace-actions">
          <button
            className="button button-secondary"
            type="button"
            disabled
            title="Mission import/export is planned for a later milestone"
          >
            Import / Export
          </button>
          {gridRunning ? (
            <button
              className="button button-secondary"
              type="button"
              onClick={() => {
                stopRequested.current = true;
                setStopPending(true);
              }}
            >
              Stop after current point
            </button>
          ) : (
            <button
              className="button button-primary"
              type="submit"
              form="mission-form"
            >
              Run 5 × 5 analysis
            </button>
          )}
        </div>
      </div>

      <div className="workspace-grid">
        <form
          id="mission-form"
          className="config-panel"
          aria-label="Mission configuration"
          onSubmit={runAnalysis}
        >
          <div className="panel-title-row">
            <h2>Mission configuration</h2>
            <span className="step-index">01</span>
          </div>
          <fieldset className="mission-inputs" disabled={gridRunning}>
          <div className="form-section">
            <h3>Transfer</h3>
            <div className="form-grid">
              <label className="field">
                <span>Departure body</span>
                <select
                  value={departureBody}
                  onChange={(event) => updateDeparture(event.target.value)}
                >
                  {bodies.map((body) => (
                    <option key={body} value={body} disabled={body === arrivalBody}>
                      {body}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Arrival body</span>
                <select
                  value={arrivalBody}
                  onChange={(event) => updateArrival(event.target.value)}
                >
                  {bodies.map((body) => (
                    <option key={body} value={body} disabled={body === departureBody}>
                      {body}
                    </option>
                  ))}
                </select>
              </label>
              <Field
                label="Departure window start"
                name="departureWindowStart"
                type="date"
                value="2031-01-01"
              />
              <Field
                label="Departure window end"
                name="departureWindowEnd"
                type="date"
                value="2031-12-31"
              />
              <Field
                label="Arrival window start"
                name="arrivalWindowStart"
                type="date"
                value="2031-06-01"
              />
              <Field
                label="Arrival window end"
                name="arrivalWindowEnd"
                type="date"
                value="2032-12-31"
              />
            </div>
            {notice && <p className="form-notice" role="status">{notice}</p>}
            {gridError && <p className="form-error" role="alert">{gridError}</p>}
          </div>

          <details className="form-section" open>
            <summary>
              <span>Departure orbit · {departureBody}</span>
              <span className="summary-chevron" aria-hidden="true" />
            </summary>
            <div className="form-grid orbit-fields">
              <Field label="Altitude" name="departureAltitude" value="300" unit="km" min="0" />
              <Field label="Eccentricity" name="departureEccentricity" value="0" min="0" step="any" />
              <Field label="Inclination" name="departureInclination" value="0" unit="deg" step="any" />
              <Field label="RAAN" name="departureRaan" value="0" unit="deg" step="any" />
              <Field
                label="Argument of periapsis"
                name="departureArgumentOfPeriapsis"
                value="0"
                unit="deg"
                step="any"
              />
              <Field
                label="Initial true anomaly"
                name="departureTrueAnomaly"
                value="0"
                unit="deg"
                step="any"
              />
            </div>
          </details>

          <details className="form-section">
            <summary>
              <span>Target orbit · {arrivalBody}</span>
              <span className="summary-chevron" aria-hidden="true" />
            </summary>
            <div className="form-grid orbit-fields">
              <Field label="Altitude" name="targetAltitude" value="500" unit="km" min="0" />
              <Field label="Eccentricity" name="targetEccentricity" value="0" min="0" step="any" />
              <Field label="Inclination" name="targetInclination" value="0" unit="deg" step="any" />
              <Field label="RAAN" name="targetRaan" value="0" unit="deg" step="any" />
              <Field
                label="Argument of periapsis"
                name="targetArgumentOfPeriapsis"
                value="0"
                unit="deg"
                step="any"
              />
              <p className="field-hint">Arrival phase is selected by the optimizer.</p>
            </div>
          </details>

          <details className="form-section">
            <summary>
              <span>Spacecraft &amp; propulsion</span>
              <span className="summary-chevron" aria-hidden="true" />
            </summary>
            <div className="form-grid orbit-fields">
              <Field label="Initial wet mass" name="initialMass" value="1000" unit="kg" min="0" step="any" />
              <Field label="Dry mass" name="dryMass" value="500" unit="kg" min="0" step="any" />
              <Field label="Thrust" name="thrust" value="0.5" unit="N" min="0" step="any" />
              <Field label="Specific impulse" name="specificImpulse" value="3000" unit="s" min="0" step="any" />
            </div>
          </details>
          </fieldset>
          <div className="panel-footer">
            Results remain in page memory only · no persistent storage
          </div>
        </form>

        <section className="analysis-column" id="trajectory">
          <div className="visual-panel">
            <div className="visual-header">
              <div>
                <h2>Transfer analysis</h2>
                <p>
                  {gridRunning
                    ? `Computing ${completedPoints} of ${totalGridPoints} grid points`
                    : `${verifiedCount} verified solutions${unverifiedCount ? ` · ${unverifiedCount} converged but not verified (red outline)` : ""} · select a shaded plot cell to inspect`}
                </p>
              </div>
              <span className="result-status">{statusLabel}</span>
            </div>
            {(gridRunning || completedPoints > 0) && (
              <div className="grid-progress" aria-live="polite">
                <progress value={completedPoints} max={totalGridPoints} />
                <span>
                  {completedPoints} / {totalGridPoints}
                  {stopPending ? " · stopping after this point" : ""}
                </span>
              </div>
            )}
            <div className="analysis-visuals">
              <section className="visual-card" aria-labelledby="porkchop-title">
                <div className="visual-card-heading">
                  <h3 id="porkchop-title">Porkchop plot</h3>
                  <p>Propellant consumption · kg · red outline: not verified</p>
                </div>
                <PorkchopPlot
                  cells={cells}
                  onSelect={(point) => setSelectedPoint(point)}
                />
              </section>
              <section className="visual-card" aria-labelledby="map-title">
                <div className="visual-card-heading">
                  <h3 id="map-title">Trajectory map</h3>
                  <p>Sun · SSB · Mercury through Neptune</p>
                </div>
                <TrajectoryMap selectedPoint={selectedPoint} />
              </section>
            </div>
            <div className="visual-footer">
              <span><i className="legend-swatch legend-verified" /> Verified</span>
              <span><i className="legend-swatch legend-infeasible" /> Infeasible</span>
              <span><i className="legend-swatch legend-unverified" /> Converged, not verified</span>
              <span><i className="legend-swatch legend-failed" /> Failed</span>
              <span className="muted-label">
                {selectedPoint
                  ? `${selectedPoint.departureUtc.slice(0, 10)} → ${selectedPoint.arrivalUtc.slice(0, 10)}`
                  : "No solution selected"}
              </span>
            </div>
          </div>

          <div className="results-panel">
            <div className="results-heading">
              <div>
                <h2>Selected trajectory</h2>
                <p>
                  {selectedSolution
                    ? `${selectedSolution.departure_body} → ${selectedSolution.arrival_body} · ${selectedPoint?.status === "verified" ? "stored verified grid solution" : "stored grid solution · failed independent verification"}`
                    : "Select a shaded porkchop cell to inspect its stored solution."}
                </p>
              </div>
              <span className="result-status">
                {selectedPoint?.verificationStatus.toUpperCase() ?? "NOT SELECTED"}
              </span>
            </div>
            <div className="metrics-grid">
              <div className="metric">
                <span>Time of flight</span>
                <strong>{flightDays !== undefined ? flightDays.toFixed(1) : "—"}</strong>
                <small>days</small>
              </div>
              <div className="metric">
                <span>Propellant consumed</span>
                <strong>
                  {selectedPoint?.propellantConsumedKg !== undefined
                    ? selectedPoint.propellantConsumedKg.toFixed(2)
                    : "—"}
                </strong>
                <small>
                  {selectedPoint?.status === "unverified"
                    ? "kg · optimizer value, not verified"
                    : "kg · independently verified"}
                </small>
              </div>
              <div className="metric">
                <span>Arrival mass</span>
                <strong>
                  {selectedPoint?.finalMassKg !== undefined
                    ? selectedPoint.finalMassKg.toFixed(2)
                    : "—"}
                </strong>
                <small>kg</small>
              </div>
              <div className="metric">
                <span>Verification</span>
                <strong className="metric-pending">
                  {selectedPoint?.verificationStatus ?? "Pending"}
                </strong>
                <small>independent propagation</small>
              </div>
            </div>
          </div>
        </section>
      </div>
      <footer id="system-status" className="app-footer">
        <span>Finite-thrust mission design environment</span>
        <span>Units: km · s · kg · UTC / TDB</span>
      </footer>
    </main>
  );
}
