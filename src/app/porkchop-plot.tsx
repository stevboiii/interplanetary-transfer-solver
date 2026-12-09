import type { PorkchopGridCell } from "./porkchop-types";

const GRID_SIZE = 5;
const VIEW_SIZE = 520;
const PLOT_X = 74;
const PLOT_Y = 24;
const PLOT_SIZE = 410;
const CELL_SIZE = PLOT_SIZE / GRID_SIZE;
const AXIS_TICKS = Array.from({ length: 5 }, (_, index) =>
  Math.round((index * (GRID_SIZE - 1)) / 4),
);
const LOW_PROPELLANT_RGB = [8, 48, 107];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
const MID_PROPELLANT_RGB = [245, 245, 245];
const HIGH_PROPELLANT_RGB = [127, 0, 0];

function formatDate(value: string) {
  if (!value) return "—";
  return new Date(value).toLocaleDateString("en", {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
}

function interpolateColor(start: number[], end: number[], ratio: number) {
  const channels = start.map((channel, index) =>
    Math.round(channel + (end[index] - channel) * ratio)
      .toString(16)
      .padStart(2, "0"),
  );
  return `#${channels.join("")}`;
}

function propellantColor(value: number, min: number, max: number) {
  const ratio = max > min ? (value - min) / (max - min) : 0.5;
  return ratio <= 0.5
    ? interpolateColor(LOW_PROPELLANT_RGB, MID_PROPELLANT_RGB, ratio * 2)
    : interpolateColor(
        MID_PROPELLANT_RGB,
        HIGH_PROPELLANT_RGB,
        (ratio - 0.5) * 2,
      );
}

/** Points shaded by propellant: verified ones and converged-but-unverified ones. */
function hasPropellantShade(cell: PorkchopGridCell) {
  return (
    (cell.status === "verified" || cell.status === "unverified") &&
    cell.propellantConsumedKg !== undefined
  );
}

function cellFill(cell: PorkchopGridCell, min: number, max: number) {
  if (cell.status === "infeasible") return "#454a52";
  if (!hasPropellantShade(cell) || cell.propellantConsumedKg === undefined) {
    return "transparent";
  }
  return propellantColor(cell.propellantConsumedKg, min, max);
}

function ipoptTerminationStatus(cell: PorkchopGridCell) {
  const terminationStatus = cell.solverDiagnostics?.termination_status;
  if (typeof terminationStatus === "string" && terminationStatus.length > 0) {
    return terminationStatus;
  }
  if (cell.optimizationStatus === "not_run") return "Not run";
  if (cell.status === "pending") return "Pending";
  if (cell.status === "running") return "Running";
  return "Not reported";
}

function finalIterationMetric(cell: PorkchopGridCell, name: string) {
  const finalIteration = cell.solverDiagnostics?.final_iteration;
  if (
    typeof finalIteration !== "object" ||
    finalIteration === null ||
    Array.isArray(finalIteration)
  ) {
    return "—";
  }
  const value = Reflect.get(finalIteration, name);
  return typeof value === "number" && Number.isFinite(value)
    ? value.toExponential(3)
    : "—";
}

function initialGuessMetric(cell: PorkchopGridCell, name: string) {
  const diagnostics = cell.solverDiagnostics?.initial_guess_diagnostics;
  if (
    typeof diagnostics !== "object" ||
    diagnostics === null ||
    Array.isArray(diagnostics)
  ) {
    return "—";
  }
  const value = Reflect.get(diagnostics, name);
  return typeof value === "number" && Number.isFinite(value)
    ? value.toExponential(3)
    : "—";
}

function initialGuessMethod(cell: PorkchopGridCell) {
  const diagnostics = cell.solverDiagnostics?.initial_guess_diagnostics;
  if (
    typeof diagnostics !== "object" ||
    diagnostics === null ||
    Array.isArray(diagnostics)
  ) {
    return "—";
  }
  const method = Reflect.get(diagnostics, "method");
  return typeof method === "string" ? method : "—";
}

function solverAttemptSummary(cell: PorkchopGridCell) {
  const attempts = cell.solverDiagnostics?.attempts;
  if (!Array.isArray(attempts)) return "—";
  return attempts
    .filter(isRecord)
    .map((attempt, index) => {
      const status = Reflect.get(attempt, "termination_status");
      const iterations = Reflect.get(attempt, "iterations");
      const finalIteration = Reflect.get(attempt, "final_iteration");
      const primal =
        typeof finalIteration === "object" && finalIteration !== null
          ? Reflect.get(finalIteration, "inf_pr")
          : undefined;
      const dual =
        typeof finalIteration === "object" && finalIteration !== null
          ? Reflect.get(finalIteration, "inf_du")
          : undefined;
      return `#${index + 1} ${String(status)} · ${String(iterations)} it · pr ${Number(primal).toExponential(2)} · du ${Number(dual).toExponential(2)}`;
    })
    .join("; ");
}

function formatIterationValue(value: unknown) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toExponential(2)
    : "—";
}

function IterationTraceDetails({ cell }: { cell: PorkchopGridCell }) {
  const continuation = cell.solverDiagnostics?.mesh_continuation;
  const finalTrace = cell.solverDiagnostics?.iteration_trace;
  const groups = Array.isArray(continuation)
    ? continuation.filter(isRecord).map((stage, index) => ({
        label: `Mesh ${String(Reflect.get(stage, "mesh_elements"))} · ${String(Reflect.get(stage, "termination_status"))}`,
        trace: Array.isArray(Reflect.get(stage, "iteration_trace"))
          ? (Reflect.get(stage, "iteration_trace") as unknown[]).filter(isRecord)
          : [],
        key: index,
      }))
    : [
        {
          label: "Requested mesh",
          trace: Array.isArray(finalTrace)
            ? finalTrace.filter(isRecord)
            : [],
          key: 0,
        },
      ];
  const visibleGroups = groups.filter((group) => group.trace.length > 0);
  if (visibleGroups.length === 0) return <>—</>;
  return (
    <details>
      <summary>View IPOPT trace</summary>
      {visibleGroups.map((group) => (
        <details key={`${cell.flatIndex}-${group.key}`}>
          <summary>{group.label} · last {Math.min(group.trace.length, 12)}</summary>
          <ol>
            {group.trace.slice(-12).map((iteration, index) => (
              <li key={`${cell.flatIndex}-${group.key}-${index}`}>
                k={String(Reflect.get(iteration, "iteration"))}
                {" · pr "}
                {formatIterationValue(Reflect.get(iteration, "inf_pr"))}
                {" · du "}
                {formatIterationValue(Reflect.get(iteration, "inf_du"))}
                {" · αp "}
                {formatIterationValue(Reflect.get(iteration, "alpha_pr"))}
                {" · αd "}
                {formatIterationValue(Reflect.get(iteration, "alpha_du"))}
                {" · lgμ "}
                {formatIterationValue(Reflect.get(iteration, "lg(mu)"))}
              </li>
            ))}
          </ol>
        </details>
      ))}
    </details>
  );
}

function describeCell(cell: PorkchopGridCell) {
  const status = cell.status.toUpperCase();
  const terminationStatus = ipoptTerminationStatus(cell);
  const propellant =
    hasPropellantShade(cell) && cell.propellantConsumedKg !== undefined
      ? ` · ${cell.propellantConsumedKg.toFixed(2)} kg propellant`
      : "";
  const reason =
    cell.status !== "verified" && cell.reason ? ` · ${cell.reason}` : "";
  const result = `${propellant}${reason}`;
  return `${status} · IPOPT: ${terminationStatus} · Depart ${cell.departureUtc} · Arrive ${cell.arrivalUtc}${result}`;
}

export function PorkchopPlot({
  cells,
  onSelect,
}: {
  cells: PorkchopGridCell[];
  onSelect: (cell: PorkchopGridCell) => void;
}) {
  const verifiedCount = cells.filter(
    (cell) => cell.status === "verified",
  ).length;
  const unverifiedCells = cells.filter(
    (cell) => cell.status === "unverified",
  );
  // The colour scale spans every shaded point, so an unverified point keeps
  // its true shade and only its red outline marks it.
  const shadedValues = cells
    .filter(hasPropellantShade)
    .map((cell) => cell.propellantConsumedKg)
    .filter((value): value is number => value !== undefined);
  const minPropellant = shadedValues.length
    ? Math.min(...shadedValues)
    : 0;
  const maxPropellant = shadedValues.length
    ? Math.max(...shadedValues)
    : 0;
  const firstPoint = cells[0];
  const lastPoint = cells.at(-1);
  const departureAt = (index: number) =>
    cells.find((cell) => cell.departureIndex === index)?.departureUtc ?? "";
  const arrivalAt = (index: number) =>
    cells.find((cell) => cell.arrivalIndex === index)?.arrivalUtc ?? "";
  const completedCount = cells.filter(
    (cell) =>
      cell.status !== "pending" &&
      cell.status !== "running",
  ).length;

  return (
    <div className="porkchop-chart-layout">
      <div className="porkchop-chart">
        <svg
          viewBox={`0 0 ${VIEW_SIZE} ${VIEW_SIZE}`}
          role="img"
          aria-label={`${GRID_SIZE} by ${GRID_SIZE} departure and arrival date grid. ${verifiedCount} points are verified; ${unverifiedCells.length} converged but failed verification; ${completedCount} points are complete.`}
        >
          <rect
            x={PLOT_X}
            y={PLOT_Y}
            width={PLOT_SIZE}
            height={PLOT_SIZE}
            className="porkchop-plot-background"
          />
          {cells.map((cell) => {
            const x = PLOT_X + cell.departureIndex * CELL_SIZE;
            const y =
              PLOT_Y + (GRID_SIZE - 1 - cell.arrivalIndex) * CELL_SIZE;
            const description = describeCell(cell);
            const isSelectable =
              cell.status === "verified" ||
              (cell.status === "unverified" &&
                cell.optimizationResult !== undefined);
            return (
              <rect
                key={cell.flatIndex}
                x={x}
                y={y}
                width={CELL_SIZE}
                height={CELL_SIZE}
                className={`porkchop-cell status-${cell.status}`}
                fill={cellFill(cell, minPropellant, maxPropellant)}
                role="button"
                tabIndex={isSelectable ? 0 : -1}
                aria-label={description}
                onClick={() => isSelectable && onSelect(cell)}
                onKeyDown={(event) => {
                  if (
                    isSelectable &&
                    (event.key === "Enter" || event.key === " ")
                  ) {
                    event.preventDefault();
                    onSelect(cell);
                  }
                }}
              >
                <title>{description}</title>
              </rect>
            );
          })}
          {unverifiedCells.map((cell) => {
            // Drawn after every cell and inset, so neighbouring cells cannot
            // paint over it and the shade inside stays visible.
            const inset = 1.5;
            return (
              <rect
                key={`unverified-${cell.flatIndex}`}
                x={PLOT_X + cell.departureIndex * CELL_SIZE + inset}
                y={
                  PLOT_Y +
                  (GRID_SIZE - 1 - cell.arrivalIndex) * CELL_SIZE +
                  inset
                }
                width={CELL_SIZE - 2 * inset}
                height={CELL_SIZE - 2 * inset}
                className="porkchop-unverified-outline"
                aria-hidden="true"
              />
            );
          })}
          {AXIS_TICKS.map((index) => {
            const x = PLOT_X + index * CELL_SIZE + CELL_SIZE / 2;
            const y =
              PLOT_Y + (GRID_SIZE - 1 - index) * CELL_SIZE + CELL_SIZE / 2;
            return (
              <g key={index} className="porkchop-axis-tick">
                <line
                  x1={x}
                  y1={PLOT_Y + PLOT_SIZE}
                  x2={x}
                  y2={PLOT_Y + PLOT_SIZE + 4}
                />
                <text
                  x={x}
                  y={PLOT_Y + PLOT_SIZE + 17}
                  textAnchor={
                    index === 0
                      ? "start"
                      : index === GRID_SIZE - 1
                        ? "end"
                        : "middle"
                  }
                >
                  {formatDate(
                    departureAt(index) || firstPoint?.departureUtc || "",
                  )}
                </text>
                <line x1={PLOT_X - 4} y1={y} x2={PLOT_X} y2={y} />
                <text x={PLOT_X - 7} y={y + 3} textAnchor="end">
                  {formatDate(arrivalAt(index) || lastPoint?.arrivalUtc || "")}
                </text>
              </g>
            );
          })}
          <text
            x={PLOT_X + PLOT_SIZE / 2}
            y={VIEW_SIZE - 9}
            className="porkchop-axis-label"
            textAnchor="middle"
          >
            DEPARTURE DATE
          </text>
          <text
            x="15"
            y={PLOT_Y + PLOT_SIZE / 2}
            className="porkchop-axis-label"
            textAnchor="middle"
            transform={`rotate(-90 15 ${PLOT_Y + PLOT_SIZE / 2})`}
          >
            ARRIVAL DATE
          </text>
        </svg>
        {!cells.length && (
          <div className="porkchop-empty-message">
            <strong>No grid computed</strong>
            <span>Run analysis to populate propellant values.</span>
          </div>
        )}
      </div>
      <div
        className="porkchop-color-scale"
        aria-label="Propellant consumed color scale: red is highest, blue is lowest"
      >
        <span>{shadedValues.length ? `${maxPropellant.toFixed(1)} kg` : "—"}</span>
        <span className="porkchop-color-gradient" />
        <span>{shadedValues.length ? `${minPropellant.toFixed(1)} kg` : "—"}</span>
      </div>
      {cells.length > 0 && (
        <details className="porkchop-diagnostics">
          <summary>
            Grid point diagnostics · {completedCount} of {cells.length} complete
          </summary>
          <p className="porkchop-diagnostics-note">
            Final-iteration IPOPT values; objective and infeasibilities use
            scaled NLP units. Initial-guess defects and violations use physical
            units and are measured before IPOPT changes the seed.
          </p>
          <div className="porkchop-diagnostics-table">
            <table>
              <thead>
                <tr>
                  <th scope="col">Point</th>
                  <th scope="col">Departure</th>
                  <th scope="col">Arrival</th>
                  <th scope="col">Result</th>
                  <th scope="col">IPOPT termination</th>
                  <th scope="col">Initial guess attempts</th>
                  <th scope="col">Recent iterations</th>
                  <th scope="col">inf_pr</th>
                  <th scope="col">inf_du</th>
                  <th scope="col">objective</th>
                  <th scope="col">lg(mu)</th>
                  <th scope="col">alpha_pr</th>
                  <th scope="col">alpha_du</th>
                  <th scope="col">Initial guess</th>
                  <th scope="col">Max position defect norm (km)</th>
                  <th scope="col">Max velocity defect norm (km/s)</th>
                  <th scope="col">Max mass defect (kg)</th>
                  <th scope="col">Initial position residual norm (km)</th>
                  <th scope="col">Initial velocity residual norm (km/s)</th>
                  <th scope="col">Terminal position residual norm (km)</th>
                  <th scope="col">Terminal velocity residual norm (km/s)</th>
                  <th scope="col">Initial thrust-control norm</th>
                  <th scope="col">Activity bound violation</th>
                  <th scope="col">Command bound violation</th>
                  <th scope="col">Thrust bound violation (N)</th>
                  <th scope="col">Dry-mass violation (kg)</th>
                </tr>
              </thead>
              <tbody>
                {cells.map((cell) => (
                  <tr key={cell.flatIndex}>
                    <th scope="row">
                      D{cell.departureIndex + 1} · A{cell.arrivalIndex + 1}
                    </th>
                    <td>{cell.departureUtc}</td>
                    <td>{cell.arrivalUtc}</td>
                    <td>{cell.status}</td>
                    <td className="porkchop-termination-status">
                      {ipoptTerminationStatus(cell)}
                    </td>
                    <td>{solverAttemptSummary(cell)}</td>
                    <td><IterationTraceDetails cell={cell} /></td>
                    <td>{finalIterationMetric(cell, "inf_pr")}</td>
                    <td>{finalIterationMetric(cell, "inf_du")}</td>
                    <td>{finalIterationMetric(cell, "objective")}</td>
                    <td>{finalIterationMetric(cell, "lg(mu)")}</td>
                    <td>{finalIterationMetric(cell, "alpha_pr")}</td>
                    <td>{finalIterationMetric(cell, "alpha_du")}</td>
                    <td>{initialGuessMethod(cell)}</td>
                    <td>
                      {initialGuessMetric(cell, "maximum_position_defect_km")}
                    </td>
                    <td>
                      {initialGuessMetric(cell, "maximum_velocity_defect_km_s")}
                    </td>
                    <td>
                      {initialGuessMetric(cell, "maximum_mass_defect_kg")}
                    </td>
                    <td>
                      {initialGuessMetric(cell, "initial_position_residual_km")}
                    </td>
                    <td>
                      {initialGuessMetric(
                        cell,
                        "initial_velocity_residual_km_s",
                      )}
                    </td>
                    <td>
                      {initialGuessMetric(cell, "terminal_position_residual_km")}
                    </td>
                    <td>
                      {initialGuessMetric(
                        cell,
                        "terminal_velocity_residual_km_s",
                      )}
                    </td>
                    <td>
                      {initialGuessMetric(
                        cell,
                        "maximum_thrust_control_norm",
                      )}
                    </td>
                    <td>
                      {initialGuessMetric(
                        cell,
                        "maximum_activity_bound_violation",
                      )}
                    </td>
                    <td>
                      {initialGuessMetric(
                        cell,
                        "maximum_operating_command_bound_violation",
                      )}
                    </td>
                    <td>
                      {initialGuessMetric(
                        cell,
                        "maximum_thrust_bound_violation_newtons",
                      )}
                    </td>
                    <td>
                      {initialGuessMetric(cell, "dry_mass_violation_kg")}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </div>
  );
}
