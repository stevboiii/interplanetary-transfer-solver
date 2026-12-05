import type { PorkchopGridCell } from "./porkchop-types";

const GRID_SIZE = 25;
const VIEW_SIZE = 520;
const PLOT_X = 74;
const PLOT_Y = 24;
const PLOT_SIZE = 410;
const CELL_SIZE = PLOT_SIZE / GRID_SIZE;
const AXIS_TICKS = [0, 6, 12, 18, 24];

function formatDate(value: string) {
  if (!value) return "—";
  return new Date(value).toLocaleDateString("en", {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
}

function cellFill(cell: PorkchopGridCell, min: number, max: number) {
  if (cell.status === "running") return "#e9a23b";
  if (cell.status === "infeasible") return "#d9dde2";
  if (cell.status === "failed") return "#cf6666";
  if (cell.status !== "verified" || cell.propellantConsumedKg === undefined) {
    return "#f0f2f4";
  }
  const ratio =
    max > min
      ? (cell.propellantConsumedKg - min) / (max - min)
      : 0.5;
  return `hsl(${210 - ratio * 175} 68% 48%)`;
}

function describeCell(cell: PorkchopGridCell) {
  const status = cell.status.toUpperCase();
  const result =
    cell.status === "verified" &&
    cell.propellantConsumedKg !== undefined
      ? ` · ${cell.propellantConsumedKg.toFixed(2)} kg propellant`
      : cell.reason
        ? ` · ${cell.reason}`
        : "";
  return `${status} · Depart ${cell.departureUtc} · Arrive ${cell.arrivalUtc}${result}`;
}

export function PorkchopPlot({
  cells,
  onSelect,
}: {
  cells: PorkchopGridCell[];
  onSelect: (cell: PorkchopGridCell) => void;
}) {
  const verifiedValues = cells
    .filter(
      (cell) =>
        cell.status === "verified" &&
        cell.propellantConsumedKg !== undefined,
    )
    .map((cell) => cell.propellantConsumedKg)
    .filter((value): value is number => value !== undefined);
  const minPropellant = verifiedValues.length
    ? Math.min(...verifiedValues)
    : 0;
  const maxPropellant = verifiedValues.length
    ? Math.max(...verifiedValues)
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
    <div className="porkchop-plot">
      <div className="porkchop-chart">
        <svg
          viewBox={`0 0 ${VIEW_SIZE} ${VIEW_SIZE}`}
          role="img"
          aria-label={`25 by 25 departure and arrival date grid. ${verifiedValues.length} points are verified; ${completedCount} points are complete.`}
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
            const isSelectable = cell.status === "verified";
            return (
              <rect
                key={cell.flatIndex}
                x={x}
                y={y}
                width={CELL_SIZE}
                height={CELL_SIZE}
                className="porkchop-cell"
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
                    index === 0 ? "start" : index === 24 ? "end" : "middle"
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
            <span>Run analysis to populate verified propellant values.</span>
          </div>
        )}
      </div>
      {verifiedValues.length > 0 && (
        <div className="porkchop-color-scale" aria-label="Verified propellant color range">
          <span>{minPropellant.toFixed(1)} kg</span>
          <span className="porkchop-color-gradient" />
          <span>{maxPropellant.toFixed(1)} kg</span>
        </div>
      )}
    </div>
  );
}
