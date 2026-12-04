"use client";

import { useState } from "react";
import { BackendStatus } from "./backend-status";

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

type ViewMode = "trajectory" | "porkchop";

function Field({
  label,
  value,
  unit,
  type = "number",
}: {
  label: string;
  value: string;
  unit?: string;
  type?: string;
}) {
  return (
    <label className="field">
      <span>{label}</span>
      <span className="field-input-wrap">
        <input type={type} defaultValue={value} />
        {unit && <span className="field-unit">{unit}</span>}
      </span>
    </label>
  );
}

export function SimulatorWorkspace() {
  const [departureBody, setDepartureBody] = useState("Earth");
  const [arrivalBody, setArrivalBody] = useState("Mars");
  const [view, setView] = useState<ViewMode>("trajectory");
  const [notice, setNotice] = useState("");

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

  return (
    <main className="simulator">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            ITS
          </div>
          <div>
            <div className="brand-name">Interplanetary Transfer Solver</div>
            <div className="brand-caption">MISSION DESIGN · FINITE THRUST</div>
          </div>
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
          <button className="button button-secondary" type="button" disabled title="Mission import/export is planned for a later milestone">
            Import / Export
          </button>
          <button className="button button-primary" type="button" disabled title="Trajectory optimization is planned for a later milestone">
            Run analysis
          </button>
        </div>
      </div>

      <div className="workspace-grid">
        <aside className="config-panel" id="mission" aria-label="Mission configuration">
          <div className="panel-title-row">
            <h2>Mission configuration</h2>
            <span className="step-index">01</span>
          </div>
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
              <Field label="Departure window start" type="date" value="2031-01-01" />
              <Field label="Departure window end" type="date" value="2031-12-31" />
              <Field label="Arrival window start" type="date" value="2031-06-01" />
              <Field label="Arrival window end" type="date" value="2032-12-31" />
            </div>
            {notice && <p className="form-notice" role="status">{notice}</p>}
          </div>

          <details className="form-section" open>
            <summary>
              <span>Departure orbit · {departureBody}</span>
              <span className="summary-chevron" aria-hidden="true" />
            </summary>
            <div className="form-grid orbit-fields">
              <Field label="Altitude" value="300" unit="km" />
              <Field label="Eccentricity" value="0" />
              <Field label="Inclination" value="0" unit="deg" />
              <Field label="RAAN" value="0" unit="deg" />
              <Field label="Argument of periapsis" value="0" unit="deg" />
              <Field label="Initial true anomaly" value="0" unit="deg" />
            </div>
          </details>

          <details className="form-section">
            <summary>
              <span>Target orbit · {arrivalBody}</span>
              <span className="summary-chevron" aria-hidden="true" />
            </summary>
            <div className="form-grid orbit-fields">
              <Field label="Altitude" value="500" unit="km" />
              <Field label="Eccentricity" value="0" />
              <Field label="Inclination" value="0" unit="deg" />
              <Field label="RAAN" value="0" unit="deg" />
              <Field label="Argument of periapsis" value="0" unit="deg" />
              <p className="field-hint">Arrival phase is selected by the optimizer.</p>
            </div>
          </details>

          <details className="form-section">
            <summary>
              <span>Spacecraft &amp; propulsion</span>
              <span className="summary-chevron" aria-hidden="true" />
            </summary>
            <div className="form-grid orbit-fields">
              <Field label="Initial wet mass" value="1000" unit="kg" />
              <Field label="Dry mass" value="500" unit="kg" />
              <Field label="Thrust" value="0.5" unit="N" />
              <Field label="Specific impulse" value="3000" unit="s" />
            </div>
          </details>
          <div className="panel-footer">
            <span className="status-dot status-dot-muted" />
            Inputs are local only · no analysis run
          </div>
        </aside>

        <section className="analysis-column" id="trajectory">
          <div className="visual-panel">
            <div className="visual-header">
              <div>
                <h2>Trajectory view</h2>
                <p>Solar-system overview · inertial J2000</p>
              </div>
              <div className="view-tabs" role="tablist" aria-label="Analysis view">
                <button
                  type="button"
                  role="tab"
                  aria-selected={view === "trajectory"}
                  className={view === "trajectory" ? "view-tab active" : "view-tab"}
                  onClick={() => setView("trajectory")}
                >
                  Trajectory
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={view === "porkchop"}
                  className={view === "porkchop" ? "view-tab active" : "view-tab"}
                  onClick={() => setView("porkchop")}
                >
                  Porkchop
                </button>
              </div>
            </div>
            <div className="plot-area">
              {view === "trajectory" ? (
                <div className="empty-visual">
                  <div className="coordinate-label coordinate-x">X · AU</div>
                  <div className="coordinate-label coordinate-y">Y · AU</div>
                  <svg
                    className="coordinate-grid"
                    viewBox="0 0 760 440"
                    role="img"
                    aria-label="Empty trajectory plotting area with coordinate axes"
                  >
                    <line x1="52" y1="220" x2="720" y2="220" />
                    <line x1="386" y1="28" x2="386" y2="412" />
                    <line className="axis-tick" x1="219" y1="215" x2="219" y2="225" />
                    <line className="axis-tick" x1="553" y1="215" x2="553" y2="225" />
                    <line className="axis-tick" x1="381" y1="124" x2="391" y2="124" />
                    <line className="axis-tick" x1="381" y1="316" x2="391" y2="316" />
                    <text x="390" y="214">0</text>
                  </svg>
                  <div className="empty-message">
                    <div className="empty-mark" aria-hidden="true">∅</div>
                    <strong>No trajectory computed</strong>
                    <span>Configure a mission, then run an analysis when optimization is available.</span>
                  </div>
                  <div className="plot-scale">Schematic frame · no ephemeris data displayed</div>
                </div>
              ) : (
                <div className="empty-visual porkchop-empty">
                  <div className="coordinate-label coordinate-x">DEPARTURE DATE</div>
                  <div className="coordinate-label coordinate-y">ARRIVAL DATE</div>
                  <div className="porkchop-grid" aria-hidden="true">
                    {Array.from({ length: 10 }, (_, index) => (
                      <span key={index} />
                    ))}
                  </div>
                  <div className="empty-message">
                    <div className="empty-mark" aria-hidden="true">∅</div>
                    <strong>No porkchop data</strong>
                    <span>The plot will show verified propellant consumption after grid analysis.</span>
                  </div>
                  <div className="plot-scale">Color scale · propellant consumed (kg)</div>
                </div>
              )}
            </div>
            <div className="visual-footer">
              <span><i className="legend-line legend-transfer" /> Transfer path</span>
              <span><i className="legend-line legend-orbit" /> Orbit</span>
              <span className="muted-label">No solution selected</span>
            </div>
          </div>

          <div className="results-panel">
            <div className="results-heading">
              <div>
                <h2>Trajectory results</h2>
                <p>Numerical output is populated after a verified solution.</p>
              </div>
              <span className="result-status">NOT RUN</span>
            </div>
            <div className="metrics-grid">
              <div className="metric"><span>Time of flight</span><strong>—</strong><small>days</small></div>
              <div className="metric"><span>Propellant consumed</span><strong>—</strong><small>kg</small></div>
              <div className="metric"><span>Arrival mass</span><strong>—</strong><small>kg</small></div>
              <div className="metric"><span>Verification</span><strong className="metric-pending">Pending</strong><small>independent propagation</small></div>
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
