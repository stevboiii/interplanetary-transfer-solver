# Interplanetary Transfer Solver --- Development Plan

## 1. Project Overview

### 1.1 Purpose

Build a web-based interactive application for designing and optimizing
finite-thrust spacecraft transfers using n-body gravitational dynamics.

Users configure a departure and arrival celestial body, UTC departure
and arrival time windows, initial and target orbits, spacecraft mass
properties, and propulsion performance. The application computes
optimized transfers, presents the results in a porkchop plot, and allows
users to inspect selected trajectories in an interactive 3D solar-system
visualization.

The application shall optimize the spacecraft's propulsion history and
trajectory together. It shall not treat a Lambert or impulsive transfer
as the final trajectory solution.

### 1.2 Initial goals

-   Model spacecraft motion using n-body gravity and finite thrust.
-   Optimize transfers between user-selected departure and arrival
    bodies.
-   Allow the optimizer to select the arrival phase on the user-defined
    target orbit.
-   Generate an initial 5 × 5 porkchop grid (25 date pairs).
-   Allow the user to request an exact optimization for a date pair
    between precomputed grid points.
-   Display trajectory, thrust arcs, coast intervals, and relevant
    encounter information.
-   Support mission import/export and trajectory CSV export.
-   Avoid requiring a database or persistent server-side storage in the
    initial version.

## 2. Technology Stack and Architecture

### 2.1 Frontend

-   React
-   Next.js
-   TypeScript
-   Tailwind CSS
-   Three.js with React Three Fiber for 3D visualization
-   Plotly for the porkchop plot
-   Vercel for initial frontend hosting

### 2.2 Backend

-   Python for numerical computation
-   FastAPI for the HTTP API
-   JPL SPICE kernels for celestial-body ephemerides
-   CasADi for optimization problem formulation and automatic
    differentiation
-   IPOPT as the primary continuous nonlinear programming solver
-   TudatPy for independent trajectory propagation and verification

### 2.3 Initial deployment architecture

The frontend and Python API may be deployed under the same Vercel
project if the Python dependencies, function bundle size, memory
requirements, and execution duration are supported. The frontend shall
communicate with the backend through API requests.

The initial implementation shall not require a database, user accounts,
persistent server-side result storage, or a durable job queue. Results
may be held in browser memory during the session and exported by the
user.

A grid point can take longer than the hosting proxy or browser will hold
an HTTP request open (about five minutes), so the porkchop grid runs as
an in-memory job: `POST /optimization/grid/jobs` starts it and returns a
job id at once, and the frontend polls `GET /optimization/grid/jobs/{id}`
for progress and results. Each grid point runs in its own spawned worker
process, not a server thread, so native solver and propagator code
(IPOPT, TudatPy) cannot starve the web server and delay its answers to
polls. The process exits after its point, so all of its memory is returned
before the next point starts. If a point's process dies (for example,
killed for exceeding the memory limit), that point is reported as failed
with optimization status `worker_crashed` and the job continues.

A slow or dropped poll is retried; the analysis is reported as failed only
after the backend has been unreachable for two minutes. A job lives in
backend memory and does not survive a backend restart, but the frontend
keeps every completed point: when a poll returns 404 after a restart, it
starts a new job at the point that was running. A point that is running
during two restarts is marked failed (optimization status
`backend_restarted`) and skipped. If measured optimization workloads
exceed the hosting platform's limits, a separately hosted computational
service may be introduced later.

A minimal deployment experiment shall be performed early to test
installation and execution of CasADi, IPOPT, TudatPy, and required SPICE
dependencies in the intended hosting environment.

## 3. Mission and Spacecraft Inputs

### 3.1 Spacecraft properties

The user shall provide:

-   Initial wet mass.
-   Dry mass.
-   Propulsion model.
-   Engine performance information.

The initial implementation shall support constant engine performance and
variable engine performance.

The first release supports **low-thrust engines only**: engines whose thrust
acceleration is small compared with local gravity in the departure and target
orbits, so that escape and capture are many-revolution spirals. The
multi-phase formulation (formulation document, Section 9) models those spirals
with orbit-averaged dynamics, which are not valid for short, high-thrust burns.
Request validation rejects interplanetary requests whose thrust-to-weight
ratio exceeds \(10^{-2}\); the UI shall flag such inputs before submission.

### 3.2 Constant-performance engine

For a constant-performance engine, the user shall provide:

-   Thrust magnitude.
-   Specific impulse.

The physical and optimization interpretation of these inputs is defined
in the authoritative formulation document referenced in Section 6.

### 3.3 Variable-performance engine

The user shall provide a set of engine operating points. Each point
contains a paired thrust and specific-impulse value:

`(T0, Isp0), (T1, Isp1), ... (Tn, Ispn)`

The values represent samples of an engine performance curve, ordered by
an operating parameter such as power or throttle. The input format shall
preserve this ordering and validate that values are physically
meaningful.

The mathematical treatment of the performance curve and its limits is
defined in the authoritative formulation document referenced in
Section 6. The UI and user documentation shall clearly communicate the
engine behavior supported by the implementation. Truly discrete engine
modes are a future extension.

### 3.4 Initial and target orbits

The user shall define the initial orbit around the departure body and
the target orbit around the arrival body.

The initial orbit input shall include:

-   Semi-major axis, entered as altitude above the body's reference
    surface.
-   Eccentricity.
-   Inclination.
-   Right ascension of the ascending node.
-   Argument of periapsis.
-   Initial true anomaly, if the user wishes to specify the departure
    position on the orbit.

The target orbit input shall include:

-   Semi-major axis, entered as altitude above the body's reference
    surface.
-   Eccentricity.
-   Inclination.
-   Right ascension of the ascending node.
-   Argument of periapsis.

**The user shall not be required to provide an arrival true anomaly or
arrival orbital phase.** The optimizer's treatment of arrival phase is
defined in the authoritative formulation document referenced in
Section 6. If an arrival phase is supplied in a future version, it may
be offered as an optional input.

For non-spherical bodies, the meaning and source of the reference
surface radius shall be documented. The application shall convert
user-entered altitude to the corresponding orbital radius using the
selected body's defined reference radius. The initial version may assume
a spherical reference radius unless a more detailed shape model is
implemented.

The initial orbit's departure phase must be defined. If the user does
not supply an initial true anomaly, the application shall request one.
The initial implementation requires a user-specified value so the
departure orbit is fully configured for each departure epoch. Under the
orbit-averaged escape phase, this value only sets the initial fast angle and
has a negligible effect on a many-revolution spiral; the UI and documentation
shall say so rather than imply that it fixes the departure geometry.

### 3.5 Departure and arrival bodies

The user shall select different departure and arrival bodies from the
set supported by the application.

The planned body catalogue includes the Sun's planets and selected
moons, asteroids, dwarf planets, and other minor bodies. Bodies marked
as future support in the original requirements are not mandatory for the
first release. A body shall only be selectable when the required
ephemeris coverage, gravitational parameter, physical/reference radius,
and other required data are available and validated.

Departure/arrival body availability and gravitational-body inclusion are
separate concepts. The application shall maintain a defined
gravitational force-model configuration; it shall not assume that every
selectable destination or minor body must always be included as a
gravity source.

## 4. Time Systems and Ephemerides

### 4.1 User time input

Users shall enter departure and arrival time windows in UTC. Each window
may span up to one year in the initial version.

### 4.2 Internal time conversion

SPICE ephemeris calculations use ephemeris time, conventionally
represented as TDB seconds past J2000 (often called ET by SPICE
interfaces). UTC shall therefore be converted to the SPICE time
representation before ephemeris queries and propagation.

The backend shall use SPICE time-conversion routines and the required
leap-second kernel (LSK) to convert UTC input to ET/TDB. It shall not
treat UTC and TDB as interchangeable or pass UTC strings/numeric UTC
seconds directly as though they were TDB.

All time-dependent calculations in the astrodynamics and optimization
models shall use one consistent internal epoch/time convention. The user
interface shall continue to display UTC. The application shall preserve
sufficient precision when converting between UTC and the internal time
representation.

### 4.3 Ephemeris data

-   Use local, versioned SPICE kernels for repeated ephemeris queries.
-   Load the required planetary, satellite, asteroid/minor-body, and
    leap-second kernels for supported bodies.
-   Record the kernels and versions used with exported results.
-   Do not make repeated live Horizons requests inside the optimization
    loop.
-   Validate that all requested epochs are covered by the loaded kernels
    before starting an optimization.

## 5. Supported Body Catalogue

The initial catalogue and display scope includes the Sun and major
planets; Earth's Moon; Mars's Phobos and Deimos; Jupiter's Io, Europa,
Ganymede, and Callisto; Saturn's Mimas, Enceladus, Tethys, Dione, Rhea,
Titan, and Iapetus; Uranus's Miranda, Ariel, Umbriel, Titania, and
Oberon; Neptune's Triton; Pluto and Charon; and Vesta, Ceres, Pallas,
Psyche, Haumea, Makemake, and Eris.

The Sun and major planets shall appear in the system overview. Moons
shall be shown when their planetary system is relevant to the selected
mission, and minor bodies shall be shown when selected. These are
catalogue and visualization requirements only; force-model participation
is defined by the authoritative formulation document referenced in
Section 6.

## 6. Trajectory Optimization

### 6.1 Authoritative formulation

The complete technical specification for the transfer optimization is
the [finite-thrust n-body optimization formulation](./finite_thrust_nbody_optimization_formulation.md).
That document is the single source of truth for the mathematical model,
solver transcription, scaling, initialization, and related technical
decisions. This development plan intentionally does not repeat those
formulation details.

Implementation, debugging, or changes that affect the optimization
model shall consult and update the formulation document. Any necessary
implementation-specific deviation shall be recorded there rather than
duplicated here.

### 6.2 Result reporting

For each result, record:

-   Solver termination status.
-   Whether the NLP converged, and how far optimality is established:
    `optimal` (IPOPT converged), `acceptable` (IPOPT stopped at its
    acceptable-level criteria) or `not_proven` (IPOPT stopped for another
    reason, such as the iteration limit).
-   Whether the solution satisfies feasibility tolerances.
-   Whether independent verification passed.
-   Final mass and propellant consumption.
-   Solver and seed diagnostics as specified by the formulation
    document.

A solver success flag alone shall not mean that a trajectory is
physically verified. Conversely, a missing success flag alone shall not
discard a trajectory: a final iterate that satisfies every feasibility
tolerance is a valid transfer and is kept, with optimization status
`feasible_unconverged`, its optimality reported as `not_proven`, and a reason
stating that a higher final mass may exist. It is verified like any other
result. The same holds when the maximum-final-mass stage ends without a
feasible iterate: the feasible minimum-thrust-stage transfer it started from
(at the available thrust) is returned instead, with optimality `not_proven`
and a reason saying its final mass was not optimized.

## 7. Porkchop Plot Generation and Exact-Point Optimization

### 7.1 Initial grid

The initial porkchop plot shall use a 5 × 5 grid (25 points) spanning the
user-specified departure and arrival time windows. Each grid point
corresponds to a fixed departure epoch and arrival epoch and requires a
separate trajectory optimization.

The grid resolution shall be configurable for future use. Higher
resolutions shall not be required for the initial release.

### 7.2 Grid-point results

For each grid point, the application shall store in browser-session
memory:

-   Departure and arrival epochs.
-   Optimization status.
-   Feasibility and verification status.
-   Final mass.
-   Propellant mass consumed.
-   The optimized trajectory and control history, if available.
-   Solver termination status and final-iteration IPOPT diagnostics, including
    primal/dual infeasibility, objective, barrier parameter, and step sizes.

The plot shall display propellant consumption for feasible, successfully
verified solutions, including `feasible_unconverged` ones; their IPOPT
termination status stays visible so that unproven optimality is not mistaken
for an optimum. A converged solution that fails independent verification
is shown as `unverified`: it keeps its optimizer propellant value and shade on
the common colour scale, but is outlined in red, labelled "converged, not
verified" with the failed checks, and counted as not feasible. Infeasible and
failed points shall be visually distinguished and shall not be assigned a
misleading propellant value. IPOPT's `Infeasible_Problem_Detected` is local to the initial guess,
not a proof that no transfer exists, so such a point is shown as `failed`
with a reason saying a transfer is not ruled out. `infeasible` is reserved
for screened points and for points whose converged minimum-thrust stage
needs more than the available thrust.

Before optimizing, each point is screened with a low-thrust delta-v and
burn-time estimate (formulation document, Section 5a). A point that is clearly
out of reach is reported as infeasible with optimization status `screened`
and a reason, without running the optimizer. A screened point is an
engineering estimate, not a proof of infeasibility.

Results shall be displayed progressively as calculations finish. The
application should parallelize independent grid-point calculations where
the hosting environment permits. Each point is first seeded from its nearest
already-solved neighbour (spiral phases and boundary longitudes; formulation
document, Section 9.6), falling back to the cold seed if that attempt does not
produce an accepted transfer. A point whose neighbour seed fails therefore
takes up to two solves.

### 7.3 Selecting a precomputed grid point

When the user selects a grid point whose exact departure/arrival pair
has already been calculated and verified, the application shall retrieve
and display its stored trajectory without repeating the optimization.

### 7.4 Selecting a date pair between grid points

The user shall also be able to select a departure/arrival date pair that
does not coincide with a precomputed grid point.

When the user selects such a point:

1.  Convert the selected plot coordinates into exact departure and
    arrival epochs.
2.  Identify the nearest successful, feasible grid-point solution or a
    suitable set of nearby solutions.
3.  Use a suitable nearby result only as an optional warm-start input.
    The construction and handling of optimizer initial guesses are
    governed by the formulation document referenced in Section 6.
4.  Run a new optimization with the selected departure and arrival
    epochs fixed exactly.
5.  Independently verify the resulting trajectory.
6.  Display the exact-date result and its status when computation
    finishes.

The nearest grid-point solution is an initial guess only. It shall not
be treated as the answer for the selected date pair, and the optimizer
must be free to find a different trajectory.

While the exact-point optimization is running, the UI shall indicate
that the result is pending. It shall not display an interpolated plot
value as though it were an optimized result. If the exact optimization
fails, the UI shall report that outcome.

If no nearby successful solution exists, the application may try a
generic initial guess or report that no suitable initial guess is
available. The application shall not silently substitute a different
date pair.

### 7.5 Computation and responsiveness

The frontend shall show progress and distinguish pending, completed,
infeasible, failed, unverified, and verified results. The initial implementation may
process calculations in batches to fit hosting execution limits. If the
full grid cannot fit within one API invocation, the frontend shall
request and display smaller batches. No database or persistent job
queue is required initially.

## 8. Independent Trajectory Verification

Optimized trajectories shall be independently propagated using TudatPy.
The verification configuration and interpretation shall follow the
authoritative formulation document referenced in Section 6.

Verification shall compare the independent propagation against the
optimized trajectory and assess terminal position, terminal velocity,
final mass, minimum-distance constraints, and other applicable
constraints against specified tolerances.

A trajectory shall be marked as verified only if independent propagation
confirms that it satisfies the required numerical tolerances. Keep
optimization convergence and verification status as separate fields.

For the orbit-averaged spiral phases, the optimizer's states are mean orbital
elements, not osculating states. Verification of those phases propagates the
osculating trajectory under the reconstructed steering and compares mean
elements and phase-boundary states, using tolerances suited to averaging
(formulation document, Section 9.8). The n-body phase is propagated with
TudatPy from its optimized start state.

## 9. Visualization and User Interface

### 9.1 Page layout

The webpage shall include:

-   Project title, description, and credits.
-   Mission and spacecraft input section.
-   A control to start porkchop generation.
-   A porkchop plot that is initially empty.
-   An interactive 3D solar-system visualization.
-   Mission import/export controls.

### 9.2 3D solar-system view

The initial overview shall display the Sun, solar-system barycenter,
major planets, and their orbits/positions. Major moons shall be
available when the user centers the view on their parent body; moons of
unrelated planets need not clutter the overview. Minor bodies and their
moons shall be displayed when selected as the departure or arrival body.

The user shall be able to:

-   Play, pause, restart, and scrub the animation.
-   Change animation speed.
-   Zoom, rotate, and change the view center.
-   Inspect the selected spacecraft trajectory.
-   Distinguish thrust arcs from coast intervals.

The visualization shall clearly communicate that distances and orbital
scales may require visual scaling or camera adjustments. Any nonphysical
display scaling shall not alter the underlying trajectory data.

### 9.3 Selected trajectory details

For a selected trajectory, display:

-   Spacecraft transfer path.
-   Departure and arrival orbits.
-   Thrust arcs and coast intervals.
-   Relevant celestial-body positions and encounter geometry.
-   A chronological event list containing departure, thrust-arc starts
    and ends, coast intervals, relevant closest approaches, and arrival.

Closest approaches shall be calculated from the propagated trajectory
and labeled with the body, epoch, and distance.

## 10. Data Import and Export

### 10.1 Mission JSON

The application shall export and import a mission configuration as JSON.
It shall include:

-   Departure and arrival bodies.
-   UTC time windows.
-   Initial and target orbital elements.
-   Spacecraft wet and dry mass.
-   Engine model and performance table.
-   Numerical settings and constraints.
-   Relevant schema/version information.

### 10.2 Porkchop results

A future export may include `porkchop_results.json`, containing grid
epochs, optimization outcomes, metrics, and result metadata. Full
trajectory histories need not be duplicated in this file if they are
exported separately.

### 10.3 Trajectory CSV

The application shall export the selected trajectory as CSV, with one
row per output time sample. Columns should include:

-   Time (with a clearly stated epoch and time scale).
-   Barycentric position components.
-   Barycentric velocity components.
-   Spacecraft mass.
-   Thrust magnitude.
-   Specific impulse.
-   Thrust-direction components.
-   Engine operating command/power, where applicable.
-   Engine on/off state.

The export shall identify coordinate frame, origin, units, and time
convention. JSON shall be the primary structured mission/configuration
format; CSV shall be used for tabular trajectory time-series data.

### 10.4 Suggested export structure

``` text
mission_{departure_body}_{arrival_body}/
    mission.json
    trajectory.csv
    (future) porkchop_results.json
```

## 11. Future Extensions

The following are outside the initial implementation unless explicitly
promoted into scope:

-   Additional departure/arrival bodies and ephemeris coverage.
-   More detailed spacecraft and orbital input options.
-   Higher-resolution porkchop grids and adaptive mesh refinement.
-   Support for truly discrete engine modes.
-   More detailed power-system, thermal, and engine operating
    constraints.
-   Additional optimization objectives and trajectory comparison.
-   kOS (Kerbal Operating System) trajectory/guidance export for Kerbal
    Space Program with Real Solar System.
-   Persistent storage, accounts, or background job processing if later
    required by performance or usability.

## 12. Important Engineering Rules

-   Treat the formulation document referenced in Section 6 as the
    authoritative source for all optimization-model details.
-   Do not confuse UTC with SPICE ET/TDB.
-   Do not treat a nearby precomputed porkchop solution as the result
    for a different selected date pair; it is only an initial guess for
    a new exact-date optimization.
-   Do not assign an optimized propellant value to an uncomputed point.
    A converged point that failed verification may show its optimizer
    value only when it is marked as not verified (Section 7.2).
-   Keep optimization convergence, feasibility, and independent
    verification as distinct statuses.
-   Keep the initial implementation stateless and database-free unless
    measured requirements demonstrate that persistent storage or
    background processing is necessary.
