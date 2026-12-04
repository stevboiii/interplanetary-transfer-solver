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
-   Generate an initial 25 × 25 porkchop grid.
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
persistent server-side result storage, or a background job queue.
Results may be held in browser memory during the session and exported by
the user. The backend shall return either a completed result or a clear
timeout/error response. If measured optimization workloads exceed the
hosting platform's limits, a separately hosted computational service may
be introduced later.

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

### 3.2 Constant-performance engine

For a constant-performance engine, the user shall provide:

-   Thrust magnitude.
-   Specific impulse.

The engine may also be turned off to permit coast intervals.

Thrust and specific impulse shall be treated as fixed engine properties
for this model; the optimizer controls thrust direction and whether the
engine is operating, subject to the specified limits.

### 3.3 Variable-performance engine

The user shall provide a set of engine operating points. Each point
contains a paired thrust and specific-impulse value:

`(T0, Isp0), (T1, Isp1), ... (Tn, Ispn)`

The values represent samples of an engine performance curve, ordered by
an operating parameter such as power or throttle. The input format shall
preserve this ordering and validate that values are physically
meaningful.

**Initial implementation assumption:** The engine is capable of
operating continuously between the supplied operating points. The engine
model shall interpolate thrust and specific impulse as functions of a
normalized continuous operating command `u`, where `u` selects a
position along the supplied performance curve. The optimizer shall
determine `u` independently at each control interval, together with
thrust direction and engine on/off state. The same operating command
shall determine both thrust and specific impulse; they shall not be
optimized independently.

The interpolation method shall be documented and deterministic.
Piecewise-linear interpolation is an acceptable initial implementation.
Values outside the supplied operating range shall not be extrapolated
unless explicitly supported by the engine model.

This continuous interpolation assumption must be stated in the UI and
documentation. If the real engine only supports a finite set of discrete
operating modes, interpolation between modes may not represent
physically achievable operation. Support for truly discrete engine modes
shall therefore be treated as a later extension requiring mode
enumeration or a mixed-integer optimization method. IPOPT alone shall
not be described as directly optimizing categorical/discrete engine-mode
choices.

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
arrival orbital phase.** The optimizer shall select the arrival phase
that satisfies the terminal orbit-matching conditions and best achieves
the optimization objective. If an arrival phase is supplied in a future
version, it may be offered as an optional constraint.

For non-spherical bodies, the meaning and source of the reference
surface radius shall be documented. The application shall convert
user-entered altitude to the corresponding orbital radius using the
selected body's defined reference radius. The initial version may assume
a spherical reference radius unless a more detailed shape model is
implemented.

The initial orbit's departure phase must be defined. If the user does
not supply an initial true anomaly, the application shall either request
one or explicitly make it an optimization variable. The initial
implementation should use a user-specified initial true anomaly so that
the departure state is fully determined for each departure epoch.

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

## 5. Astrodynamics and Spacecraft Dynamics

### 5.1 Reference frame

All spacecraft states used by the optimizer shall be represented in a
common solar-system barycentric inertial Cartesian reference frame, with
a consistent orientation such as J2000. Celestial-body ephemerides shall
be obtained in the same compatible origin and orientation.

User-specified orbital elements are body-centered. The application shall
convert the initial and target orbit states into the common barycentric
frame by combining the body-centered position and velocity with the
corresponding body's barycentric position and velocity at the relevant
epoch.

The implementation shall document the precise SPICE frame and origin
identifiers used and verify that transformations are consistent.

### 5.2 Spacecraft state

The propagated spacecraft state shall include:

-   Barycentric Cartesian position.
-   Barycentric Cartesian velocity.
-   Spacecraft mass.

### 5.3 Gravitational dynamics

The spacecraft acceleration shall include the gravitational acceleration
of all bodies in the configured force model. The initial force model
should include the Sun and major planets, with relevant moons and
selected minor bodies included according to the mission and validated
data availability.

For a body with gravitational parameter `mu_i` and barycentric position
`r_i(t)`, its point-mass acceleration contribution is:

`a_i = -mu_i * (r_sc - r_i(t)) / |r_sc - r_i(t)|^3`

The total gravitational acceleration is the sum of the configured body's
contributions. The implementation shall consistently define whether the
chosen origin and ephemeris states require any additional indirect
terms; it shall not mix equations for different reference-frame
formulations.

### 5.4 Propulsion dynamics

The thrust acceleration shall be:

`a_T = (T / m) * u_hat`

where `T` is thrust magnitude, `m` is current spacecraft mass, and
`u_hat` is the unit thrust-direction vector.

For a chemical or electric engine using effective specific impulse
`Isp`, mass depletion shall be modeled as:

`dm/dt = -T / (Isp * g0)`

where `g0` is standard gravitational acceleration.

When the engine is off, thrust and propellant mass flow shall be zero.

The optimizer shall enforce engine operating limits and dry-mass limits.
If future engine models depend on available electrical power, thermal
state, or other spacecraft state variables, those dependencies shall be
added explicitly rather than allowing the optimizer to request
physically unavailable performance.

### 5.5 Configured bodies

For now, the configured bodies shall be the following:
    The Sun (Physics always simulated, always appears in 3D display, never selectable as destination)
    Mercury (Physics always simulated, always appears in 3D display)
    Venus (Physics always simulated, always appears in 3D display)
    Earth (Physics always simulated, always appears in 3D display)
        The Moon (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
    Mars (Physics always simulated, always appears in 3D display)
        Phobos (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Deimos (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
    Vesta (Minor body, physics only simulated, only appears in 3D display when itself is departure or arrival body)
    Ceres (Minor body, physics only simulated, only appears in 3D display when itself is departure or arrival body)
    Pallas (Minor body, physics only simulated, only appears in 3D display when itself is departure or arrival body)
    Psyche (Minor body, physics only simulated, only appears in 3D display when itself is departure or arrival body)
    Jupiter (Physics always simulated, always appears in 3D display)
        Io (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Europa (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Ganymede (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Callisto (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
    Saturn (Physics always simulated, always appears in 3D display)
        Mimas (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Enceladus (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Tethys (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Dione (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Rhea (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Titan (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Iapetus (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
    Uranus (Physics always simulated, always appears in 3D display)
        Miranda (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Ariel (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Umbriel (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Titania (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
        Oberon (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
    Neptune (Physics always simulated, always appears in 3D display)
        Triton (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
    Pluto (Minor body, physics only simulated, only appears in 3D display when itself or one of its moons is departure or arrival body)
        Charon (Physics only simulated, only appears in 3D display when parent or the planetary system's moons is departure or arrival body)
    Haumea (Minor body, physics only simulated, only appears in 3D display when itself is departure or arrival body)
    Makemake (Minor body, physics only simulated, only appears in 3D display when itself is departure or arrival body)
    Eris (Minor body, physics only simulated, only appears in 3D display when itself is departure or arrival body)

## 6. Trajectory Optimization

### 6.1 Method

The application shall formulate each transfer as a finite-thrust
optimal-control problem and convert it into a nonlinear programming
(NLP) problem using direct collocation.

The transfer interval shall be divided into finite elements. The
spacecraft state and propulsion controls shall be represented at the
collocation nodes. Collocation constraints shall enforce consistency
with the continuous spacecraft equations of motion.

CasADi shall formulate the dynamics and optimization problem and
calculate derivatives. IPOPT shall solve the resulting continuous NLP.

The collocation scheme, polynomial degree, mesh size, and
integration/defect tolerances shall be configurable internally and may
be exposed as advanced settings after the basic implementation is
validated.

### 6.2 Decision variables

For each fixed departure epoch and arrival epoch, the optimizer shall
determine:

-   Spacecraft position, velocity, and mass throughout the transfer.
-   Thrust direction throughout the transfer.
-   Engine on/off or coast control.
-   For a variable-performance engine, the continuous operating command
    along the interpolated performance curve at each control interval.
-   Arrival orbital phase on the user-defined target orbit.

The optimizer shall not optimize thrust and specific impulse as
unrelated free variables when the engine model couples them.

### 6.3 Objective

The primary objective shall be to maximize final spacecraft mass. For
fixed initial mass, this is equivalent to minimizing propellant
consumption.

The porkchop plot shall display propellant mass consumed:

`propellant_consumed = initial_mass - final_mass`

Any characteristic delta-v value displayed in trajectory details must
have a clearly documented definition. It shall not be presented as
though it were necessarily equivalent to impulsive-transfer delta-v.

### 6.4 Boundary conditions

At departure, the spacecraft's position and velocity shall match the
user-defined initial orbit at the selected departure epoch and specified
initial orbital phase.

At arrival, the spacecraft's position and velocity shall match a point
on the user-defined target orbit around the arrival body at the selected
arrival epoch. The optimizer shall choose the target-orbit phase. The
terminal state shall be converted to the common barycentric frame using
the arrival body's ephemeris state.

The target orbit is an osculating orbit defined at the encounter epoch
unless a more advanced perturbed-orbit targeting model is implemented.
The initial version shall document this limitation.

### 6.5 Constraints

The optimizer shall enforce:

-   Spacecraft equations of motion, including configured n-body gravity
    and finite-thrust acceleration.
-   Departure position and velocity boundary conditions.
-   Arrival position and velocity matching to the target orbit at an
    optimizer-selected phase.
-   Spacecraft mass greater than or equal to dry mass throughout the
    transfer.
-   Engine operating command, thrust, throttle, and power limits.
-   Minimum permitted distance from relevant celestial bodies.
-   Any additional mission constraints explicitly supplied by the user.

The minimum-distance constraint shall be defined as a body's
physical/reference radius multiplied by a safety factor. The initial
specification uses 1.10 times the body's radius for ordinary bodies and
25.0 times the Sun's radius. These factors shall be configurable in the
model and documented. The collision-avoidance check must account for the
trajectory between collocation nodes, not merely check the nodes
themselves; the implementation shall use suitable path-constraint
enforcement and/or independent dense trajectory checking.

### 6.6 Initial guesses and convergence

The optimizer shall support multiple initial guesses for difficult
problems where practical. Initial guesses may be generated using simple
transfer approximations, neighboring solutions, or other heuristics. Any
Lambert or impulsive solution may be used only as an initial guess; it
shall not constrain the final finite-thrust trajectory.

For each result, record:

-   Solver termination status.
-   Whether the NLP converged.
-   Whether the solution satisfies feasibility tolerances.
-   Whether independent verification passed.
-   Final mass and propellant consumption.
-   Constraint residuals and relevant solver diagnostics.

A solver success flag alone shall not mean that a trajectory is
physically verified.

## 7. Porkchop Plot Generation and Exact-Point Optimization

### 7.1 Initial grid

The initial porkchop plot shall use a 25 × 25 grid spanning the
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
-   Relevant solver diagnostics.

The plot shall display propellant consumption for feasible, successfully
verified solutions. Infeasible, failed, or unverified solutions shall be
visually distinguished and shall not be assigned a misleading propellant
value.

Results shall be displayed progressively as calculations finish. The
application should parallelize independent grid-point calculations where
the hosting environment permits. Neighboring successful solutions may be
used as warm starts where appropriate.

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
3.  Use the selected nearby solution as an initial guess for the
    exact-date optimization. If practical, interpolate neighboring
    state/control histories to construct a better initial guess, while
    ensuring the resulting guess is consistent with the new boundary
    epochs.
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
infeasible, failed, and verified results. The initial implementation may
process calculations in batches to fit hosting execution limits. If a
full 25 × 25 grid cannot fit within one API invocation, the frontend
shall request and display smaller batches. No database or persistent job
queue is required initially.

## 8. Independent Trajectory Verification

Optimized trajectories shall be independently propagated using TudatPy.

The CasADi optimization model and TudatPy verification model shall use
consistent:

-   Gravitational parameters.
-   Ephemeris kernels and body states.
-   Reference frames and coordinate transformations.
-   Propulsion performance curves and mass-flow equations.
-   Initial conditions and control histories.

Verification shall compare the independent propagation against the
optimized trajectory and assess terminal position, terminal velocity,
final mass, minimum-distance constraints, and other applicable
constraints against specified tolerances.

A trajectory shall be marked as verified only if independent propagation
confirms that it satisfies the required numerical tolerances. Keep
optimization convergence and verification status as separate fields.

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
-   True discrete engine-mode optimization using mode enumeration or
    mixed-integer methods.
-   More detailed power-system, thermal, and engine operating
    constraints.
-   Additional optimization objectives and trajectory comparison.
-   kOS (Kerbal Operating System) trajectory/guidance export for Kerbal
    Space Program with Real Solar System.
-   Persistent storage, accounts, or background job processing if later
    required by performance or usability.

## 12. Development Milestones

### Milestone 1 --- Project skeleton and deployment test

-   Set up the Next.js/React/TypeScript frontend.
-   Set up the Python/FastAPI backend.
-   Deploy a minimal frontend and Python API.
-   Test installation/import of CasADi, IPOPT, TudatPy, and SPICE
    dependencies in the target hosting environment.
-   Confirm function limits and basic API request/response behavior.

### Milestone 2 --- Body data and time conversion

-   Load required SPICE kernels, including the leap-second kernel.
-   Implement UTC-to-SPICE-ET/TDB conversion.
-   Retrieve body states in the selected barycentric inertial frame.
-   Validate body positions and velocities against reference
    SPICE/Horizons results.

### Milestone 3 --- Orbit and frame transformations

-   Parse user orbital elements.
-   Convert altitude to semi-major axis using the defined reference
    radius.
-   Convert body-centered orbital states to barycentric Cartesian
    states.
-   Test initial and target orbit reconstruction.

### Milestone 4 --- N-body propagation

-   Implement the spacecraft state and configured point-mass gravity
    model.
-   Propagate a ballistic/coasting spacecraft trajectory.
-   Compare results against TudatPy.

### Milestone 5 --- Propulsion models

-   Implement constant thrust and constant specific impulse.
-   Implement mass depletion and engine-off coast intervals.
-   Implement variable engine performance using the user-provided
    performance table and documented continuous interpolation
    assumption.
-   Test thrust, Isp, and mass-flow calculations.

### Milestone 6 --- Single-transfer optimization

-   Formulate the finite-thrust optimal-control problem in CasADi.
-   Implement direct collocation and IPOPT solution.
-   Enforce departure and target-orbit arrival boundary conditions.
-   Optimize arrival orbital phase.
-   Maximize final mass subject to propulsion, dry-mass, and
    minimum-distance constraints.
-   Test convergence, feasibility, and multiple initial guesses.

### Milestone 7 --- Independent verification

-   Reconstruct optimized controls for TudatPy propagation.
-   Compare propagated states and terminal conditions.
-   Implement separate optimization and verification statuses.
-   Reject or flag trajectories that fail verification.

### Milestone 8 --- Porkchop grid

-   Generate the initial 25 × 25 date grid.
-   Solve grid points in batches.
-   Display results progressively.
-   Store grid-point solutions in browser-session memory.
-   Add infeasible/failed/verified status handling.

### Milestone 9 --- Exact-point optimization

-   Detect clicks between precomputed grid points.
-   Select nearby successful solutions as warm starts.
-   Optimize the exact selected epochs.
-   Display pending, successful, infeasible, and failed states
    accurately.

### Milestone 10 --- Visualization and exports

-   Implement the solar-system 3D overview and selected trajectory
    display.
-   Add animation, camera controls, thrust/coast visualization, and
    event list.
-   Implement mission JSON import/export and trajectory CSV export.

### Milestone 11 --- Performance and robustness

-   Profile propagation and optimization.
-   Improve warm starts, batching, and parallelization.
-   Add input validation and clear error messages.
-   Validate time/frame consistency and numerical tolerances across
    supported bodies.

### Milestone 12 --- Future extensions

-   Evaluate higher-resolution/adaptive porkchop grids.
-   Evaluate true discrete engine-mode optimization.
-   Expand body catalogue and force models.
-   Investigate kOS (Kerbal Operating System) guidance/export.

## 13. Important Engineering Rules

-   Do not substitute a Lambert solution for the optimized finite-thrust
    trajectory. It may only be used to generate an initial guess.
-   Do not claim IPOPT directly optimizes categorical discrete engine
    settings. The initial variable-performance model uses a continuous
    operating command and an interpolated performance curve.
-   Do not confuse UTC with SPICE ET/TDB.
-   Do not treat a nearby precomputed porkchop solution as the result
    for a different selected date pair; it is only an initial guess for
    a new exact-date optimization.
-   Do not assign an optimized propellant value to an uncomputed or
        unverified point.
-   Do not require the user to specify arrival true anomaly; optimize
    arrival phase on the target orbit.
-   Do not mix body-centered orbital elements with barycentric Cartesian
    states without explicit frame transformations.
-   Keep optimization convergence, feasibility, and independent
    verification as distinct statuses.
-   Keep the initial implementation stateless and database-free unless
    measured requirements demonstrate that persistent storage or
    background processing is necessary.
