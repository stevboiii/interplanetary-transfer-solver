# Interplanetary Transfer Solver

## Development

```powershell
npm install
npm run dev
```

Backend:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r backend/requirements.txt
python backend/scripts/download_kernels.py
python -m uvicorn app.main:app --app-dir backend --reload --port 8000
python -m pytest backend/tests
```

The backend exposes `/health`, `/bodies`, UTC conversion, ephemeris state,
orbit resolution/reconstruction, ballistic coast propagation, and finite-thrust
propagation endpoints.

The coast propagator uses a DOP853 integrator with configured point-mass
gravity in the J2000 solar-system barycentric frame. It returns sampled
Cartesian states and preserves spacecraft mass.

`POST /propagation/coast` accepts `start_utc`, `end_utc`, an initial
barycentric `position_km` and `velocity_km_s`, `mass_kg`, and
`output_step_seconds`. `force_bodies` is optional and defaults to all
catalog bodies. The response includes the propagator settings and sampled
states.

`POST /propagation/finite-thrust` accepts the same initial barycentric state
and epoch fields, plus `dry_mass_kg`, a propulsion model, and ordered
`control_segments` that cover the full transfer. Constant propulsion uses
`{"kind":"constant","thrust_newtons":...,"specific_impulse_seconds":...}`.
Variable propulsion uses `{"kind":"variable","performance_points":[...]}`;
the ordered thrust/Isp points map to uniformly spaced normalized commands
from 0 to 1, with piecewise-linear interpolation for both values. Each
engine-on segment supplies a nonzero inertial `thrust_direction` (normalized
by the API); variable engines also require an `operating_command` from 0 to 1.
Engine-off segments
coast with zero thrust and mass flow. Thrust is in newtons, Isp in seconds,
mass in kilograms, and segment times in elapsed seconds from departure.
Propellant flow uses `dm/dt = -T / (Isp * 9.80665 m/s²)`. Integration stops at
dry mass rather than allowing the returned trajectory to go below it; the
response reports `status: "dry_mass_reached"` in that case.

## Single-transfer optimization

`POST /optimization/transfer` solves one fixed departure/arrival epoch pair
with a third-degree Radau direct-collocation model and IPOPT. The request
provides `departure_body`, `arrival_body`, `departure_utc`, `arrival_utc`,
`departure_orbit`, `target_orbit`, wet and dry mass, and the engine model.
The departure orbit must include `true_anomaly_deg`; the target orbit omits
it because arrival true anomaly is selected by the optimizer. The target is
an osculating two-body orbit at the arrival epoch.

The primary initial guess uses a zero-revolution, short-way Lambert
reference between the departure and arrival body centers, sampled as a
heliocentric two-body arc and converted to the barycentric frame. Endpoint
corrections match the configured departure and target orbits. A
departure-burn/coast/arrival-burn schedule seeds thrust directions and mass
flow; the Lambert reference does not constrain the optimized trajectory.
If the Lambert seed cannot be built, the solver reports that it used the
legacy linear fallback.

`mesh_elements`, `initial_guess_count`, and `max_iterations` control the
internal solve effort; `max_iterations` defaults to 5,000 (maximum 5,000).
The collocation state uses coordinates translated by the departure body's
state at departure. Interplanetary solves use 1 AU for length and
`sqrt(AU^3 / mu_sun)` for time; same-body solves use the larger configured
orbital radius and the central body's gravitational parameter. Velocity uses
the corresponding length/time scale and mass uses initial spacecraft mass.
States are `r_hat=(r-r0)/L`, `v_hat=(v-v0)/(L/T)`, and `m_hat=m/M`;
the objective is `-m_hat_final`. Boundary and collocation residuals use the
scaled states, path-clearance residuals divide by `L`, dry-mass residuals divide
by `M`, and control constraints are unitless. The optimizer response reports
these scales. Its initial-guess diagnostics report physical-unit Radau defects,
endpoint residuals, thrust-bound violations, and dry-mass violations before
IPOPT changes the seed.
IPOPT's final-iteration diagnostics
(`inf_pr`, `inf_du`, objective, `lg(mu)`, `alpha_pr`, and `alpha_du`) are
returned with the solver result; objective and infeasibilities are in the
scaled NLP units, objective is the negative final-mass fraction, and `lg(mu)`
is `log10(mu)`. All selected force bodies plus the departure and arrival
bodies are included in the gravity model. Collision avoidance uses 1.10
times each body's reference radius, or 25 times the Sun's radius;
`body_min_distance_factor` and `sun_min_distance_factor` can override these
defaults. Distance constraints are checked at the collocation nodes and
three additional points inside each mesh element.

IPOPT cannot represent discrete engine on/off decisions. The NLP uses a
three-component thrust-control vector with norm bounded by 1 for each mesh
element. Its magnitude is the continuous `engine_activity_fraction`, and its
direction sets the thrust direction. A smoothed norm couples thrust magnitude
and mass flow without a unit-direction constraint during coasting. The control
vector can be zero without a defined direction; its small smoothing term
introduces only a negligible idle mass-flow floor. Variable-engine thrust and
Isp remain coupled by the single interpolated operating command. This
relaxation does not claim to optimize categorical engine modes. In the 5 × 5
grid, the last successful solution also seeds the next point's state and
control guesses.

IPOPT uses gradient-based NLP scaling with a maximum scaled gradient of 10.
Solver diagnostics include final-iteration primal and dual infeasibility,
the last 50 IPOPT iterations, step lengths, barrier parameter, and a summary of
every initial-guess attempt. Grid solves use a coarse-to-fine mesh continuation
before the requested mesh, retaining successful coarse solutions as warm starts.

Requests and outputs use UTC ISO timestamps (converted to SPICE ET seconds),
position in km, velocity in km/s, orbit altitudes in km and angles in degrees,
mass in kg, thrust in N, and specific impulse in seconds. SPICE state queries
use J2000 relative to the solar-system barycenter and return km and km/s;
thrust acceleration is converted from m/s² to km/s² in the optimizer.

Results report solver termination, convergence, constraint feasibility,
final mass, propellant consumed, selected arrival phase, sampled path
clearances, and trajectory controls. Optimization and independent
verification are separate operations: the optimization response starts with
`verification_status: "not_performed"`.

`POST /verification/trajectory` accepts the original `optimization_request`
and its `optimization_result`. It reconstructs the transfer and propulsion
model, validates the piecewise controls, then independently propagates the
spacecraft with TudatPy using the DE440 ephemeris and the same point-mass
gravity model, J2000 frame, and solar-system-barycenter origin. Its response
includes separate `optimization_status` and `verification_status` fields and
per-check results. A result is `verified` only when the propagated path,
terminal orbit, final mass, dry-mass limit, and sampled minimum distances pass
their tolerances; otherwise the response is `verification_failed`. Infeasible
or unsuccessful optimization results are `not_eligible`.

Defaults are 10 km maximum position difference along the trajectory, 0.1 m/s
maximum velocity difference, 1 km terminal position error, 0.1 m/s terminal
velocity error, 0.01 kg final-mass error, and 0.001 km minimum-distance
tolerance. The integration step defaults to at most 60 seconds and is aligned
with the optimizer's trajectory sample times. Minimum distance is checked at
the independent integration samples. The backend must run in an environment
with TudatPy installed for this endpoint; it returns HTTP 503 when TudatPy is
unavailable.

## Porkchop grid

`POST /optimization/grid/batch` computes a row-major batch from a fixed
5 × 5 grid (25 date pairs). The request contains a normal `mission` object for
`/optimization/transfer`, four date-only window endpoints, `batch_offset`,
and `batch_size` (1–5). Each date window is sampled evenly with both
endpoints included. Arrival epochs that are not after departure are marked
infeasible without calling the optimizer.

Example request shape:

```json
{
  "mission": {
    "departure_utc": "2031-01-01T00:00:00Z",
    "arrival_utc": "2031-06-01T00:00:00Z",
    "departure_body": "earth",
    "arrival_body": "mars",
    "departure_orbit": {
      "altitude_km": 300,
      "eccentricity": 0,
      "inclination_deg": 0,
      "raan_deg": 0,
      "argument_of_periapsis_deg": 0,
      "true_anomaly_deg": 0
    },
    "target_orbit": {
      "altitude_km": 500,
      "eccentricity": 0,
      "inclination_deg": 0,
      "raan_deg": 0,
      "argument_of_periapsis_deg": 0
    },
    "initial_mass_kg": 1000,
    "dry_mass_kg": 500,
    "propulsion": {
      "kind": "constant",
      "thrust_newtons": 0.5,
      "specific_impulse_seconds": 3000
    }
  },
  "departure_window_start": "2031-01-01",
  "departure_window_end": "2031-12-31",
  "arrival_window_start": "2031-06-01",
  "arrival_window_end": "2032-12-31",
  "batch_offset": 0,
  "batch_size": 1
}
```

The service optimizes and independently verifies each feasible point.
Only successfully verified points include propellant/final-mass values and
the stored optimization and verification results; other outcomes include
their status, any available failure reason, and IPOPT's final-iteration
diagnostics (`inf_pr`, `inf_du`, objective, `lg(mu)`, `alpha_pr`, and
`alpha_du`). The grid endpoint requires TudatPy whenever a batch contains an
arrival-after-departure point and returns HTTP 503 if it is unavailable.

The workspace submits one point per request, updates the 5 × 5 plot as
responses arrive, and can stop after the in-flight point finishes. An
expandable diagnostics table displays each point's IPOPT termination status
and final-iteration values. Results
and trajectories are retained in page memory only and are lost on reload.
Verified cells are selectable to show their stored trajectory without
re-optimizing. The square porkchop plot is shown beside a solar-system
trajectory map; the map displays the Sun, barycenter, and eight planets,
without moons. Its radial √AU display scale is schematic rather than a
physical distance scale.

## Local API status

The frontend requires the separate FastAPI process at `NEXT_PUBLIC_BACKEND_URL`.
If analysis reports that it cannot reach the API, start the backend using the
command above, confirm the URL, and check that `BACKEND_CORS_ORIGINS` contains
the frontend's exact origin. The local default allows both
`http://localhost:3000` and `http://127.0.0.1:3000`, plus the production
frontend `https://interplanetary-transfer-solver.vercel.app`. The grid also
requires TudatPy for independent verification.

Hosting the frontend on Vercel does not deploy this API automatically. Deploy
the Python service separately, and set Vercel's `NEXT_PUBLIC_BACKEND_URL` to
`https://interplanetary-transfer-solver-production.up.railway.app`. The
frontend uses this Railway URL as its production fallback when the variable is
unset; local development still defaults to `http://localhost:8000`. Set
`BACKEND_CORS_ORIGINS` on Railway to
`https://interplanetary-transfer-solver.vercel.app`. Do not append `:8000` to
the public Railway URL.

The backend Docker image creates its Conda environment from
`backend/environment.yml`, pinned to Python 3.12, TudatPy 1.1.0, and Astropy
8.0.3. Runtime
modules imported by the API, including CasADi and SpiceyPy, must be listed
there. The image build downloads and checksum-verifies TudatPy's required
quadrature, station-location, and Earth-orientation resources before importing
its native modules. This catches missing resources or runtime libraries before
deployment without including the full 1.5 GB resource archive. After changing
this file, trigger a Railway image rebuild and redeploy.

The Docker build downloads and checksum-verifies the required SPICE kernels
from JPL NAIF using `backend/scripts/download_kernels.py`; the large kernel
files are intentionally excluded from Git. The container listens on Railway's
injected `PORT` (falling back to 8000 for local runs). Use the Railway public
URL as `https://<your-service>.up.railway.app` without appending `:8000`:
Railway routes the public HTTPS port to the container's listening port.

TudatPy is distributed through the `tudat-team` Conda channel rather than
the configured PyPI index. Create an environment for independent
TudatPy-based propagation comparisons and the verification endpoint with:

```powershell
conda create -n tudat-validation -c tudat-team -c conda-forge python=3.12 scipy spiceypy tudatpy=1.1.0
conda activate tudat-validation
python -m pip install -r backend\requirements.txt
python backend\scripts\compare_coast_tudat.py
uvicorn app.main:app --app-dir backend --reload
```

Run the API from this environment to enable `/verification/trajectory`.
The regular project virtual environment does not include TudatPy.

The comparison uses the same DE440 and leap-second kernels, point-mass
gravitational parameters, initial barycentric state, and epoch for both
propagators. The current cross-check covers the Sun and Earth over a one-hour
coast.
