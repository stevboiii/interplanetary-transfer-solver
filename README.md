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

`mesh_elements`, `initial_guess_count`, and `max_iterations` control the
internal solve effort. All selected force bodies plus the departure and
arrival bodies are included in the gravity model. Collision avoidance uses
1.10 times each body's reference radius, or 25 times the Sun's radius;
`body_min_distance_factor` and `sun_min_distance_factor` can override these
defaults. Distance constraints are checked at the collocation nodes and
three additional points inside each mesh element.

IPOPT cannot represent discrete engine on/off decisions. The initial NLP
therefore uses a continuous `engine_activity_fraction` from 0 to 1 for each
mesh element. Fractional activity represents an averaged duty cycle (with
thrust and mass flow scaled together), not a literal fractional-throttle
engine model. Variable-engine thrust and Isp remain coupled by the single
interpolated operating command. This relaxation does not claim to optimize
categorical engine modes.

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

## Local API status

The frontend's API status reflects whether the separate FastAPI process is
running at `NEXT_PUBLIC_BACKEND_URL`. It is expected to show unavailable when
that local process is stopped. Start it using the command above. Hosting the
frontend on Vercel does not deploy this API automatically; deploy the Python
service separately and configure the frontend URL when ready.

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