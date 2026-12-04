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
orbit resolution/reconstruction, and ballistic coast propagation endpoints.

The coast propagator uses a DOP853 integrator with configured point-mass
gravity in the J2000 solar-system barycentric frame. It returns sampled
Cartesian states and preserves spacecraft mass; thrust is not applied in
Milestone 4.

`POST /propagation/coast` accepts `start_utc`, `end_utc`, an initial
barycentric `position_km` and `velocity_km_s`, `mass_kg`, and
`output_step_seconds`. `force_bodies` is optional and defaults to all
catalog bodies. The response includes the propagator settings and sampled
states.

## Local API status

The frontend's API status reflects whether the separate FastAPI process is
running at `NEXT_PUBLIC_BACKEND_URL`. It is expected to show unavailable when
that local process is stopped. Start it using the command above. Hosting the
frontend on Vercel does not deploy this API automatically; deploy the Python
service separately and configure the frontend URL when ready.

TudatPy is distributed through the `tudat-team` Conda channel rather than
the configured PyPI index. Create an environment for independent
TudatPy-based propagation comparisons with:

```powershell
conda create -n tudat-validation -c tudat-team -c conda-forge python=3.12 scipy spiceypy tudatpy=1.1.0
conda activate tudat-validation
python backend/scripts/compare_coast_tudat.py
```

The comparison uses the same DE440 and leap-second kernels, point-mass
gravitational parameters, initial barycentric state, and epoch for both
propagators. The current cross-check covers the Sun and Earth over a one-hour
coast.