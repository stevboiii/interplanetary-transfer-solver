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
orbit resolution, and orbit reconstruction endpoints.