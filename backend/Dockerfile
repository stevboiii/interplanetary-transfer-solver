FROM condaforge/miniforge3:latest

WORKDIR /app

COPY environment.yml .

RUN conda env create -f environment.yml

SHELL ["conda", "run", "-n", "transfer-optimizer", "/bin/bash", "-c"]

COPY scripts/download_kernels.py scripts/download_kernels.py
COPY scripts/download_tudat_resources.py scripts/download_tudat_resources.py
COPY kernels/manifest.json kernels/manifest.json
COPY tudat_resources_manifest.json tudat_resources_manifest.json

RUN python scripts/download_kernels.py
RUN python scripts/download_tudat_resources.py

COPY . .

RUN python -c "from app.verification import TrajectoryVerifier; TrajectoryVerifier.ensure_tudat_available()"

CMD ["conda", "run", "--no-capture-output", "-n", "transfer-optimizer", "sh", "-c", "exec python -m uvicorn app.main:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
