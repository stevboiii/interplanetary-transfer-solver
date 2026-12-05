FROM condaforge/miniforge3:latest

WORKDIR /app

COPY environment.yml .

RUN conda env create -f environment.yml

SHELL ["conda", "run", "-n", "transfer-optimizer", "/bin/bash", "-c"]

COPY scripts/download_kernels.py scripts/download_kernels.py
COPY kernels/manifest.json kernels/manifest.json

RUN python scripts/download_kernels.py

COPY . .

CMD ["conda", "run", "--no-capture-output", "-n", "transfer-optimizer", "sh", "-c", "exec python -m uvicorn app.main:app --host 0.0.0.0 --port \"${PORT:-8000}\""]