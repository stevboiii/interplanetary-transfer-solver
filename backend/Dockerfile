FROM condaforge/miniforge3:latest

WORKDIR /app

COPY environment.yml .

RUN conda env create -f environment.yml

SHELL ["conda", "run", "-n", "transfer-optimizer", "/bin/bash", "-c"]

COPY . .

CMD ["conda", "run", "--no-capture-output", "-n", "transfer-optimizer", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]