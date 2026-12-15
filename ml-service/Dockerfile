# syntax=docker/dockerfile:1
# ML service image: Flask + the proposed XGBoost phishing model, served by gunicorn.
# Multi-stage: stage 1 builds the Python environment, stage 2 is the slim runtime.

############################ Stage 1: build the Python environment
FROM python:3.11-slim AS builder
COPY requirements.txt /tmp/requirements.txt
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt

############################ Stage 2: runtime
FROM python:3.11-slim AS runtime
# libgomp1 is the OpenMP runtime used by XGBoost
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1

WORKDIR /app
COPY app.py predict.py features.py novelty_features.py ./
COPY model ./model

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=6 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "--timeout", "60", "app:app"]
