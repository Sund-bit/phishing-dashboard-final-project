# syntax=docker/dockerfile:1
# Backend image: PHP REST API (Apache) + the Python model it calls.
# Multi-stage: stage 1 builds the Python environment, stage 2 is the slim runtime.

############################ Stage 1: build the Python environment
FROM php:8.3-apache AS builder
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv \
 && rm -rf /var/lib/apt/lists/*
COPY ml/requirements.txt /tmp/requirements.txt
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt

############################ Stage 2: runtime
FROM php:8.3-apache AS runtime
# python3 runs the venv; libgomp1 is the OpenMP runtime used by XGBoost
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 libgomp1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/venv /opt/venv
ENV PYTHON_BIN=/opt/venv/bin/python \
    ML_DIR=/var/www/html/ml \
    DATA_DIR=/var/www/html/data

COPY apache/api.conf /etc/apache2/sites-available/000-default.conf
WORKDIR /var/www/html
COPY public ./public
COPY src ./src
COPY ml ./ml
COPY data ./data
RUN chown -R www-data:www-data /var/www/html

EXPOSE 80
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=6 \
  CMD php -r "exit(@file_get_contents('http://localhost/api/health') === false ? 1 : 0);"
