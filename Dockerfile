# syntax=docker/dockerfile:1
# DripGrid for AGRARIAN Testbed 3 (satellite node: Raspberry Pi 5 + Ubotica CogniSAT-XE2).
# Build from the repository root, for the device:
#   docker buildx build --platform linux/arm64 --load -t dripgrid:2.0.0 .
# src/data/pool.eo.csv and src/data/input_spec.json must exist first (see README.md, "Before building").
FROM python:3.12-slim

ARG VERSION=2.0.0
LABEL org.opencontainers.image.title="dripgrid" \
      org.opencontainers.image.description="DripGrid virtual soil-moisture estimator (AGRARIAN OC2), runs model_single.unn via Ubotica's csa" \
      org.opencontainers.image.version="${VERSION}"

# System libraries for the CogniSAT-XE2 (Testbed 3 container guide).
RUN apt-get update \
 && apt-get install -y --no-install-recommends libusb-1.0-0 iputils-ping can-utils \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src/ /app
# /app/work: run-time files (csa's folder, debug logs). 1777 so any --user can write there.
RUN mkdir -p /app/work && chmod 1777 /app/work && chmod 755 /app/run.sh

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
ENTRYPOINT ["/app/run.sh"]
