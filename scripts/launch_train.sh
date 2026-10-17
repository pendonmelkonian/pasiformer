#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/experiment/main.yaml}"
COHORT="${2:?cohort table is required}"
IMAGE_ROOT="${3:?image root is required}"
OUTPUT="${4:-runs}"

export PYTHONPATH="${PYTHONPATH:-}:src"
python -m pasiformer.cli.train \
  --experiment "${CONFIG}" \
  --cohort "${COHORT}" \
  --image-root "${IMAGE_ROOT}" \
  --output "${OUTPUT}"
