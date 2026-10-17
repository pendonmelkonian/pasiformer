#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/experiment/main.yaml}"
COHORT="${2:?cohort table is required}"
IMAGE_ROOT="${3:?image root is required}"
CHECKPOINT="${4:?checkpoint path is required}"
OUTPUT="${5:-runs/eval}"

export PYTHONPATH="${PYTHONPATH:-}:src"
python -m pasiformer.cli.evaluate \
  --experiment "${CONFIG}" \
  --cohort "${COHORT}" \
  --image-root "${IMAGE_ROOT}" \
  --checkpoint "${CHECKPOINT}" \
  --split test \
  --output "${OUTPUT}"
