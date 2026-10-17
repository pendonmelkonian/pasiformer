#!/usr/bin/env bash
set -euo pipefail

COHORT="${1:?cohort table is required}"
OUTPUT="${2:-runs/cohort_summary.json}"

export PYTHONPATH="${PYTHONPATH:-}:src"
python -m pasiformer.cli.cohort --cohort "${COHORT}" --output "${OUTPUT}"
