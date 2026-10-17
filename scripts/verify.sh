#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:src"
python -m pasiformer.cli.verify --root "$(pwd)" "$@"
