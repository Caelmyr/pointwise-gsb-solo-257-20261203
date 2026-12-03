#!/usr/bin/env bash
# Start the SpinRaster workbench directly (no Docker runtime in this environment).
# Library persists at /workspace/.data/workbench.sqlite3; UI on loopback :20660.
set -euo pipefail
cd /workspace
export SPINRASTER_DATA="${SPINRASTER_DATA:-/workspace/.data}"
export SPINRASTER_HOST="${SPINRASTER_HOST:-127.0.0.1}"
export SPINRASTER_PORT="${SPINRASTER_PORT:-20660}"
export PYTHONPATH="/opt/pointwise-env/site-packages${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m spinraster.web
