#!/bin/bash
set -euo pipefail

# Run from repo root so `python -m comp_physics...` resolves.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-python3}"

$PYTHON -u -m comp_physics.eval_particles \
    --env BoxBath12x12 \
    --epoch 0 \
    --iter 0 \
    --dataf /path/to/data/rigidFall/data \
    --outf /path/to/output/ \
    --evalf eval_particles \
    --model_type dpi
