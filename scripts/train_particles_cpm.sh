#!/bin/bash
set -euo pipefail

# Run from repo root so `python -m comp_physics...` resolves.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-python3}"

$PYTHON -u -m comp_physics.train_particles_cpm \
    --env BoxBath \
    --gen_data 0 \
    --gen_stat 0 \
    --preload_data 1 \
    --dataf /path/to/data/rigidFall/data \
    --outf /path/to/comp_physics/out/files \
    --model_type dpi-gnn-ebm-comp \
    --timestep_predict 5 \
    --batch_size 2 \
    --train_valid_ratio 0.9 \
    --lr 0.0001 \
    --num_workers 10 \
    --contrastive False
