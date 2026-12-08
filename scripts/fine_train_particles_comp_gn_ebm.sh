#!/bin/bash
set -euo pipefail

# Run from repo root so `python -m comp_physics...` resolves.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-python3}"

$PYTHON -u -m comp_physics.fine_train_particles_gnn \
    --env BoxBath \
    --gen_data 0 \
    --gen_stat 0 \
    --preload_data 1 \
    --dataf /path/to/data/rigidFall/data \
    --outf /path/to/comp_physics/out/files \
    --chk /path/to/weights/net_dpi-gnn-ebm-comp_5_False_best.pth \
    --model_type dpi-comp+gn-ebm \
    --timestep_predict 5 \
    --num_message_passing_steps 10 \
    --batch_size 2 \
    --train_valid_ratio 0.9 \
    --lr 0.0001 \
    --num_workers 10 \
    --contrastive False \
    --freeze_dpi 1
