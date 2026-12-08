#!/bin/bash
set -euo pipefail

# Run from repo root so `python -m comp_physics...` resolves.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-python3}"

# --model_type: CPM | GNS
$PYTHON -u -m comp_physics.eval_rf_batched \
    --env RigidFall \
    --stage dy \
    --eval_epoch -1 \
    --eval_iter 10000 \
    --eval_set demo \
    --sequence_length 121 \
    --n_his 2 \
    --augment_ratio 0.05 \
    --vispy 1 \
    --dataf /path/to/data/rigidFall/ \
    --outf /path/to/comp_physics/out/rf/ \
    --evalf /path/to/comp_physics/out/rf_eval/ \
    --model_type CPM \
    --n_rollout 500 \
    --eval-inference-batch-size 8 \
    --energy_eval 1 \
    --modelf /path/to/weights/net_comp-ebm-sgnn_best.pth
