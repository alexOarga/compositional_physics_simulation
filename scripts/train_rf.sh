#!/bin/bash
set -euo pipefail

# Run from repo root so `python -m comp_physics...` resolves.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-python3}"

# --dataf expects the parent dir; config appends `data_RigidFall`.
# --model_type: CPM | GNS
$PYTHON -u -m comp_physics.train_rf \
    --env RigidFall \
    --stage dy \
    --gen_data 0 \
    --gen_stat 0 \
    --gen_vision 0 \
    --num_workers 10 \
    --resume 0 \
    --resume_epoch 0 \
    --resume_iter 0 \
    --lr 1e-4 \
    --optimizer Adam \
    --batch_size 4 \
    --n_his 2 \
    --sequence_length 3 \
    --augment_ratio 0.05 \
    --verbose_data 0 \
    --verbose_model 0 \
    --log_per_iter 1000 \
    --ckp_per_iter 10000 \
    --eval 0 \
    --model_type CPM \
    --dataf /path/to/data/rigidFall/ \
    --outf /path/to/comp_physics/out/rf/ \
    --n_rollout 200 \
    --contrastive 1 \
    --contrastive_weight 1.0 \
    --contrastive_samples random
