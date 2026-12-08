#!/bin/bash
set -euo pipefail

# Run from repo root so `python -m comp_physics...` resolves.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-python3}"

$PYTHON -u -m comp_physics.eval_particles_gnn \
    --env BoxBath \
    --dataf /path/to/data/rigidFall/data \
    --outf /path/to/comp_physics/out/ \
    --evalf eval_particles_comp_gn_ebm \
    --modelf /path/to/weights/net_dpi-comp+gn-ebm_5_False_10_freeze0_best.pth \
    --model_type dpi-comp+gn-ebm \
    --timestep_predict 5 \
    --num_message_passing_steps 10 \
    --steps 5 \
    --gate_rigid_contact 0 \
    --contrastive False \
    --export_sim 1 \
    --plot_vispy 1
