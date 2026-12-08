#!/usr/bin/env bash
# Batched SPH bouncing-ball evaluation (Hydra config: bouncing_ball_sph_eval).
# Extra args are forwarded as Hydra overrides, e.g.:
#   ./scripts/eval_bouncing_ball_sph_batched.sh pk_path=comp_physics/pk/bouncing_sph__diffusion_CPM-pressure_sum.pk
#   ./scripts/eval_bouncing_ball_sph_batched.sh eval_batch_size=4 device=mps

set -euo pipefail

PYTHON="${PYTHON:-python3}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

$PYTHON -m comp_physics.eval_bouncing_ball_sph_batched "$@"
