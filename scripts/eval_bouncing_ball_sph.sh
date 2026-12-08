#!/usr/bin/env bash
# Launch SPH bouncing-ball evaluation (Hydra config: bouncing_ball_sph_eval).
# Extra args are forwarded as Hydra overrides, e.g.:
#   ./scripts/eval_bouncing_ball_sph.sh pk_path=comp_physics/pk/bouncing_sph__diffusion_CPM-pressure_sum.pk
#   ./scripts/eval_bouncing_ball_sph.sh model.type=CPM-high-order device=mps

set -euo pipefail

PYTHON="${PYTHON:-python3}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

$PYTHON -m comp_physics.eval_bouncing_ball_sph "$@"
