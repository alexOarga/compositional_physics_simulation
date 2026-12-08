#!/usr/bin/env bash
# Launch plain bouncing-ball evaluation (Hydra config: bouncing_ball_eval).
# Extra args are forwarded as Hydra overrides, e.g.:
#   ./scripts/eval_bouncing_ball.sh pk_path=comp_physics/pk/bouncing__diffusion_CPM_sum.pk
#   ./scripts/eval_bouncing_ball.sh model.type=GNS-EBM device=mps

set -euo pipefail

PYTHON="${PYTHON:-python3}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

$PYTHON -m comp_physics.eval_bouncing_ball "$@"
