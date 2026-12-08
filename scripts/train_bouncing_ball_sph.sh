#!/usr/bin/env bash
# Launch SPH bouncing-ball training (Hydra config: bouncing_ball_sph).
# Extra args are forwarded as Hydra overrides, e.g.:
#   ./scripts/train_bouncing_ball_sph.sh model.type=CPM-high-order
#   ./scripts/train_bouncing_ball_sph.sh model.type=CPM-pressure device=cuda:0

set -euo pipefail

PYTHON="${PYTHON:-python3}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

$PYTHON -m comp_physics.train_bouncing_ball_sph \
    "$@"
