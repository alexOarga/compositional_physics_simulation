#!/usr/bin/env bash
# Launch magnetic bouncing-ball training (Hydra config: bouncing_ball_mag).
# Extra args are forwarded as Hydra overrides, e.g.:
#   ./scripts/train_bouncing_ball_mag.sh model.type=CPM-magnetic
#   ./scripts/train_bouncing_ball_mag.sh model.type=NPE device=cuda:0

set -euo pipefail

PYTHON="${PYTHON:-python3}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

$PYTHON -m comp_physics.train_bouncing_ball_mag \
    "$@"
