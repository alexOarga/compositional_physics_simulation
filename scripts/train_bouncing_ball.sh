#!/usr/bin/env bash
# Launch plain bouncing-ball training (Hydra config: bouncing_ball).
# Extra args are forwarded as Hydra overrides, e.g.:
#   ./scripts/train_bouncing_ball.sh model.type=CPM
#   ./scripts/train_bouncing_ball.sh model.type=GNS-EBM device=cuda:0

set -euo pipefail

PYTHON="${PYTHON:-python3}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

$PYTHON -m comp_physics.train_bouncing_ball \
    "$@"
