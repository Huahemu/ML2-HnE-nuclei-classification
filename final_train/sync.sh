#!/usr/bin/env bash
# Aggregator-side sync. Only small files move (npz/csv/json); checkpoints stay on servers.
# Usage:  ./sync.sh pull <R>   (after shards DONE)   |   ./sync.sh push <R>   (start next round)
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:?pull|push}"; R="${2:?round}"
SERVERS=(ml_s1 ml_s2 ml_s3 ml_s4 ml_s5 ml_s6)
REMOTE_DIR="/root/autodl-tmp/ML_2_final/friend_script_v3"

if [ "$MODE" = pull ]; then
  mkdir -p "$REMOTE_DIR/pull"
  for s in "${SERVERS[@]}"; do
    echo "  pulling from $s ..."
    # Pull job directories (each containing oof_probs.npz, test_probs.npz, etc.)
    rsync -az --prune-empty-dirs \
      --include='*/' \
      --include='*.npz' --include='metrics.json' --include='DONE' --include='train.log' \
      --exclude='*' \
      "$s:$REMOTE_DIR/results/iter${R}_*/" "$REMOTE_DIR/pull/$s/" || echo "warn: $s unreachable"
  done
  echo "pulled round $R results -> $REMOTE_DIR/pull/"
elif [ "$MODE" = push ]; then
  for s in "${SERVERS[@]}"; do
    rsync -az "$REMOTE_DIR/rounds/r$((R+1))/" "$s:$REMOTE_DIR/rounds/r$((R+1))/" || echo "warn: $s unreachable"
    scp "$REMOTE_DIR/round_state.json" "$s:$REMOTE_DIR/round_state.json" || true
  done
  echo "pushed round $((R+1)) manifest + state to all servers"
else
  echo "usage: sync.sh pull|push <R>"; exit 1
fi
