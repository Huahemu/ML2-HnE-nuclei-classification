#!/usr/bin/env bash
# ============================================================================
#  THE ONLY WAY TO RUN A ROUND.  Run this ONCE on the aggregator per round.
#  It fans out to ALL 6 servers IN PARALLEL, runs each server's shard, waits,
#  pulls results, aggregates. You must NEVER run train/infer on a single GPU —
#  this script makes distribution automatic and self-checks that it happened.
#
#  Usage:   ./run_all.sh <round>            e.g.  ./run_all.sh 0
#  Config:  edit SERVERS / REMOTE_DIR below (or export them) to your real hosts.
# ============================================================================
set -uo pipefail
R="${1:?usage: run_all.sh <round>}"
cd "$(dirname "$0")"

SERVERS=(${SERVERS_OVERRIDE:-ml_s1 ml_s2 ml_s3 ml_s4 ml_s5 ml_s6})
N=${#SERVERS[@]}
REMOTE_DIR="${REMOTE_DIR:-/root/autodl-tmp/ML_2_final/friend_script_v3}"
PER_CLASS="${PER_CLASS:-1500}"; MIN_CONF="${MIN_CONF:-0.95}"

if [ "$N" -lt 2 ]; then
  echo "FATAL: only $N server(s) configured. Single-GPU runs are FORBIDDEN."
  echo "Set SERVERS=(host0 host1 ... host5) and re-run. Ask the user if ssh is not set up."
  exit 2
fi

# Load paths (PY, DATA_DIR, etc.) written by GO.sh
if [ -f paths.env ]; then . ./paths.env; else . ./detect_paths.sh; fi
: "${PY:=/root/miniconda3/bin/python}"

MANIFEST="${MANIFEST:-train_manifest_r${R}.csv}"
[ -f "$MANIFEST" ] || MANIFEST="train_manifest_r0.csv"

# ---- SYNC essential files to all servers BEFORE dispatching ----
echo "[run_all] syncing code + manifest to $N servers ..."
for s in "${SERVERS[@]}"; do
  ssh "$s" "mkdir -p '$REMOTE_DIR'" || { echo "WARN: $s unreachable for mkdir"; continue; }
  # Push all .py/.sh files and manifest + paths.env
  for f in *.py *.sh paths.env "$MANIFEST"; do
    [ -f "$f" ] || continue
    scp -q "$f" "$s:$REMOTE_DIR/" || echo "WARN: failed to push $f to $s"
  done
  # Ensure .sh files are executable on remote
  ssh "$s" "chmod +x '$REMOTE_DIR'/*.sh" || true
done
echo "[run_all] sync done"

echo "[run_all] round $R -> launching $N servers IN PARALLEL"
pids=()
for i in "${!SERVERS[@]}"; do
  s="${SERVERS[$i]}"
  ssh "$s" "cd '$REMOTE_DIR' && SELF_ID=$i N=$N MANIFEST='$MANIFEST' bash run_shard.sh $R > shard_r${R}.log 2>&1" &
  pids+=($!); echo "  -> $s  (SELF_ID=$i)  launched"
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" -eq 0 ] || echo "[run_all] WARNING: a server returned non-zero; inspect shard_r${R}.log on each host"

echo "[run_all] pulling results from all servers ..."
./sync.sh pull "$R"

# ---- HARD SELF-CHECK: did the work actually spread across servers? ----
# Results are in pull/$server/iter${R}_$arch_${seed}_fold${F}/  (directories)
got=$(ls -d "$REMOTE_DIR"/pull/*/iter${R}_*/ 2>/dev/null | sed "s#$REMOTE_DIR/pull/\([^/]*\)/.*#\1#" | sort -u | wc -l)
jobs=$(ls -d "$REMOTE_DIR"/pull/*/iter${R}_*/ 2>/dev/null | wc -l)
echo "[run_all] round $R: $jobs job-dirs from $got distinct servers (expected $N)."
if [ "$got" -le 1 ]; then
  echo "============================================================"
  echo " SCHEDULING FAILED: results came from <=1 server."
  echo " You are running single-GPU. STOP. Fix ssh/SERVERS/REMOTE_DIR,"
  echo " or report to the user. DO NOT proceed single-GPU."
  echo "============================================================"
  exit 3
fi

echo "[run_all] aggregating round $R ..."
# NOTE: glob pattern matches pull/$server/iter${R}_*/test_probs.npz (inside job dirs)
"$PY" aggregate_round.py --round "$R" \
  --members "$REMOTE_DIR"/pull/*/iter${R}_*/test_probs.npz \
  --oofs    "$REMOTE_DIR"/pull/*/iter${R}_*/oof_probs.npz \
  --prior 0.40 0.09 0.15 0.19 0.18 --per_class "$PER_CLASS" --min_conf "$MIN_CONF"

echo "[run_all] round $R DONE. Read round_state.json + PROGRESS_LOG.md."
if grep -q '"stop": *true' round_state.json 2>/dev/null; then
  echo "[run_all] STOP=true -> run:  ./finalize.sh $R"
else
  echo "[run_all] STOP=false -> push next manifest then next round:"
  echo "          ./sync.sh push $R  &&  ./run_all.sh $((R+1))"
fi
