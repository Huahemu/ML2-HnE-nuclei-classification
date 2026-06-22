#!/usr/bin/env bash
# Per-server shard driver (run on EACH server, dispatched by run_all.sh).
# Trains + TTA-infers its hash-assigned (arch x seed x fold) jobs for round R,
# writes a DONE sentinel last (idempotent). Paths are AUTO-DETECTED (no hardcoding).
# Env: SELF_ID (0..N-1), N (#servers).  Usage:  SELF_ID=0 N=6 ./run_shard.sh 1
set -uo pipefail
cd "$(dirname "$0")"
R="${1:?usage: run_shard.sh <round>}"
SELF_ID="${SELF_ID:?set SELF_ID=0..N-1}"; N="${N:-6}"

# auto paths: prefer paths.env (written by GO.sh), else live-detect
if [ -f paths.env ]; then . ./paths.env; else . ./detect_paths.sh; fi
: "${PY:=python}"
MANIFEST="${MANIFEST:-train_manifest_r${R}.csv}"     # in this folder (built by GO.sh / pushed by sync)
[ -f "$MANIFEST" ] || MANIFEST="train_manifest_r0.csv"   # round-0 fallback
RESULTS="${RESULTS:-results}"; mkdir -p "$RESULTS"

# Teacher set — EDIT to the backbones GO.sh reported as loadable (anchor vitb14 first).
ARCHS=(${ARCHS_OVERRIDE:-vitb14 vits14 plip conch biomedclip})
SEEDS=(${SEEDS_OVERRIDE:-0 1 2}); FOLDS=(0 1 2 3 4)

echo "[shard $SELF_ID] PY=$PY TEST_DIR=$TEST_DIR MANIFEST=$MANIFEST ARCHS=${ARCHS[*]}"
for arch in "${ARCHS[@]}"; do for seed in "${SEEDS[@]}"; do for F in "${FOLDS[@]}"; do
  job="iter${R}_${arch}_${seed}_fold${F}"
  owner=$(( $(echo -n "$job" | cksum | cut -d' ' -f1) % N ))
  [ "$owner" -eq "$SELF_ID" ] || continue              # not my shard
  out="$RESULTS/$job"
  [ -f "$out/DONE" ] && { echo "skip $job (DONE)"; continue; }
  mkdir -p "$out"
  echo ">>> $job"
  "$PY" train_student.py --manifest "$MANIFEST" --backbone "$arch" \
        --fold "$F" --seed "$seed" --tag "$job" || { echo "TRAIN FAIL $job (see above)"; continue; }
  cp "ckpt_${job}/oof_probs.npz" "$out/oof_probs.npz" 2>/dev/null
  "$PY" infer_probs_tta.py --ckpt "ckpt_${job}/ckpt.pt" \
        --test_dir "$TEST_DIR" --tag "$job" --views 8 || { echo "INFER FAIL $job"; continue; }
  cp "${job}_testprobs.npz" "$out/test_probs.npz" 2>/dev/null
  printf '{"job":"%s"}\n' "$job" > "$out/metrics.json"
  touch "$out/DONE"                                     # sentinel written LAST
done; done; done
echo "[shard $SELF_ID] round $R complete"
