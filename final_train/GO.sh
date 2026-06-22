#!/usr/bin/env bash
# ============================================================================
#  THE ONLY SETUP SCRIPT.  Run ONCE on the aggregator, inside the folder that
#  holds train_student.py / run_all.sh:   bash GO.sh
#
#  It auto-detects python + data + test + HF cache, verifies they are real,
#  checks which backbones actually load, and builds the round-0 manifest.
#  It NEVER loops: on any problem it prints ONE exact reason and exits so you
#  can report it to the user instead of burning money debugging.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")"

for f in train_student.py build_teacher.py run_all.sh data.py features.py detect_paths.sh; do
  [ -f "$f" ] || { echo "[GO] FATAL: missing $f here ($(pwd)). Put GO.sh in the friend_script folder with the others."; exit 1; }
done

. ./detect_paths.sh
echo "[GO] PY        = $PY"
echo "[GO] DATA_DIR  = ${DATA_DIR:-<NOT FOUND>}"
echo "[GO] TEST_DIR  = ${TEST_DIR:-<NOT FOUND>}"
echo "[GO] HF_HOME   = ${HF_HOME:-<unset>}"

# ---- verify data ----
[ -n "${DATA_DIR:-}" ] && [ -d "$DATA_DIR/Class_0" ] || {
  echo "[GO] FATAL: train data not found (need a dir with Class_0..Class_4/*.png)."
  echo "            Set it and retry:  DATA_DIR=/abs/path bash GO.sh   then report to user."; exit 2; }
ntrain=$(find "$DATA_DIR"/Class_* -name '*.png' 2>/dev/null | wc -l)
[ "$ntrain" -ge 200 ] || { echo "[GO] FATAL: only $ntrain train imgs in $DATA_DIR (expect ~250). Wrong DATA_DIR."; exit 2; }

[ -n "${TEST_DIR:-}" ] || { echo "[GO] FATAL: test_shuffled not found (test_*.png). Set TEST_DIR=/abs/path and retry."; exit 2; }
ntest=$(ls "$TEST_DIR"/*.png 2>/dev/null | wc -l)
echo "[GO] data OK: $ntrain train imgs, $ntest test imgs"

# ---- persist config for the other scripts (run_shard sources this) ----
cat > paths.env <<EOF
export PY="$PY"
export DATA_DIR="$DATA_DIR"
export TEST_DIR="$TEST_DIR"
export HF_HOME="${HF_HOME:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
EOF
echo "[GO] wrote paths.env"

# ---- which backbones actually load OFFLINE (ONE attempt each; failures dropped) ----
echo "[GO] backbone smoke test:"
OK_BB=()
for bb in vitb14 vits14 plip conch biomedclip; do
  if "$PY" -c "import features; features.load_backbone('$bb','cpu',224)" >/dev/null 2>&1; then
    echo "      $bb   OK"; OK_BB+=("$bb")
  else
    echo "      $bb   FAIL -> dropped"
  fi
done
if [ "${#OK_BB[@]}" -lt 2 ]; then
  echo "[GO] FATAL: fewer than 2 backbones load. HF cache/offline problem."
  echo "            STOP and report to user (do NOT keep debugging)."; exit 3
fi
echo "[GO] usable teacher backbones: ${OK_BB[*]}   (anchor = vitb14 if present)"

# ---- build round-0 manifest from the 250 labels ----
"$PY" - "$DATA_DIR" <<'PY'
import sys, csv
from data import list_train_samples
paths, labels = list_train_samples(sys.argv[1])
with open("train_manifest_r0.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["filepath", "label"] + [f"soft_{k}" for k in range(5)])
    for p, y in zip(paths, labels):
        w.writerow([str(p), int(y)] + [1.0 if k == int(y) else 0.0 for k in range(5)])
print(f"[GO] manifest: {len(paths)} rows -> train_manifest_r0.csv")
PY

echo "[GO] ===================== READY ====================="
echo "[GO] Backbones to train (edit run_shard.sh ARCHS to: ${OK_BB[*]} ):"
echo "[GO]   ${OK_BB[*]}"
echo "[GO] Then run the DISTRIBUTED round 0 from THIS aggregator:"
echo "[GO]       ./run_all.sh 0"
echo "[GO] run_all.sh fans out to all servers and HARD-FAILS if work didn't spread."
echo "[GO] After it finishes: check_oof.py on the new OOF (expect ~0.6-0.7, NOT 0.95)."
