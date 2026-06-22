#!/usr/bin/env bash
# ROUND 0 bootstrap (run ONCE on the aggregator, from this folder).
# Builds the initial training manifest from the 250 labels, inits round_state.json,
# designates the pseudo-blind fold, and distributes to all servers. Zero-friction start.
# Edit TRAIN_DIR / SERVERS / BLIND_FOLD / DEADLINE for your setup.
set -euo pipefail
TRAIN_DIR="../dev_few_shot"
SERVERS=(s0 s1 s2 s3 s4 s5)        # ssh aliases for the 6 servers
BLIND_FOLD=4                       # this fold of the 250 NEVER touches pseudo-labels
DEADLINE="2026-06-14T06:00:00Z"
mkdir -p /agg/rounds/r0

# 1) train_manifest_r0.csv = the 250 labels as (filepath,label,soft_* one-hot)
python - <<PY
import csv
from data import list_train_samples
paths, labels = list_train_samples("${TRAIN_DIR}")
C = int(max(labels)) + 1
with open("/agg/rounds/r0/train_manifest_r0.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["filepath", "label"] + [f"soft_{k}" for k in range(C)])
    for p, y in zip(paths, labels):
        w.writerow([str(p), int(y)] + [1.0 if k == int(y) else 0.0 for k in range(C)])
print(f"[bootstrap] wrote {len(paths)} labeled rows, C={C}")
PY
sha256sum /agg/rounds/r0/train_manifest_r0.csv | cut -d' ' -f1 > /agg/rounds/r0/manifest_hash.txt

# 2) round_state.json (aggregator-owned single source of truth)
cat > /agg/round_state.json <<JSON
{"round":0,"phase":"training","blind_fold":${BLIND_FOLD},
 "pi_hat":[0.40,0.09,0.15,0.19,0.18],"pseudo_count":0,
 "macro_f1_at_pi_LCB":0.0,"stop":false,"deadline_utc":"${DEADLINE}"}
JSON
echo "# PROGRESS_LOG (one line per round; never delete)" > PROGRESS_LOG.md

# 3) distribute manifest + state to all servers (code/data already cloned)
for s in "${SERVERS[@]}"; do
  ssh "$s" "mkdir -p /data/rounds/r0 /work/results /ckpt" || echo "warn: $s unreachable"
  rsync -az /agg/rounds/r0/ "$s:/data/rounds/r0/"           || echo "warn: $s rsync manifest"
  scp /agg/round_state.json "$s:/data/round_state.json"     || echo "warn: $s scp state"
done
echo "[bootstrap] done. blind_fold=${BLIND_FOLD}."
echo "Next on EACH server:   SELF_ID=<0..5> N=6 ./run_shard.sh 0"
echo "(Or run Phase pre-0 first: ./teacher_dryrun.sh <existing ckpts...>)"
