#!/usr/bin/env bash
# iterate_round.sh — Complete pseudo-label iteration script.
# Runs the full closed loop: teachers with pseudo -> mllm_05 ensemble -> BBSE -> select_pseudo.
#
# Usage:
#   ROUND=1 PSEUDO=pseudo_round1.csv bash iterate_round.sh
#   ROUND=2 PSEUDO=pseudo_round2.csv bash iterate_round.sh
#
# Prerequisites:
#   - All 5 servers reachable via paramiko (see SERVERS list in script)
#   - ENV.sh sourced on each server
#   - pseudo_round{R}.csv exists in fake_label/
#   - mllm_07 has --pseudo-csv support
#
# Layout (5 GPUs, musk takes 2):
#   s1: vitb_f2l4  (3 seeds, serial)
#   s2: vitb_f4l6  (3 seeds, serial)
#   s3: vits_f2l4  (3 seeds, serial)
#   s4: biomedclip  (3 seeds, serial)
#   s5: musk        (3 seeds, serial, needs --image-size 384)
#
# After all training completes:
#   1. Collect all 15 OOFs to s1
#   2. Run mllm_05 ensemble
#   3. Run estimate_grade BBSE@π
#   4. Run select_pseudo --auto for next round
#   5. Report: if BBSE@π improved, proceed; if dropped, rollback.
set -uo pipefail

ROUND="${ROUND:?Set ROUND=1/2/3...}"
PSEUDO="${PSEUDO:-}"   # empty = base round; pseudo_round1.csv = round 2+

# ===== Server Config =====
declare -A S_HOSTS S_PORTS
S_HOSTS[s1]=connect.westd.seetacloud.com;  S_PORTS[s1]=31226
S_HOSTS[s2]=connect.westd.seetacloud.com;  S_PORTS[s2]=17868
S_HOSTS[s3]=connect.westd.seetacloud.com;  S_PORTS[s3]=47038
S_HOSTS[s4]=connect.westd.seetacloud.com;  S_PORTS[s4]=49300
S_HOSTS[s5]=connect.weste.seetacloud.com;  S_PORTS[s5]=34726
PW="WShFbn4HNS7E"

REMOTE_DIR="/root/autodl-tmp/ML_2_final/fake_label"
DATA_ROOT="/root/autodl-tmp/ML_2_final"
RAW="$DATA_ROOT/datasets/raw"
TST="$DATA_ROOT/datasets/test_shuffled"
ART="$DATA_ROOT/artifacts"
OOF="$ART/outputs/oof"
PY="/root/miniconda3/bin/python"
HDR="cd $REMOTE_DIR && source ENV.sh"
PSEUDO_FLAG="${PSEUDO:+--pseudo-csv $PSEUDO}"

# ===== Job Definitions =====
# Each server runs its jobs serially
# Format: "server: command"
jobs=(
  # s1: T1 vitb_f2l4 (3 seeds)
  "s1:$PY experiments/mllm_07_encoder_finetune.py --encoder dinov2_vitb14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir $TST --seed 0 --run-name vitb_f2l4_s0_r${ROUND} $PSEUDO_FLAG"
  "s1:$PY experiments/mllm_07_encoder_finetune.py --encoder dinov2_vitb14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir $TST --seed 1 --run-name vitb_f2l4_s1_r${ROUND} $PSEUDO_FLAG"
  "s1:$PY experiments/mllm_07_encoder_finetune.py --encoder dinov2_vitb14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir $TST --seed 2 --run-name vitb_f2l4_s2_r${ROUND} $PSEUDO_FLAG"
  # s2: T2 vitb_f4l6 (3 seeds)
  "s2:$PY experiments/mllm_07_encoder_finetune.py --encoder dinov2_vitb14_reg --first-blocks 4 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir $TST --seed 0 --run-name vitb_f4l6_s0_r${ROUND} $PSEUDO_FLAG"
  "s2:$PY experiments/mllm_07_encoder_finetune.py --encoder dinov2_vitb14_reg --first-blocks 4 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir $TST --seed 1 --run-name vitb_f4l6_s1_r${ROUND} $PSEUDO_FLAG"
  "s2:$PY experiments/mllm_07_encoder_finetune.py --encoder dinov2_vitb14_reg --first-blocks 4 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir $TST --seed 2 --run-name vitb_f4l6_s2_r${ROUND} $PSEUDO_FLAG"
  # s3: T3 vits_f2l4 (3 seeds)
  "s3:$PY experiments/mllm_07_encoder_finetune.py --encoder dinov2_vits14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir $TST --seed 0 --run-name vits_f2l4_s0_r${ROUND} $PSEUDO_FLAG"
  "s3:$PY experiments/mllm_07_encoder_finetune.py --encoder dinov2_vits14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir $TST --seed 1 --run-name vits_f2l4_s1_r${ROUND} $PSEUDO_FLAG"
  "s3:$PY experiments/mllm_07_encoder_finetune.py --encoder dinov2_vits14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir $TST --seed 2 --run-name vits_f2l4_s2_r${ROUND} $PSEUDO_FLAG"
  # s4: T4 biomedclip (3 seeds)
  "s4:$PY experiments/mllm_07_encoder_finetune.py --encoder biomedclip --first-blocks 2 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir $TST --seed 0 --run-name biomedclip_s0_r${ROUND} $PSEUDO_FLAG"
  "s4:$PY experiments/mllm_07_encoder_finetune.py --encoder biomedclip --first-blocks 2 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir $TST --seed 1 --run-name biomedclip_s1_r${ROUND} $PSEUDO_FLAG"
  "s4:$PY experiments/mllm_07_encoder_finetune.py --encoder biomedclip --first-blocks 2 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir $TST --seed 2 --run-name biomedclip_s2_r${ROUND} $PSEUDO_FLAG"
  # s5: T5 musk (3 seeds, --image-size 384)
  "s5:$PY experiments/mllm_07_encoder_finetune.py --encoder musk --first-blocks 2 --last-blocks 6 --unfreeze-embed --image-size 384 --epochs 30 --folds all --write-oof --test-dir $TST --seed 0 --run-name musk_s0_r${ROUND} $PSEUDO_FLAG"
  "s5:$PY experiments/mllm_07_encoder_finetune.py --encoder musk --first-blocks 2 --last-blocks 6 --unfreeze-embed --image-size 384 --epochs 30 --folds all --write-oof --test-dir $TST --seed 1 --run-name musk_s1_r${ROUND} $PSEUDO_FLAG"
  "s5:$PY experiments/mllm_07_encoder_finetune.py --encoder musk --first-blocks 2 --last-blocks 6 --unfreeze-embed --image-size 384 --epochs 30 --folds all --write-oof --test-dir $TST --seed 2 --run-name musk_s2_r${ROUND} $PSEUDO_FLAG"
)

echo "[iterate] Round $ROUND, PSEUDO=${PSEUDO:-none}, ${#jobs[@]} jobs over 5 servers"
echo "[iterate] PSEUDO_FLAG=$PSEUDO_FLAG"

# ===== Build per-server job files =====
declare -A SERVER_JOBS
for j in "${jobs[@]}"; do
  srv="${j%%:*}"
  cmd="${j#*:}"
  SERVER_JOBS[$srv]="${SERVER_JOBS[$srv]:-}
$cmd"
done

for srv in s1 s2 s3 s4 s5; do
  jobfile="/tmp/iterate_r${ROUND}_${srv}.sh"
  {
    echo "#!/bin/bash"
    echo "$HDR"
    echo "set -e"
    echo "echo '[${srv}] Starting round $ROUND training...'"
    echo "${SERVER_JOBS[$srv]:-echo 'No jobs for $srv'}"
    echo "echo '[${srv}] All round $ROUND jobs completed!'"
  } > "$jobfile"
  nj=$(grep -c "mllm_07" "$jobfile" 2>/dev/null || echo 0)
  echo "  $srv: $nj jobs -> $jobfile"
done

# ===== Dispatch (from Windows via paramiko) =====
# This script is meant to be driven by the Windows-side Python orchestrator.
# See: iterate_dispatch.py (which reads this script's job files and dispatches)
echo ""
echo "[iterate] Job files written. Now run:"
echo "  python iterate_dispatch.py --round $ROUND"
echo ""
echo "[iterate] After training, run post-processing on s1:"
echo "  1. Collect OOFs: rsync from all servers to s1"
echo "  2. mllm_05_ensemble: $PY experiments/mllm_05_ensemble.py --weight f1 --greedy --submit submissions/teacher_r${ROUND}.csv"
echo "  3. estimate_grade:  $PY estimate_grade.py --oof \$OOF/ensemble.npz --prior 0.40 0.09 0.15 0.19 0.18"
echo "  4. select_pseudo:   $PY select_pseudo.py --oof_dir \$OOF --round \$((ROUND+1)) --auto --target_purity 0.97 --min_agree 5 --per_class 300"
echo ""
echo "IRON LAW: Only look at BBSE@π (given π [0.40,0.09,0.15,0.19,0.18])."
echo "  ↑ → proceed to next round (slightly loosen thresholds for non-rare classes)."
echo "  ↓ → ROLLBACK this round, tighten thresholds, re-select pseudo."
