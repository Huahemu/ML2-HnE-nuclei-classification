#!/usr/bin/env bash
# TEACHER = existing technical paths (mllm_07 / mllm_09 configs) x seeds, sharded
# over the 6 servers, OOF+test_probs collected, then the EXISTING mllm_05_ensemble
# combines them -> 61k submission. NO new training/inference code is used.
# Run ONCE on the aggregator, FROM fake_label/ .
set -uo pipefail

# ===== EDIT FOR YOUR CLUSTER =====
SERVERS=(ml_s1 ml_s2 ml_s3 ml_s4 ml_s5 ml_s6)
REMOTE_DIR=/root/autodl-tmp/ML_2_final/fake_label   # where THIS code lives on each server
DATA_ROOT=/root/autodl-tmp/ML_2_final               # where datasets/ artifacts/ models/ live
PY=/root/miniconda3/bin/python
# =================================
N=${#SERVERS[@]}
RAW="$DATA_ROOT/datasets/raw"; TST="$DATA_ROOT/datasets/test_shuffled"
ART="$DATA_ROOT/artifacts"; OOF="$ART/outputs/oof"
HDR="cd '$REMOTE_DIR' && export ML2_DATA_RAW='$RAW' ML2_TEST_DIR='$TST' ML2_ARTIFACTS='$ART' ML2_MODELS='$DATA_ROOT/models' HF_HOME='$DATA_ROOT/models' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
# round 1: leave PSEUDO unset. round 2+: PSEUDO=pseudo_round1.csv bash run_teachers.sh
# (pseudo imgs go into TRAIN folds only; OOF/val stay the clean 250). It is scp'd to every server below.
M07="$PY experiments/mllm_07_encoder_finetune.py ${PSEUDO:+--pseudo-csv $PSEUDO}"

# ---- teacher job list (existing scripts; --tta --folds all newly allowed) ----
# FAST=1 -> only the 4 fast strong backbones (skip slow musk/UNI/Qwen) for ~40-min rounds.
# SEEDS="0 1" -> fewer seeds. Slow paths keep their cached OOF in the ensemble between fast rounds.
JOBS=()
for S in ${SEEDS:-0 1 2}; do
  JOBS+=("$M07 --encoder dinov2_vitb14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --tta --write-oof --test-dir '$TST' --seed $S --run-name vitb_f2l4_s$S")
  JOBS+=("$M07 --encoder dinov2_vitb14_reg --first-blocks 4 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --tta --write-oof --test-dir '$TST' --seed $S --run-name vitb_f4l6_s$S")
  JOBS+=("$M07 --encoder dinov2_vits14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --tta --write-oof --test-dir '$TST' --seed $S --run-name vits_f2l4_s$S")
  JOBS+=("$M07 --encoder biomedclip --first-blocks 2 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --tta --write-oof --test-dir '$TST' --seed $S --run-name biomedclip_s$S")
  if [ -z "${FAST:-}" ]; then    # SLOW diversity paths — skipped in FAST iteration rounds
    JOBS+=("$M07 --encoder musk --first-blocks 2 --last-blocks 6 --unfreeze-embed --image-size 384 --epochs 30 --folds all --tta --write-oof --test-dir '$TST' --seed $S --run-name musk_s$S")
    # UNI (pathology DINOv2 ViT-L/16): LoRA-regularized + light block-unfreeze (ViT-L overfits if heavy)
    JOBS+=("$M07 --encoder uni --first-blocks 2 --last-blocks 4 --unfreeze-embed --lora-r 8 --lora-alpha 16 --epochs 30 --folds all --tta --write-oof --test-dir '$TST' --seed $S --run-name uni_f2l4_lora8_s$S")
    # Qwen3-VL-8B vision tower: last-8 blocks + embed (the 0.674 fold0 config); micro-bs for memory
    JOBS+=("$M07 --encoder qwen3_vl_8b --first-blocks 0 --last-blocks 8 --unfreeze-embed --vlm-micro-bs 2 --epochs 20 --folds all --tta --write-oof --test-dir '$TST' --seed $S --run-name qwen3vl_l8_s$S")
  fi
done
JOBS+=("$PY experiments/mllm_09_frozen_heads.py --encoder dinov2_vitb14_reg --write-oof --test-dir '$TST'")

# ---- shard round-robin into one job file per server ----
for i in $(seq 0 $((N-1))); do printf '%s\n' "$HDR" "set -e" > "/tmp/jobs_$i.sh"; done
ji=0
for cmd in "${JOBS[@]}"; do echo "$cmd" >> "/tmp/jobs_$(( ji % N )).sh"; ji=$((ji+1)); done
echo "[teachers] ${#JOBS[@]} jobs over $N servers (~$(( (${#JOBS[@]}+N-1)/N ))/server)"

# ---- dispatch in parallel ----
pids=()
for i in "${!SERVERS[@]}"; do
  scp "/tmp/jobs_$i.sh" "${SERVERS[$i]}:/tmp/jobs.sh" >/dev/null 2>&1 || { echo "FATAL: scp to ${SERVERS[$i]} failed (ssh not set up). STOP, report to user."; exit 3; }
  [ -n "${PSEUDO:-}" ] && scp "$PSEUDO" "${SERVERS[$i]}:$REMOTE_DIR/$PSEUDO" >/dev/null 2>&1   # round 2+: ship pseudo set
  ssh "${SERVERS[$i]}" "bash /tmp/jobs.sh" > "logs_teacher_s$i.log" 2>&1 &
  pids+=($!); echo "  -> ${SERVERS[$i]} : $(grep -c experiments "/tmp/jobs_$i.sh") jobs"
done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" -eq 0 ] || echo "[teachers] WARNING: a server returned nonzero (see logs_teacher_s*.log)"

# ---- collect all OOF records to the aggregator's shared artifacts ----
mkdir -p "$OOF"
for s in "${SERVERS[@]}"; do
  rsync -az "$s:$OOF/" "$OOF/" 2>/dev/null || echo "warn: pull $s"
done
ngot=$(ls "$OOF"/*.npz 2>/dev/null | wc -l)
echo "[teachers] collected $ngot OOF records in $OOF"
[ "$ngot" -ge 2 ] || { echo "FATAL: <2 OOF collected -> teacher impossible. Check logs_teacher_s*.log."; exit 4; }

# ---- combine into the TEACHER + write the 61k submission (EXISTING script) ----
export ML2_DATA_RAW="$RAW" ML2_TEST_DIR="$TST" ML2_ARTIFACTS="$ART" ML2_MODELS="$DATA_ROOT/models"
$PY experiments/mllm_05_ensemble.py --weight f1 --greedy --submit submissions/teacher.csv
echo "[teachers] DONE. Teacher = mllm_05 ensemble. 61k submission -> submissions/teacher.csv"
echo "[teachers] honest check: $PY estimate_grade.py --oof $OOF/finetune_vitb_f2l4_s0.npz --prior 0.40 0.09 0.15 0.19 0.18"
