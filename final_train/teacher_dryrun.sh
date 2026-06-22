#!/usr/bin/env bash
# STEP 0 (almost free): build the MAXIMAL teacher from EXISTING checkpoints (no
# retraining) and measure its BBSE@pi on the 61k = the real ceiling + a free first
# pseudo-label batch. This replaces the misleading "soup 0.8591 on frozen_test"
# with the number that actually matters for the teacher.
#
# Usage:  ./teacher_dryrun.sh <ckpt1.pt> <ckpt2.pt> ...
#   each <ckpt>.pt must have a sibling OOF at  $(dirname ckpt)/oof_probs.npz
set -euo pipefail
PRIOR=(0.40 0.09 0.15 0.19 0.18); TEST_DIR="../datasets/test_shuffled"
PROBS=(); OOFS=(); i=0
for ck in "$@"; do
  tag="dry_m${i}"
  echo ">>> member $i: $ck"
  python infer_probs_tta.py --ckpt "$ck" --test_dir "$TEST_DIR" --tag "$tag" \
        --views 8 --resolutions 224 252 280          # multi-res x TTA (unrestricted)
  oof="$(dirname "$ck")/oof_probs.npz"
  [ -f "$oof" ] || { echo "MISSING $oof (need each ckpt's 5-fold OOF for weighting)"; exit 1; }
  PROBS+=("${tag}_testprobs.npz"); OOFS+=("$oof"); i=$((i+1))
done
# weighted ensemble (by BBSE@pi OOF) + drop weak members; prints teacher BBSE@pi
python build_teacher.py --probs "${PROBS[@]}" --oofs "${OOFS[@]}" \
      --prior "${PRIOR[@]}" --drop_below 0.05 --out teacher_dry.npz
echo
echo "=> teacher_dry.npz ready. Read the printed lines:"
echo "   'ensemble BBSE@pi' = the REAL teacher ceiling (the student target);"
echo "   gain over single-best BBSE@pi = the decorrelation payoff (small if all ViT-B)."
echo "   If gain ~0, your zoo is too correlated -> train BiomedCLIP/ViT-S/ConvNeXt next."
