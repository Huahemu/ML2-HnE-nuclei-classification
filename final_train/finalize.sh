#!/usr/bin/env bash
# FINAL student: distill ONE compliant model on the final manifest (multi-seed),
# trimmed-OOF soup (single weight set), single-model NO-TTA submission + prior-shift->pi.
# Usage:  ./finalize.sh <final_round>
set -euo pipefail
R="${1:?final round}"
MAN="train_plus_pseudo_R${R}.csv"
PRIOR=(0.40 0.09 0.15 0.19 0.18)
TEST_DIR="../datasets/test_shuffled"; TRAIN_DIR="../dev_few_shot"

# 1) multi-seed students distilled from the teacher soft labels in MAN; produce per-seed OOF for honest soup selection
OOF_F1=()
for seed in 0 1 2 3 4; do
  python train_student.py --manifest "$MAN" --backbone vitb14 --seed "$seed" \
        --fold "$seed" --distill_T 2.0 --tag final_s${seed}      # --fold seed -> a clean OOF per seed
  f1=$(python - <<PY
import numpy as np; from estimate_grade import hard_confusion, macro_f1_at_prior
d=np.load("ckpt_final_s${seed}/oof_probs.npz"); pi=np.array([${PRIOR[0]},${PRIOR[1]},${PRIOR[2]},${PRIOR[3]},${PRIOR[4]}]); pi/=pi.sum()
print("%.4f"%macro_f1_at_prior(hard_confusion(d["oof_probs"],d["labels"],5),pi)[0])
PY
)
  OOF_F1+=("$f1"); echo "seed $seed BBSE@pi=$f1"
done

# 2) honest trimmed-OOF soup (drops collapsed seeds, no frozen_test leakage)
python soup.py --trim --ckpts ckpt_final_s*/ckpt.pt --oof_f1 "${OOF_F1[@]}" \
      --min_f1 0.60 --out final_soup.pt

# 3) single-model, NO-TTA submission with transductive Maha + prior-shift->pi
python infer_submit.py --ckpt final_soup.pt --test_dir "$TEST_DIR" --train_dir "$TRAIN_DIR" \
      --prior "${PRIOR[@]}" --head maha --out submission.csv
echo "DONE -> submission.csv  (single model, no TTA, prior-shift->pi)"
