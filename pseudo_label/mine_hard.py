"""Mine LEARNABLE hard counter-examples from ALL OOF ensemble (R0-R3).

Selection criterion: for each labeled image, count how many OOFs predict
the TRUE label correctly. Select images where:
    min_agree <= correct_count <= max_agree
    (equivalently: error_count in [n - max_agree, n - min_agree])

With n=50 OOFs, default min_agree=6, max_agree=15:
  error_count in [35, 44]  →  6~15 OOFs get it right (learnable hard zone)

Logic:
  - correct_count < min_agree (e.g. <6): too hard / intrinsic noise → EXCLUDE
  - correct_count > max_agree (e.g. >15): too easy, most models already right → EXCLUDE
  - min_agree <= correct_count <= max_agree: sweet spot, models mostly wrong
    but enough signal to learn → INCLUDE for targeted training

Only images whose TRUE label belongs to --focus classes (default C2/C3/C4)
are included, since those are the rare/hard classes that need targeted help.

These go into --focus-csv for mllm_07, which oversamples them in TRAIN folds
(never val/OOF) with --focus-weight copies each.

Usage:
    python mine_hard.py --oof_dir artifacts/outputs/oof \
        --focus 2 3 4 --min_agree 6 --max_agree 15 --out hard.csv
"""
from __future__ import annotations
import argparse, csv, glob, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof_dir", required=True,
                    help="directory containing .npz OOF files from all rounds")
    ap.add_argument("--focus", type=int, nargs="+", default=[2, 3, 4],
                    help="focus class TRUE labels to mine hard examples for")
    ap.add_argument("--min_agree", type=int, default=6,
                    help="min number of OOFs that predict correctly (lower bound). "
                         "Images with fewer correct predictions are 'intrinsic noise'. "
                         "With n=50 OOFs: max error_count = n - min_agree = 44")
    ap.add_argument("--max_agree", type=int, default=15,
                    help="max number of OOFs that predict correctly (upper bound). "
                         "Images with more correct predictions are 'too easy'. "
                         "With n=50 OOFs: min error_count = n - max_agree = 35")
    ap.add_argument("--out", default="hard.csv")
    args = ap.parse_args()

    # Load ALL OOF files (R0-R3, all seeds)
    per_image_preds = {}  # filename -> list of predicted labels across all OOFs
    labels_map = {}       # filename -> true label

    oof_files = sorted(glob.glob(os.path.join(args.oof_dir, "*.npz")))
    valid_count = 0
    for f in oof_files:
        if "_partial" in os.path.basename(f):
            continue
        d = np.load(f, allow_pickle=True)
        if "oof_probs" not in d.files or "filenames" not in d.files or "labels" not in d.files:
            continue
        preds = d["oof_probs"].argmax(1)
        fns = [str(x) for x in d["filenames"]]
        lbs = d["labels"]

        for i, fn in enumerate(fns):
            if fn not in per_image_preds:
                per_image_preds[fn] = []
                labels_map[fn] = int(lbs[i])
            per_image_preds[fn].append(int(preds[i]))
        valid_count += 1

    if valid_count == 0:
        raise SystemExit("No valid OOF files found")

    n_oofs = valid_count
    print(f"[mine_hard] Loaded {n_oofs} OOF files, {len(per_image_preds)} labeled images")

    # For each image, count how many OOFs predict the true label correctly
    chosen = []
    for fn, pred_list in per_image_preds.items():
        true_label = labels_map[fn]
        correct_count = sum(1 for p in pred_list if p == true_label)

        # Must be in the learnable zone
        if correct_count < args.min_agree or correct_count > args.max_agree:
            continue

        # Must be a focus class (true label is in focus list)
        if true_label not in args.focus:
            continue

        # Compute ensemble prediction for reference
        from collections import Counter
        pred_counter = Counter(pred_list)
        ensemble_pred = pred_counter.most_common(1)[0][0]
        error_count = n_oofs - correct_count

        chosen.append({
            "filename": fn,
            "true_label": true_label,
            "pred_label": ensemble_pred,
            "correct_count": correct_count,
            "error_count": error_count,
            "conf": correct_count / n_oofs,  # fraction of OOFs that got it right
        })

    # Sort by correct_count (lowest = hardest learnable first)
    chosen.sort(key=lambda x: x["correct_count"])

    # Stats
    print(f"  Selection: correct_count in [{args.min_agree}, {args.max_agree}] "
          f"(error_count in [{n_oofs - args.max_agree}, {n_oofs - args.min_agree}]) "
          f"out of {n_oofs} OOFs")
    print(f"  Focus classes: {args.focus}")
    print(f"  Found {len(chosen)} learnable hard examples")
    for c in args.focus:
        n_c = sum(1 for x in chosen if x["true_label"] == c)
        print(f"    true class {c}: {n_c} hard examples")

    # Distribution by correct_count
    from collections import Counter as C2
    cc_dist = C2(x["correct_count"] for x in chosen)
    print(f"  Distribution by correct_count: {dict(sorted(cc_dist.items()))}")

    # Write output
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "label", "correct_count", "error_count", "conf"])
        for item in chosen:
            w.writerow([item["filename"], item["true_label"],
                        item["correct_count"], item["error_count"],
                        f"{item['conf']:.4f}"])
    print(f"[ok] wrote {args.out} ({len(chosen)} rows)")
    print(f"  -> use with: mllm_07 --focus-csv {args.out} --focus-weight 3")


if __name__ == "__main__":
    main()
