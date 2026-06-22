"""B1/B2: FROZEN pathology foundation model + transductive readout — the
LOW-VARIANCE route. No fine-tuning => deterministic features => ~zero training
variance (directly answers the "soup gain is just variance" concern).

Does TWO things in one run:
  1. 5-fold CV on the 250 labeled imgs -> writes OOF probs (oof_probs, labels) for
     estimate_grade.py (the honest 61k estimate). Prints balanced-CV macro-F1.
  2. If --test_dir given: support=all 250, query=61k -> writes test_probs.npz +
     submission.csv (prior-shift -> pi for the imbalanced grade).
Also saves support/test FEATURES (.npz) so label_prop.py can reuse them.

Readouts (transductive, single frozen model, no TTA):
  maha       Tukey(0.5)+combined-mean center+L2 -> shared-cov Mahalanobis
  simpleshot cosine to class prototypes
  ptmap      PT-MAP / Sinkhorn-OT with target marginal = KNOWN pi (imbalanced)

Run from friend_script_complete:
  python frozen_fm_transductive.py --backbone hibou_b --method maha \
      --train_dir ../dev_few_shot --test_dir ../datasets/test_shuffled \
      --prior 0.40 0.09 0.15 0.19 0.18 --tag hibou_maha
"""
from __future__ import annotations
import argparse
import csv
import os

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

from features import load_backbone, extract, save_npz
from data import list_train_samples, list_test_samples
from transductive import mahalanobis, simpleshot, pt_map
import metric_opt as mo


def readout(method, sf, sl, qf, C, pi, tukey, shrink):
    """Return query probs [Nq, C] for the chosen transductive method."""
    if method == "maha":
        _, p = mahalanobis(sf, sl, qf, num_classes=C, tukey_beta=tukey,
                           use_combined_mean=True, shrink=shrink, return_probs=True)
    elif method == "simpleshot":
        _, p = simpleshot(sf, sl, qf, num_classes=C, tukey_beta=tukey,
                          use_combined_mean=True, return_probs=True)
    elif method == "ptmap":
        _, p = pt_map(sf, sl, qf, num_classes=C, tukey_beta=tukey,
                      target_prior=pi, return_probs=True)
    else:
        raise ValueError(method)
    return np.asarray(p, np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="hibou_b")
    ap.add_argument("--method", choices=["maha", "simpleshot", "ptmap"], default="maha")
    ap.add_argument("--train_dir", default="../dev_few_shot")
    ap.add_argument("--test_dir", default=None)
    ap.add_argument("--prior", nargs="+", type=float, default=[0.40, 0.09, 0.15, 0.19, 0.18])
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--tukey", type=float, default=0.5)
    ap.add_argument("--shrink", type=float, default=0.3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--tag", default="frozen")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pi = np.asarray(args.prior, np.float64); pi = pi / pi.sum()
    model = load_backbone(args.backbone, device=device, image_size=args.image_size)

    sup_paths, sup_labels = list_train_samples(args.train_dir)
    sup_labels = np.asarray(sup_labels)
    sup_feat, _, _ = extract(sup_paths, sup_labels, model, args.image_size,
                             args.batch_size, device, args.num_workers)
    C = int(sup_labels.max() + 1)
    save_npz(f"{args.tag}_support_feats.npz", sup_feat, sup_labels, [str(p) for p in sup_paths])
    print(f"[info] backbone={args.backbone} dim={sup_feat.shape[1]} support={len(sup_labels)}")

    # ---- 1) 5-fold OOF on the 250 (for estimate_grade.py) ----
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=0)
    oof = np.zeros((len(sup_labels), C))
    for tr, va in skf.split(sup_feat, sup_labels):
        oof[va] = readout(args.method, sup_feat[tr], sup_labels[tr], sup_feat[va],
                          C, pi, args.tukey, args.shrink)
    bal = f1_score(sup_labels, oof.argmax(1), average="macro")
    np.savez(f"{args.tag}_oof.npz", oof_probs=oof, labels=sup_labels)
    print(f"[OOF] balanced 5-fold macro-F1 = {bal:.4f}  -> {args.tag}_oof.npz "
          f"(run estimate_grade.py on it for the unbiased 61k estimate)")

    # ---- 2) full 61k inference (support = all 250) ----
    if args.test_dir:
        test_paths = list_test_samples(args.test_dir)
        test_feat, _, names = extract(test_paths, None, model, args.image_size,
                                      args.batch_size, device, args.num_workers)
        save_npz(f"{args.tag}_test_feats.npz", test_feat, None, names)
        probs = readout(args.method, sup_feat, sup_labels, test_feat, C, pi,
                        args.tukey, args.shrink)
        np.savez(f"{args.tag}_test_probs.npz", probs=probs)
        if args.method != "ptmap":          # ptmap already used pi as the OT marginal
            probs = mo.apply_prior_shift(probs, pi)
        preds = probs.argmax(1)
        marg = np.bincount(preds, minlength=C) / len(preds)
        print(f"[61k] predicted marginal = {np.round(marg,3)}  (target pi={np.round(pi,3)})")
        with open(f"{args.tag}_submission.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["filename", "label"])
            for n, p in zip(names, preds):
                w.writerow([os.path.basename(str(n)), int(p)])
        print(f"[ok] wrote {args.tag}_submission.csv ({len(preds)} preds)")


if __name__ == "__main__":
    main()
