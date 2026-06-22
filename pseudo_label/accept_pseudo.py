"""Rigorous pseudo-label ACCEPTANCE (MASTERPLAN §5). Stricter than the simple
curriculum_pseudo.py: enforces calibrated confidence + margin + DECORRELATED-FAMILY
agreement (distinct architectures, not seed/TTA clones) + class-balanced quota +
cross-round STABILITY + a stricter rare-class track with a manual-review queue.

Inputs:
  --teacher  teacher_probs.npz from build_teacher.py (probs,names,conf,agree,
             ens_oof,oof_labels,pi_hat)
  --members  the per-model *_testprobs.npz (named iter{R}_{arch}_{seed}_fold{F}_...)
             used to COUNT distinct architecture families that agree
  --prev_candidates  candidates_R{r-1}.csv (for cross-round stability); omit on R1
  --prior pi ; --round R ; per-class quota + thresholds (curriculum knobs)

Outputs:
  candidates_R{R}.csv          this round's qualifying labels (for next-round stability)
  train_plus_pseudo_R{R}.csv   250 real + COMMITTED pseudo (stable >=2 rounds)  [for train_student]
  rare_review_R{R}.csv         rare-class candidates for human inspection (NOT auto-committed)
"""
from __future__ import annotations
import argparse
import csv
import os
import re

import numpy as np

from data import list_test_samples, list_train_samples


def fit_temperature(oof_probs, y, grid=np.linspace(0.5, 4.0, 36)):
    """Global temperature scaling (Guo 2017): minimize NLL on the ensemble OOF.
    Operates on probs via logit≈log(prob)."""
    logit = np.log(np.clip(oof_probs, 1e-8, 1))
    best_T, best = 1.0, np.inf
    for T in grid:
        z = logit / T; z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        nll = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
        if nll < best: best, best_T = nll, T
    return float(best_T)


def recalibrate(probs, T):
    z = np.log(np.clip(probs, 1e-8, 1)) / T
    z -= z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)


def family_agreement(member_files, teacher_lab, n, C):
    """Count, per image, the number of DISTINCT architecture families whose
    argmax == teacher label. arch parsed from iter{R}_{arch}_{seed}_fold{F}."""
    by_arch = {}
    for f in member_files:
        m = re.search(r"iter\d+_([A-Za-z0-9]+)_", os.path.basename(f))
        arch = m.group(1) if m else os.path.basename(f).split("_")[0]
        by_arch.setdefault(arch, []).append(f)
    fam_vote = np.zeros((n, C), dtype=np.int32)         # per-family majority vote
    for arch, files in by_arch.items():
        s = None
        for f in files:
            p = np.asarray(np.load(f, allow_pickle=True)["probs"], np.float64)
            s = p if s is None else s + p
        fam_arg = (s / len(files)).argmax(1)
        fam_vote[np.arange(n), fam_arg] += 1
    agree = fam_vote[np.arange(n), teacher_lab]
    return agree, len(by_arch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--prev_candidates", default=None)
    ap.add_argument("--test_dir", default="/root/autodl-tmp/ML_2_final/datasets/test_shuffled")
    ap.add_argument("--train_dir", default="/root/autodl-tmp/ML_2_final/datasets/raw")
    ap.add_argument("--prior", nargs="+", type=float, default=[0.40, 0.09, 0.15, 0.19, 0.18])
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--rare_class", type=int, default=1)
    ap.add_argument("--per_class", type=int, default=1500)
    ap.add_argument("--min_conf", type=float, default=0.95)
    ap.add_argument("--min_margin", type=float, default=0.5)
    ap.add_argument("--min_fams", type=int, default=3)
    ap.add_argument("--rare_conf", type=float, default=0.97)
    ap.add_argument("--rare_margin", type=float, default=0.6)
    ap.add_argument("--rare_fams", type=int, default=4)
    args = ap.parse_args()

    d = np.load(args.teacher, allow_pickle=True)
    names = [os.path.basename(str(x)) for x in d["names"]]
    n = len(names); C = d["probs"].shape[1]
    pi = np.asarray(args.prior, np.float64); pi = pi / pi.sum()

    # per-class threshold calibration: GLOBAL temperature on ensemble OOF
    T = fit_temperature(np.asarray(d["ens_oof"], np.float64), np.asarray(d["oof_labels"]))
    probs = recalibrate(np.asarray(d["probs"], np.float64), T)
    ps = np.sort(probs, 1); lab = probs.argmax(1)
    conf = ps[:, -1]; margin = ps[:, -1] - ps[:, -2]
    fams, n_fam = family_agreement(args.members, lab, n, C)
    print(f"[info] R{args.round} temp T={T:.2f}, {n_fam} architecture families, {n} test imgs")

    prev = {}
    if args.prev_candidates and os.path.exists(args.prev_candidates):
        with open(args.prev_candidates) as fh:
            for r in csv.DictReader(fh):
                prev[r["filename"]] = int(r["label"])

    name2path = {os.path.basename(str(p)): str(p) for p in list_test_samples(args.test_dir)}
    score = conf * np.clip(fams / max(n_fam, 1), 0, 1)
    is_rare = (lab == args.rare_class)
    qual = np.where(
        np.where(is_rare,
                 (conf >= args.rare_conf) & (margin >= args.rare_margin) & (fams >= args.rare_fams),
                 (conf >= args.min_conf) & (margin >= args.min_margin) & (fams >= args.min_fams)))[0]

    # class-balanced quota (rare class gets a protected but capped slot)
    candidates, committed, review = [], [], []
    for c in range(C):
        idx = qual[lab[qual] == c]
        idx = idx[np.argsort(-score[idx])][:args.per_class]
        for i in idx:
            candidates.append((names[i], c))
            if c == args.rare_class:
                review.append((names[i], c, float(conf[i]), int(fams[i])))   # rare -> review, not auto-commit
            else:
                stable = (args.prev_candidates is None) or (prev.get(names[i]) == c)  # R1 bootstraps
                if stable:
                    committed.append((names[i], c, probs[i]))

    cnt_c = np.bincount([c for _, c in candidates], minlength=C).tolist()
    cnt_k = np.bincount([c for _, c, _ in committed], minlength=C).tolist()
    print(f"[R{args.round}] candidates/class={cnt_c} | committed/class={cnt_k} | "
          f"rare->review={len(review)}")

    with open(f"candidates_R{args.round}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["filename", "label"])
        for nm, c in candidates: w.writerow([nm, c])
    with open(f"rare_review_R{args.round}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["filename", "label", "conf", "n_families"])
        for nm, c, cf, ff in review: w.writerow([nm, c, f"{cf:.4f}", ff])
    sup_paths, sup_labels = list_train_samples(args.train_dir)
    with open(f"train_plus_pseudo_R{args.round}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["filepath", "label"] + [f"soft_{k}" for k in range(C)])
        for p, y in zip(sup_paths, sup_labels):
            w.writerow([str(p), int(y)] + [1.0 if k == int(y) else 0.0 for k in range(C)])
        for nm, c, sp in committed:
            w.writerow([name2path.get(nm, nm), int(c)] + [f"{sp[k]:.4f}" for k in range(C)])
    print(f"[ok] wrote candidates_R{args.round}.csv, train_plus_pseudo_R{args.round}.csv "
          f"({len(sup_paths)} real + {len(committed)} committed), rare_review_R{args.round}.csv")


if __name__ == "__main__":
    main()
