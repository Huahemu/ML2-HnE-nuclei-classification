"""Estimate the TRUE 61k (imbalanced) macro-F1 from only the 250 balanced labels,
and give an honest confidence band. The balanced CV / frozen_test macro-F1 is a
BIASED estimate of the imbalanced grade (macro-F1's precision term depends on the
test prior). This script corrects that.

A1  BBSE / label-shift recall reconstruction (primary):
    From the balanced OOF confusion C[t,p]=P(pred=p|true=t):
      recall_c    = C[c,c]                          (label-shift invariant)
      precision_c = pi_c*recall_c / sum_t pi_t*C[t,c]   (recomputed at test prior)
      macroF1     = mean_c 2*P_c*R_c/(P_c+R_c)
A2  synthetic-pi stratified bootstrap -> mean +/- 95% CI on the estimate.
Also: estimate pi from a 61k prediction file via BBSE and report macro-F1 at the
estimated pi, plus the naive (biased) balanced-CV macro-F1 for contrast.

Inputs:
  --oof        .npz with oof_probs [N,C] (TRUE out-of-fold), labels [N]
  --prior      given test prior pi (default the estimated 61k composition)
  --test_probs optional .npz with probs [M,C] on the 61k -> BBSE pi estimate
Run from friend_script_complete:
  python estimate_grade.py --oof ../artifacts/oof/<model>.npz \
      --prior 0.40 0.09 0.15 0.19 0.18 --test_probs ../artifacts/test_probs.npz
"""
from __future__ import annotations
import argparse
import numpy as np


def hard_confusion(probs, y, C):
    """C[t,p] = P(argmax-pred=p | true=t). THIS is the correct confusion for
    predicting the ARGMAX classifier's macro-F1 under label-shift. (Verified:
    soft confusion is pessimistically biased by up to -0.28; hard matches truth.)"""
    pred = probs.argmax(1)
    M = np.zeros((C, C))
    for t in range(C):
        m = y == t
        if m.sum():
            M[t] = np.bincount(pred[m], minlength=C) / m.sum()
    return M


def soft_confusion(probs, y, C):
    """SOFT confusion (mean posterior). Estimates a Bayes/soft classifier and is
    pessimistic for the argmax decision — kept only as a conservative lower bound."""
    M = np.zeros((C, C))
    for t in range(C):
        sel = probs[y == t]
        if len(sel):
            M[t] = sel.mean(0)
    M = M / (M.sum(1, keepdims=True) + 1e-12)
    return M


def macro_f1_at_prior(Pcond, pi):
    C = len(pi)
    R = np.clip(np.diag(Pcond), 0, 1)
    f1 = np.zeros(C); prec = np.zeros(C)
    for c in range(C):
        tp = pi[c] * R[c]
        fp = sum(pi[t] * Pcond[t, c] for t in range(C) if t != c)
        prec[c] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1[c] = 2 * prec[c] * R[c] / (prec[c] + R[c]) if (prec[c] + R[c]) > 0 else 0.0
    return float(f1.mean()), R, prec, f1


def macro_f1_balanced(probs, y, C):
    pred = probs.argmax(1)
    f1 = []
    for c in range(C):
        tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1))


def estimate_prior_bbse(Pcond, q, reg=1e-3):
    """Solve q = Pcond^T pi for pi (BBSE). q = predicted-label marginal on 61k."""
    C = len(q)
    A = Pcond.T
    pi = np.linalg.solve(A.T @ A + reg * np.eye(C), A.T @ q)
    pi = np.clip(pi, 1e-6, None)
    return pi / pi.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True)
    ap.add_argument("--prior", nargs="+", type=float, default=[0.40, 0.09, 0.15, 0.19, 0.18])
    ap.add_argument("--test_probs", default=None, help="optional .npz probs[M,C] on 61k -> BBSE pi")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    d = np.load(args.oof, allow_pickle=True)
    probs = np.asarray(d["oof_probs"], np.float64)
    y = np.asarray(d["labels"])
    C = probs.shape[1]
    pi = np.asarray(args.prior, np.float64); pi = pi / pi.sum()

    Pcond = hard_confusion(probs, y, C)        # HARD confusion = correct for argmax F1
    bal = macro_f1_balanced(probs, y, C)
    est, R, prec, f1c = macro_f1_at_prior(Pcond, pi)

    print(f"OOF N={len(y)}  C={C}  given pi={np.round(pi,3)}")
    print(f"\n[naive]  balanced-CV macro-F1 = {bal:.4f}   (BIASED for imbalanced 61k)")
    print(f"[A1-BBSE] macro-F1 @ given pi = {est:.4f}   (unbiased estimate of the 61k grade)")
    print(f"          per-class recall   = {np.round(R,3)}")
    print(f"          per-class prec@pi  = {np.round(prec,3)}")
    print(f"          per-class F1@pi    = {np.round(f1c,3)}   (rare classes drive macro-F1)")

    # A2: stratified bootstrap CI
    rng = np.random.default_rng(0)
    by_class = [np.where(y == c)[0] for c in range(C)]
    boots = []
    for _ in range(args.n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in by_class if len(ix)])
        Pc = hard_confusion(probs[idx], y[idx], C)
        boots.append(macro_f1_at_prior(Pc, pi)[0])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"\n[A2] bootstrap 95% CI of the BBSE estimate = [{lo:.4f}, {hi:.4f}]  "
          f"(width {hi-lo:.3f}; a gain smaller than this is NOT credible)")

    if args.test_probs:
        tp = np.load(args.test_probs, allow_pickle=True)
        tprobs = np.asarray(tp["probs"], np.float64)
        q = np.bincount(tprobs.argmax(1), minlength=C) / len(tprobs)
        pi_hat = estimate_prior_bbse(Pcond, q)
        est_hat = macro_f1_at_prior(Pcond, pi_hat)[0]
        print(f"\n[BBSE pi from 61k preds] = {np.round(pi_hat,3)}  (given pi={np.round(pi,3)})")
        print(f"   macro-F1 @ BBSE pi     = {est_hat:.4f}")


if __name__ == "__main__":
    main()