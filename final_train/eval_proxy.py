"""Honest LOCAL proxy for the 61k IMBALANCED grade.

The graded test = 61,881 imgs, imbalanced π=[.40,.09,.15,.19,.18], metric=macro-F1.
We can only self-evaluate on the 250 labeled train imgs, and a BALANCED CV split is
STRUCTURALLY BLIND to prior/threshold methods that help the imbalanced grade
(prior-shift looks like +0 / -0.02 on balanced data — that is the wrong test set).

This prints, for each candidate decision rule, BOTH:
  * balanced-CV macro-F1   (what a balanced hold-out shows — misleading for priors)
  * synthetic-π macro-F1   (resample OOF to π — the CORRECT proxy for the 61k grade)
=> choose methods by the synthetic-π column; ignore the balanced column for priors.

Input: an OOF .npz with keys `oof_probs` [N,C] and `labels` [N] (true out-of-fold
predictions on the 250 train imgs). Relative paths, cloud-friendly:
  python eval_proxy.py --oof ../artifacts/outputs/oof/<model>.npz \
      --prior 0.40 0.09 0.15 0.19 0.18
"""
from __future__ import annotations
import argparse
import numpy as np

import metric_opt as mo


def _balanced_macro(probs, y, C, post=None):
    pp = probs if post is None else post(probs)
    return mo.macro_f1(y, pp.argmax(1), C)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True, help=".npz with oof_probs [N,C], labels [N]")
    ap.add_argument("--prior", nargs="+", type=float,
                    default=[0.40, 0.09, 0.15, 0.19, 0.18],
                    help="estimated test prior π (graded 61k composition)")
    ap.add_argument("--n_draws", type=int, default=500)
    ap.add_argument("--draw_size", type=int, default=2000)
    args = ap.parse_args()

    d = np.load(args.oof, allow_pickle=True)
    probs = np.asarray(d["oof_probs"], np.float64)
    y = np.asarray(d["labels"])
    C = probs.shape[1]
    pi = np.asarray(args.prior, np.float64)
    pi = pi / pi.sum()

    def shift(p):
        return mo.apply_prior_shift(p, pi)

    def plug(p):
        return mo.apply_bias(p, mo.optimize_macro_f1_thresholds(p))

    def shift_plug(p):
        ps = mo.apply_prior_shift(p, pi)
        return mo.apply_bias(ps, mo.optimize_macro_f1_thresholds(ps))

    rules = {
        "argmax (baseline)": None,
        "prior-shift -> pi": shift,
        "plug-in F1 thresholds": plug,
        "prior-shift + plug-in": shift_plug,
    }

    print(f"OOF={args.oof}  N={len(y)}  C={C}  pi={np.round(pi, 3)}")
    print(f"{'decision rule':<26}{'balanced-CV':>13}{'synthetic-pi':>18}")
    print("-" * 57)
    for name, post in rules.items():
        bal = _balanced_macro(probs, y, C, post)
        m, s = mo.synthetic_imbalanced_eval(probs, y, C, prior=pi, post=post,
                                            n_draws=args.n_draws, draw_size=args.draw_size)
        print(f"{name:<26}{bal:>13.4f}{m:>12.4f} ±{s:.3f}")
    print("-" * 57)
    print("PICK the rule with the highest synthetic-pi macro-F1 (the 61k proxy).")
    print("The balanced-CV column UNDER-credits prior methods by design — do not")
    print("rule them out on the balanced number alone.")


if __name__ == "__main__":
    main()
