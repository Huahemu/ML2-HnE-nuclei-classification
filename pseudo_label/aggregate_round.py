"""Aggregator BRAIN for one round (MASTERPLAN + RUNBOOK). Run on the local
aggregator after all server shards report DONE. It:
  1. builds the ensemble teacher  (build_teacher.py)
  2. runs the rigorous acceptance  (accept_pseudo.py) -> next train manifest
  3. computes the honest round metric: BBSE@pi macro-F1 + bootstrap LCB on the
     ensemble OOF (the single selection number; never frozen_test)
  4. appends one line to PROGRESS_LOG.md and updates round_state.json
  5. evaluates STOP criteria (BBSE plateau / pseudo saturation / time)

  python aggregate_round.py --round 1 --members /agg/pull/**/iter1_*_testprobs.npz \
      --oofs /agg/pull/**/iter1_*_oof.npz --prior 0.40 0.09 0.15 0.19 0.18 \
      --prev_pseudo 0 --deadline_h 20
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import subprocess
import time

import numpy as np

from estimate_grade import hard_confusion, macro_f1_at_prior


def bbse_lcb(ens_oof, y, pi, n_boot=1000):
    C = len(pi)
    est = macro_f1_at_prior(hard_confusion(ens_oof, y, C), pi)[0]
    rng = np.random.default_rng(0)
    by = [np.where(y == c)[0] for c in range(C)]
    bs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix), True) for ix in by if len(ix)])
        bs.append(macro_f1_at_prior(hard_confusion(ens_oof[idx], y[idx], C), pi)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--oofs", nargs="+", required=True)
    ap.add_argument("--prior", nargs="+", type=float, default=[0.40, 0.09, 0.15, 0.19, 0.18])
    ap.add_argument("--prev_pseudo", type=int, default=0)
    ap.add_argument("--deadline_h", type=float, default=20.0)
    ap.add_argument("--state", default="round_state.json")
    ap.add_argument("--log", default="PROGRESS_LOG.md")
    # acceptance curriculum knobs (passed through to accept_pseudo)
    ap.add_argument("--per_class", type=int, default=1500)
    ap.add_argument("--min_conf", type=float, default=0.95)
    ap.add_argument("--test_dir", default="/root/autodl-tmp/ML_2_final/datasets/test_shuffled")
    ap.add_argument("--train_dir", default="/root/autodl-tmp/ML_2_final/datasets/raw")
    args = ap.parse_args()
    R = args.round
    pis = [str(x) for x in args.prior]

    # 1) teacher
    subprocess.run(["python", "build_teacher.py", "--probs", *args.members,
                    "--oofs", *args.oofs, "--prior", *pis, "--drop_below", "0.05",
                    "--out", f"teacher_R{R}.npz"], check=True)
    d = np.load(f"teacher_R{R}.npz", allow_pickle=True)
    pi_hat = np.asarray(d["pi_hat"], np.float64)

    # 2) acceptance -> next manifest
    prev_cand = f"candidates_R{R-1}.csv"
    acc = ["python", "accept_pseudo.py", "--teacher", f"teacher_R{R}.npz",
           "--members", *args.members, "--prior", *pis, "--round", str(R),
           "--per_class", str(args.per_class), "--min_conf", str(args.min_conf),
           "--test_dir", args.test_dir, "--train_dir", args.train_dir]
    if os.path.exists(prev_cand):
        acc += ["--prev_candidates", prev_cand]
    subprocess.run(acc, check=True)

    # 3) honest metric on ensemble OOF
    est, lo, hi = bbse_lcb(np.asarray(d["ens_oof"], np.float64),
                           np.asarray(d["oof_labels"]), np.asarray(args.prior, np.float64) /
                           np.sum(args.prior))
    # pseudo count from the new manifest
    man = f"train_plus_pseudo_R{R}.csv"
    n_pseudo = max(0, sum(1 for _ in open(man)) - 1 - 250) if os.path.exists(man) else 0

    # 4) dashboard line + state
    line = (f"R{R} | BBSE@pi={est:.4f} [LCB {lo:.4f}, {hi:.4f}] | "
            f"pi_hat={np.round(pi_hat,3).tolist()} | pseudo={n_pseudo} "
            f"(+{n_pseudo-args.prev_pseudo}) | teacher_npz=teacher_R{R}.npz")
    with open(args.log, "a") as fh:
        fh.write(line + "\n")
    print("[dashboard] " + line)

    # 5) STOP criteria
    prev_lcb = 0.0
    if os.path.exists(args.state):
        prev_lcb = json.load(open(args.state)).get("macro_f1_at_pi_LCB", 0.0)
    saturate = n_pseudo > 0 and (n_pseudo - args.prev_pseudo) < 0.02 * max(n_pseudo, 1)
    plateau = (lo - prev_lcb) < 0.002 and R > 1
    state = {"round": R, "macro_f1_at_pi_LCB": lo, "macro_f1_at_pi": est,
             "pi_hat": np.round(pi_hat, 4).tolist(), "pseudo_count": n_pseudo,
             "stop": bool(saturate or plateau),
             "stop_reason": ("saturation" if saturate else "plateau" if plateau else ""),
             "next_manifest": man, "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(state, open(args.state, "w"), indent=2)
    print(f"[state] STOP={state['stop']} ({state['stop_reason']})  -> {args.state}")
    print("Next: push", man, "to all servers, run round", R + 1,
          "(or finalize.sh if STOP).")


if __name__ == "__main__":
    main()
