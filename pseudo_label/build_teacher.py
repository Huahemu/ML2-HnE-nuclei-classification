"""Endgame阶段B：把所有模型在 61k 上的概率(各自带TTA)加权集成成一个强"教师"。
权重 = 各模型的 BBSE@π(OOF)（对不平衡无偏，优于平衡 OOF F1）。集成后 prior-shift→π，
并给每张测试图算 置信度(max-prob) 与 一致度(成员 argmax 与集成一致的比例)。
同时把所有 OOF 同权重集成，报"教师 BBSE@π"（学生可逼近的上界）。

集成只用于"过程"（标注 61k）——最终提交仍是单模型学生，合规。

  python build_teacher.py --probs a_testprobs.npz b_testprobs.npz ... \
      --oofs a_oof.npz b_oof.npz ... --prior 0.40 0.09 0.15 0.19 0.18 \
      --temp 10 --out teacher_probs.npz
输出 teacher_probs.npz: probs[N,C], names[N], conf[N], agree[N]
"""
from __future__ import annotations
import argparse
import numpy as np

import metric_opt as mo
from estimate_grade import hard_confusion, macro_f1_at_prior


def bbse_at_pi(oof_npz, pi):
    d = np.load(oof_npz, allow_pickle=True)
    probs = np.asarray(d["oof_probs"], np.float64); y = np.asarray(d["labels"])
    C = probs.shape[1]
    Pc = hard_confusion(probs, y, C)
    return macro_f1_at_prior(Pc, pi)[0], probs, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True, help="*_testprobs.npz (probs,names)")
    ap.add_argument("--oofs", nargs="+", required=True, help="*_oof.npz (oof_probs,labels), same order")
    ap.add_argument("--prior", nargs="+", type=float, default=[0.40, 0.09, 0.15, 0.19, 0.18])
    ap.add_argument("--temp", type=float, default=10.0, help="weight sharpening (softmax temp on BBSE)")
    ap.add_argument("--drop_below", type=float, default=0.05,
                    help="drop members whose BBSE@pi < (best - this) so weak/correlated "
                         "members can't dilute the teacher below the best single")
    ap.add_argument("--no_prior_shift", action="store_true")
    ap.add_argument("--out", default="teacher_probs.npz")
    args = ap.parse_args()
    assert len(args.probs) == len(args.oofs), "need one OOF per probs file"
    pi = np.asarray(args.prior, np.float64); pi = pi / pi.sum()
    C = len(pi)

    # per-model weights from BBSE@pi(OOF)
    weights, oof_list = [], []
    for o in args.oofs:
        w, op, oy = bbse_at_pi(o, pi)
        weights.append(w); oof_list.append((op, oy))
        print(f"  {o}: BBSE@pi = {w:.4f}")
    weights = np.asarray(weights)
    keep = np.where(weights >= weights.max() - args.drop_below)[0]      # trim weak members
    print(f"[info] kept {len(keep)}/{len(weights)} members (BBSE >= {weights.max()-args.drop_below:.3f})")
    probs_files = [args.probs[i] for i in keep]
    oof_list = [oof_list[i] for i in keep]
    wk = weights[keep]
    wn = np.exp(args.temp * (wk - wk.max())); wn = wn / wn.sum()
    print(f"[info] ensemble weights = {np.round(wn,3)}")

    # weighted ensemble of 61k probs + agreement
    names = None; ens = None; arg_members = []
    for wp, pf in zip(wn, probs_files):
        d = np.load(pf, allow_pickle=True)
        p = np.asarray(d["probs"], np.float64)
        if names is None:
            names = [str(x) for x in d["names"]]; ens = np.zeros_like(p)
        ens += wp * p
        arg_members.append(p.argmax(1))
    ens = ens / (ens.sum(1, keepdims=True) + 1e-12)
    if not args.no_prior_shift:
        ens = mo.apply_prior_shift(ens, pi)
    ens_arg = ens.argmax(1)
    agree = np.mean([(a == ens_arg) for a in arg_members], axis=0)   # [N] fraction agreeing
    conf = ens.max(1)

    # teacher self-estimate via ensemble OOF (align by labels; assume same fold/order)
    y0 = oof_list[0][1]
    ens_oof = sum(w * op for w, (op, _) in zip(wn, oof_list))
    ens_oof = ens_oof / (ens_oof.sum(1, keepdims=True) + 1e-12)
    teach_bbse = macro_f1_at_prior(hard_confusion(ens_oof, y0, C), pi)[0]
    marg = np.round(np.bincount(ens_arg, minlength=C) / len(ens_arg), 3)
    print("[TEACHER] ensemble BBSE@pi = %.4f  (single best was %.4f)" % (teach_bbse, weights.max()))
    print("[TEACHER] 61k marginal = %s (pi=%s); mean conf=%.3f mean agree=%.3f"
          % (marg, np.round(pi, 3), conf.mean(), agree.mean()))

    np.savez(args.out, probs=ens.astype(np.float32), names=np.array(names),
             conf=conf.astype(np.float32), agree=agree.astype(np.float32),
             ens_oof=ens_oof.astype(np.float32), oof_labels=y0,
             pi_hat=pi.astype(np.float32))
    print(f"[ok] wrote {args.out}")


if __name__ == "__main__":
    main()
