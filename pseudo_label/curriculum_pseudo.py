"""Endgame阶段C：从教师软标签按"置信度课程"挑伪标签并入训练池。
类均衡配额（macro-F1 类等权，不按 π 灌，防 Class_0 淹没 Class_1）；
置信门 = teacher conf × agreement；rare 类放宽阈值保覆盖。逐轮调大 per_class /
调低 min_conf 即可实现"先纯后多"的课程。输出含软标签列，支持 KL 蒸馏。

  # R1 纯净小量
  python curriculum_pseudo.py --teacher teacher_probs.npz --test_dir ../datasets/test_shuffled \
      --train_dir ../dev_few_shot --round 1 --per_class 1000 --min_conf 0.97 --min_agree 0.8 \
      --rare_conf 0.90
  # R3 放量
  python curriculum_pseudo.py ... --round 3 --per_class 4000 --min_conf 0.90 --min_agree 0.6 --rare_conf 0.75
输出 train_plus_pseudo_R{round}.csv: filepath,label,soft_0..soft_{C-1}
（250 真标签软标签=one-hot；伪标签软标签=教师概率）
"""
from __future__ import annotations
import argparse
import csv
import os

import numpy as np

from data import list_test_samples, list_train_samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--test_dir", default="../datasets/test_shuffled")
    ap.add_argument("--train_dir", default="../dev_few_shot")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--per_class", type=int, default=1000)
    ap.add_argument("--min_conf", type=float, default=0.97)
    ap.add_argument("--min_agree", type=float, default=0.8)
    ap.add_argument("--rare_conf", type=float, default=0.90)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = np.load(args.teacher, allow_pickle=True)
    probs = np.asarray(d["probs"], np.float64)
    names = [os.path.basename(str(x)) for x in d["names"]]
    conf = np.asarray(d["conf"]) if "conf" in d else probs.max(1)
    agree = np.asarray(d["agree"]) if "agree" in d else np.ones(len(names))
    C = probs.shape[1]
    top = probs.argmax(1)
    score = conf * agree

    name2path = {os.path.basename(str(p)): str(p) for p in list_test_samples(args.test_dir)}
    pred_counts = np.bincount(top, minlength=C)
    chosen, used = [], set()
    for c in np.argsort(pred_counts):                       # rarest predicted class first
        cand = [i for i in range(len(names)) if top[i] == c and names[i] not in used]
        cand.sort(key=lambda i: -score[i])
        keep = [i for i in cand if conf[i] >= args.min_conf and agree[i] >= args.min_agree][:args.per_class]
        if len(keep) < args.per_class:                      # relax for rare classes
            extra = [i for i in cand if args.rare_conf <= conf[i] < args.min_conf
                     and i not in keep][:args.per_class - len(keep)]
            keep += extra
        chosen += [(i, c) for i in keep]; used.update(names[i] for i in keep)
    counts = np.bincount([c for _, c in chosen], minlength=C).tolist()
    print(f"[R{args.round}] selected {len(chosen)} pseudo  per-class={counts}  "
          f"(per_class={args.per_class}, conf>={args.min_conf}/rare>={args.rare_conf}, agree>={args.min_agree})")

    out = args.out or f"train_plus_pseudo_R{args.round}.csv"
    sup_paths, sup_labels = list_train_samples(args.train_dir)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filepath", "label"] + [f"soft_{k}" for k in range(C)])
        for p, y in zip(sup_paths, sup_labels):             # 250 real: one-hot soft
            onehot = [1.0 if k == int(y) else 0.0 for k in range(C)]
            w.writerow([str(p), int(y)] + onehot)
        for i, c in chosen:                                  # pseudo: teacher soft labels
            w.writerow([name2path.get(names[i], names[i]), int(c)] + [f"{probs[i,k]:.4f}" for k in range(C)])
    print(f"[ok] wrote {out}  ({len(sup_paths)} real + {len(chosen)} pseudo)")


if __name__ == "__main__":
    main()
