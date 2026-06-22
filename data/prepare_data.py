#!/usr/bin/env python
"""Materialize the stratified CV split once and persist it (plan §6).

Usage:
    python scripts/make_splits.py                 # 5-fold, seed 42
    python scripts/make_splits.py --n-splits 5 --seed 2024
    python scripts/make_splits.py --data-root /path/to/raw
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from histo5 import config                                   # noqa: E402
from histo5.data import scan_samples, make_stratified_kfold, save_splits  # noqa: E402
from histo5.data.splits import default_split_path           # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & save stratified CV folds.")
    ap.add_argument("--n-splits", type=int, default=config.DEFAULT_N_SPLITS)
    ap.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    ap.add_argument("--data-root", default=None, help="override config.DATA_RAW")
    args = ap.parse_args()

    config.ensure_dirs()
    samples = scan_samples(args.data_root)
    labels = [s.label for s in samples]
    splits = make_stratified_kfold(labels, args.n_splits, args.seed)

    out = default_split_path(args.n_splits, args.seed)
    save_splits(samples, splits, out, n_splits=args.n_splits, seed=args.seed)

    print(f"{len(samples)} samples, {len(set(labels))} classes "
          f"-> {args.n_splits} folds (seed {args.seed})")
    for f, (tr, va) in enumerate(splits):
        vc = Counter(labels[i] for i in va)
        per = {config.IDX_TO_CLASS[c]: vc[c] for c in sorted(vc)}
        print(f"  fold {f}: train={len(tr):3d}  val={len(va):3d}  val/class={per}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
