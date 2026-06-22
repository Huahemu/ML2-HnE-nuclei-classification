#!/usr/bin/env python
"""L0 baseline: frozen DINOv2 features -> linear probe (plan §7, steps 2-3).

This is the first real experiment scaffold. It:
  1. loads (or builds) the persisted 5-fold CV split,
  2. for each backbone, extracts + caches frozen features (eval transform),
  3. fits a balanced LogisticRegression per fold,
  4. reports macro-F1 / balanced-accuracy mean +/- std and a backbone table.

Requires torch + timm/transformers + scikit-learn and the pretrained weights
(GPU box). It is intentionally dependency-heavy; the torch-free utilities it
builds on are covered by tests/test_smoke.py.

Run:
    python experiments/01_linear_probe.py --backbones dinov2_vitl14_reg dinov2_vitb14_reg --feature cls_mean
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from histo5 import config                                              # noqa: E402
from histo5.utils import set_seed                                      # noqa: E402
from histo5.data import scan_samples, load_splits                     # noqa: E402
from histo5.data.splits import default_split_path, make_stratified_kfold, save_splits  # noqa: E402
from histo5.data.transforms import build_eval_transform, transform_id  # noqa: E402
from histo5.features import FeatureCache, extract_features            # noqa: E402
from histo5.backbones import load_backbone, get_spec                  # noqa: E402
from histo5.eval import compute_metrics, aggregate_cv                 # noqa: E402


def get_or_make_split():
    path = default_split_path(config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
    if path.exists():
        return load_splits(path)
    samples = scan_samples()
    labels = [s.label for s in samples]
    splits = make_stratified_kfold(labels, config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
    save_splits(samples, splits, path, n_splits=config.DEFAULT_N_SPLITS, seed=config.DEFAULT_SEED)
    return samples, splits, {}


def get_features(backbone_id, feature, size, samples, device):
    """Return cached [N,D] features for all samples (extract once)."""
    cache = FeatureCache()
    tid = transform_id(size, "eval")
    key = cache.make_key(backbone_id, tid, feature, "all")
    if cache.has(key):
        return cache.load(key)
    backbone = load_backbone(backbone_id, device=device, feature=feature,
                             img_size=size)
    tfm = build_eval_transform(size)
    bundle = extract_features(backbone, samples, tfm, device=device,
                              meta={"backbone": backbone_id, "feature": feature, "size": size})
    cache.save(key, bundle)
    return bundle


def run_backbone(backbone_id, feature, size, samples, splits, device):
    from sklearn.linear_model import LogisticRegression

    bundle = get_features(backbone_id, feature, size, samples, device)
    X, y = bundle.X, bundle.labels
    fold_metrics = []
    for tr, va in splits:
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[va])
        fold_metrics.append(compute_metrics(y[va], pred))
    agg = aggregate_cv(fold_metrics)
    agg["dim"] = bundle.dim
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+",
                    default=["dinov2_vitl14_reg", "dinov2_vitb14_reg", "dinov2_vits14_reg"])
    ap.add_argument("--feature", default="cls_mean", choices=["cls", "mean", "cls_mean"])
    ap.add_argument("--size", type=int, default=config.DEFAULT_INPUT_SIZE)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    set_seed(config.DEFAULT_SEED)
    config.ensure_dirs()
    samples, splits, _ = get_or_make_split()

    print(f"{'backbone':<22}{'dim':>6}{'macro-F1':>16}{'bal-acc':>16}")
    print("-" * 60)
    for bid in args.backbones:
        get_spec(bid)  # validate id early
        agg = run_backbone(bid, args.feature, args.size, samples, splits, args.device)
        print(f"{bid:<22}{agg['dim']:>6}"
              f"{agg['macro_f1_mean']:>9.4f}+-{agg['macro_f1_std']:.3f}"
              f"{agg['balanced_accuracy_mean']:>9.4f}+-{agg['balanced_accuracy_std']:.3f}")


if __name__ == "__main__":
    main()
