#!/usr/bin/env python
"""Import an EXTERNAL model's predictions into the ensemble OOF store.

Lets you fuse a model trained *outside* the multimodal scripts (e.g. your DINOv2
path) into ``experiments/mllm_05_ensemble.py`` WITHOUT touching that model's code.
Drop in its 5-fold out-of-fold predictions over the 250 training images (and,
optionally, its test-set predictions) as a CSV, and this writes the standard
``artifacts/outputs/oof/<method>.npz`` that the ensemble already understands.

CSV format (header required). Either hard labels OR per-class probabilities:
    filename,label                 # e.g.  Class_0_001.png,Class_3
  or
    filename,Class_0,Class_1,Class_2,Class_3,Class_4    # probabilities (sum~1)

The OOF CSV must cover the 250 training images and be true 5-fold OOF on the
SAME split (seed 42) — otherwise the fused number is optimistic.

Usage:
    python scripts/import_external_oof.py --method dinov2_vitb14_last4 \
        --oof-csv dinov2_oof.csv  [--test-csv dinov2_test.csv]
Then:
    python experiments/mllm_05_ensemble.py --weight f1 --greedy --submit submissions/cross.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from histo5 import config                                              # noqa: E402
from histo5.data import scan_samples                                  # noqa: E402
from histo5.eval.oof import save_oof                                  # noqa: E402


def read_csv_probs(path):
    """Return {filename: prob_vector[C]} from a label-or-probability CSV."""
    rows = list(csv.reader(Path(path).open(encoding="utf-8")))
    header = [h.strip() for h in rows[0]]
    out = {}
    prob_cols = [h for h in header if h in config.CLASS_TO_IDX]
    is_prob = len(prob_cols) == config.NUM_CLASSES
    for r in rows[1:]:
        if not r:
            continue
        rec = dict(zip(header, [c.strip() for c in r]))
        fn = rec["filename"]
        if is_prob:
            v = np.array([float(rec[config.CLASS_NAMES[i]]) for i in range(config.NUM_CLASSES)],
                         dtype=np.float32)
            s = v.sum()
            v = v / s if s > 0 else np.full(config.NUM_CLASSES, 1.0 / config.NUM_CLASSES, np.float32)
        else:                                       # hard label -> softened one-hot
            ci = config.CLASS_TO_IDX[rec["label"]]
            v = np.full(config.NUM_CLASSES, 0.05, dtype=np.float32)
            v[ci] = 0.8
        out[fn] = v
    return out, is_prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, help="name for the OOF file, e.g. dinov2_vitb14_last4")
    ap.add_argument("--oof-csv", required=True, help="5-fold OOF predictions over the 250 train images")
    ap.add_argument("--test-csv", default=None, help="optional test-set predictions")
    args = ap.parse_args()

    config.ensure_dirs()
    samples = scan_samples()
    filenames = [s.filename for s in samples]
    labels = np.array([s.label for s in samples])

    probs_by_fn, is_prob = read_csv_probs(args.oof_csv)
    oof = np.full((len(samples), config.NUM_CLASSES), 1.0 / config.NUM_CLASSES, dtype=np.float32)
    missing = 0
    for i, fn in enumerate(filenames):
        if fn in probs_by_fn:
            oof[i] = probs_by_fn[fn]
        else:
            missing += 1
    print(f"OOF: matched {len(filenames)-missing}/{len(filenames)} train files "
          f"({'probabilities' if is_prob else 'hard labels'}); {missing} missing -> uniform")

    test_probs = test_fn = None
    if args.test_csv:
        tp, _ = read_csv_probs(args.test_csv)
        test_fn = list(tp.keys())
        test_probs = np.stack([tp[f] for f in test_fn], axis=0)
        print(f"TEST: {len(test_fn)} rows imported")

    # quick OOF macro-F1 for sanity
    from histo5.eval import compute_metrics
    f1 = compute_metrics(labels, oof.argmax(1))["macro_f1"]
    print(f"imported OOF macro-F1 = {f1:.4f}")

    save_oof(args.method, oof_probs=oof, labels=labels, filenames=filenames,
             test_probs=test_probs, test_filenames=test_fn,
             meta={"method": "external_import", "source": args.oof_csv, "macro_f1": f1})
    print(f"wrote artifacts/outputs/oof/{args.method}.npz  -> now run mllm_05_ensemble.py")


if __name__ == "__main__":
    main()
