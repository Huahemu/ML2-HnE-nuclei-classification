"""Is an oof_probs.npz a TRUE out-of-fold prediction, or IN-SAMPLE (inflated)?

A true 5-fold OOF of the BEST model here scores ~0.70 balanced macro-F1. If an
'OOF' scores >~0.88 it is almost certainly IN-SAMPLE (the model predicting its own
training data) -> the BBSE@pi computed from it is INFLATED (this is why teacher
dryrun reported ~0.97). Run this on every oof_probs.npz BEFORE trusting any BBSE.

  python check_oof.py <oof.npz> [oof2.npz ...]
"""
import sys
import numpy as np


def macro_f1(y, yh, C):
    fs = []
    for c in range(C):
        tp = np.sum((yh == c) & (y == c)); fp = np.sum((yh == c) & (y != c)); fn = np.sum((yh != c) & (y == c))
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        fs.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(fs))


for f in sys.argv[1:]:
    d = np.load(f, allow_pickle=True)
    p = np.asarray(d["oof_probs"]); y = np.asarray(d["labels"]); C = p.shape[1]
    f1 = macro_f1(y, p.argmax(1), C)
    verdict = ("LIKELY IN-SAMPLE -> inflated, REDO true 5-fold" if f1 > 0.88
               else "plausible TRUE OOF" if f1 < 0.80 else "borderline (inspect)")
    print(f"{f}: balanced OOF macro-F1={f1:.3f}  n={len(y)}/class~{len(y)//C}  -> {verdict}")
