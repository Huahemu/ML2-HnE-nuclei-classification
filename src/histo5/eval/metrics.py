"""Evaluation metrics for the 5-class task.

Primary metrics (match the grader): **macro-F1** and **balanced accuracy**.

Uses scikit-learn when available (so numbers match the grader exactly) and
falls back to a NumPy implementation otherwise. The two implementations are
verified equivalent in ``tests/test_smoke.py`` for the fixed 5-class setting.

All functions take integer labels in ``[0, num_classes)``.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import config

try:  # exact-match path
    from sklearn.metrics import (
        balanced_accuracy_score as _sk_bal_acc,
        f1_score as _sk_f1,
        precision_recall_fscore_support as _sk_prfs,
        confusion_matrix as _sk_cm,
    )
    _HAS_SK = True
except Exception:  # pragma: no cover
    _HAS_SK = False


# --------------------------------------------------------------------------- #
# NumPy fallback primitives
# --------------------------------------------------------------------------- #
def confusion(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Confusion matrix ``C[i, j]`` = #(true=i, pred=j), labels = range(K)."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def _per_class_prf(cm: np.ndarray):
    """Per-class precision, recall, f1, support from a confusion matrix."""
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)      # true count per class
    pred_pos = cm.sum(axis=0).astype(np.float64)     # predicted count per class
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred_pos > 0, tp / pred_pos, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    return precision, recall, f1, support


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int = config.NUM_CLASSES,
    class_names: Optional[Sequence[str]] = None,
) -> Dict:
    """Compute the full metric bundle for one set of predictions.

    Returns a dict with: ``macro_f1``, ``balanced_accuracy``, ``accuracy``,
    ``per_class`` (list of dicts), and ``confusion_matrix`` (nested list).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    class_names = list(class_names) if class_names is not None else config.CLASS_NAMES[:num_classes]
    labels = list(range(num_classes))

    if _HAS_SK:
        macro_f1 = float(_sk_f1(y_true, y_pred, labels=labels, average="macro", zero_division=0))
        bal_acc = float(_sk_bal_acc(y_true, y_pred))
        precision, recall, f1, support = _sk_prfs(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
        cm = _sk_cm(y_true, y_pred, labels=labels)
    else:
        cm = confusion(y_true, y_pred, num_classes)
        precision, recall, f1, support = _per_class_prf(cm)
        macro_f1 = float(np.mean(f1))
        present = support > 0
        bal_acc = float(np.mean(recall[present])) if present.any() else 0.0

    accuracy = float((y_true == y_pred).mean()) if len(y_true) else 0.0

    per_class = [
        {
            "class": class_names[i],
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in range(num_classes)
    ]

    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "accuracy": accuracy,
        "per_class": per_class,
        "confusion_matrix": np.asarray(cm).tolist(),
        "n": int(len(y_true)),
    }


def aggregate_cv(fold_metrics: Sequence[Dict]) -> Dict:
    """Aggregate per-fold metric dicts into mean/std for the headline metrics."""
    keys = ("macro_f1", "balanced_accuracy", "accuracy")
    out: Dict = {"n_folds": len(fold_metrics)}
    for k in keys:
        vals = np.array([m[k] for m in fold_metrics], dtype=float)
        out[f"{k}_mean"] = float(vals.mean()) if len(vals) else 0.0
        out[f"{k}_std"] = float(vals.std(ddof=0)) if len(vals) else 0.0
        out[f"{k}_per_fold"] = [float(v) for v in vals]
    return out


def format_report(metrics: Dict, title: str = "metrics") -> str:
    """Pretty multi-line string for logging a single metric bundle."""
    lines = [
        f"== {title} (n={metrics.get('n', '?')}) ==",
        f"  macro-F1          : {metrics['macro_f1']:.4f}",
        f"  balanced accuracy : {metrics['balanced_accuracy']:.4f}",
        f"  accuracy          : {metrics['accuracy']:.4f}",
        "  per-class  precision  recall    f1     support",
    ]
    for pc in metrics["per_class"]:
        lines.append(
            f"    {pc['class']:<9} {pc['precision']:8.3f} {pc['recall']:8.3f} "
            f"{pc['f1']:8.3f} {pc['support']:8d}"
        )
    return "\n".join(lines)
