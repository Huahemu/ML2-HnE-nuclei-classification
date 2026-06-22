"""Stratified cross-validation splits for the 250-image few-shot set.

Pure NumPy — no scikit-learn, no torch — so it is deterministic and testable
anywhere. With 50 images/class and ``n_splits=5`` each fold holds exactly
10 images/class for validation (round-robin assignment guarantees balance).

Design rule (see plan §6): build the split ONCE, persist it to disk, and have
every method (linear probe, LoRA, VPT, ...) read the SAME split so results are
directly comparable and fully reproducible.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import config
from .dataset import Sample


def make_stratified_kfold(
    labels: Sequence[int],
    n_splits: int = config.DEFAULT_N_SPLITS,
    seed: int = config.DEFAULT_SEED,
    shuffle: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return ``n_splits`` (train_idx, val_idx) pairs, stratified by label.

    Within each class the indices are shuffled (seeded) and dealt round-robin
    into the folds, giving near-equal class counts per fold.
    """
    labels = np.asarray(labels)
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    rng = np.random.default_rng(seed)
    fold_of = np.full(len(labels), -1, dtype=int)

    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if shuffle:
            rng.shuffle(idx)
        for j, i in enumerate(idx):
            fold_of[i] = j % n_splits

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_splits):
        val = np.where(fold_of == f)[0]
        train = np.where(fold_of != f)[0]
        splits.append((train, val))
    return splits


def stratified_holdout(
    labels: Sequence[int],
    val_per_class: int = 10,
    seed: int = config.DEFAULT_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """A single stratified train/val holdout with ``val_per_class`` per class."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    val_parts, train_parts = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        val_parts.append(idx[:val_per_class])
        train_parts.append(idx[val_per_class:])
    val = np.sort(np.concatenate(val_parts))
    train = np.sort(np.concatenate(train_parts))
    return train, val


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_splits(
    samples: Sequence[Sample],
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    path: Path,
    *,
    n_splits: int,
    seed: int,
) -> Path:
    """Serialize splits + the sample manifest to JSON for full reproducibility."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict = {
        "n_splits": int(n_splits),
        "seed": int(seed),
        "num_samples": len(samples),
        "class_names": config.CLASS_NAMES,
        "samples": [
            {"index": i, "filename": s.filename, "label": s.label,
             "class_name": s.class_name, "path": s.path}
            for i, s in enumerate(samples)
        ],
        "folds": [
            {"fold": f, "train": [int(x) for x in tr], "val": [int(x) for x in va]}
            for f, (tr, va) in enumerate(splits)
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _rebase_path(stored_path: str) -> str:
    """Fix paths baked on a different machine / OS.

    ``scan_samples`` stores ``resolve()`` paths in the split JSON.  When the
    split file is copied to another machine those absolute paths break.  We
    re-derive the absolute path from the filename and class_name which are
    always relative and portable.
    """
    p = Path(stored_path)
    # If path already exists on this machine, keep it
    if p.exists():
        return stored_path

    # Normalize separators so Windows paths (backslash) are parseable on Linux.
    # On Linux, Path('F:\\foo\\Class_0\\img.png') is treated as a single
    # relative component and .parts never splits — we fix that here.
    normalized = stored_path.replace("\\", "/")
    parts = normalized.split("/")

    # Look for Class_X pattern in path parts
    for i, part in enumerate(parts):
        if part.startswith("Class_") and i + 1 < len(parts):
            class_name = part
            filename = parts[i + 1]
            new_path = config.DATA_RAW / class_name / filename
            if new_path.exists():
                return str(new_path)

    # Last resort: try relative to REPO_ROOT
    try:
        idx = normalized.find("ML_2_final")
        if idx >= 0:
            rel = normalized[idx + len("ML_2_final"):]
            rel = rel.lstrip("/")
            candidate = config.REPO_ROOT / rel
            if candidate.exists():
                return str(candidate)
    except Exception:
        pass
    return stored_path  # give up, return original


def load_splits(path: Path) -> Tuple[List[Sample], List[Tuple[np.ndarray, np.ndarray]], Dict]:
    """Inverse of :func:`save_splits`. Returns (samples, splits, meta).

    Paths stored on a different machine are automatically re-based to
    ``config.DATA_RAW`` on the current machine.
    """
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = [
        Sample(_rebase_path(s["path"]), s["filename"], int(s["label"]), s["class_name"])
        for s in payload["samples"]
    ]
    splits = [
        (np.asarray(fd["train"], dtype=int), np.asarray(fd["val"], dtype=int))
        for fd in payload["folds"]
    ]
    meta = {k: payload[k] for k in ("n_splits", "seed", "num_samples", "class_names")}
    return samples, splits, meta


def default_split_path(n_splits: int, seed: int) -> Path:
    """Canonical filename for a CV split, under ``config.SPLITS_DIR``."""
    return config.SPLITS_DIR / f"cv_{n_splits}fold_seed{seed}.json"
