"""Out-of-fold (OOF) + test probability store for cross-method ensembling.

Every method in the multimodal route (CLIP zero-shot, CLIP linear probe, CoOp,
VLM QLoRA, RAG/ICL) can dump two things here:

* ``oof_probs``  : ``[N, C]`` validation-fold (out-of-fold) class probabilities
  for the 250 labeled images, aligned to ``filenames`` (canonical scan order).
* ``test_probs`` : optional ``[M, C]`` probabilities for the released test set,
  aligned to ``test_filenames``.

The ensemble script (``experiments/mllm_05_ensemble.py``) loads every saved
method, aligns them **by filename**, weights by each method's OOF macro-F1, and
writes the final ``submission.csv``. Storing OOF probs (not just labels) is what
makes proper probability averaging + prior correction possible.

Torch-free (numpy ``.npz`` only).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import config


def _safe(name: str) -> str:
    return str(name).replace("/", "-").replace(" ", "_")


def save_oof(
    method: str,
    *,
    oof_probs: np.ndarray,
    labels: Sequence[int],
    filenames: Sequence[str],
    test_probs: Optional[np.ndarray] = None,
    test_filenames: Optional[Sequence[str]] = None,
    meta: Optional[Dict] = None,
    oof_dir: Optional[Path] = None,
) -> Path:
    """Persist one method's OOF (and optional test) probabilities to ``OOF_DIR``."""
    oof_dir = Path(oof_dir) if oof_dir is not None else config.OOF_DIR
    oof_dir.mkdir(parents=True, exist_ok=True)

    oof_probs = np.asarray(oof_probs, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    filenames = [str(f) for f in filenames]
    if not (len(oof_probs) == len(labels) == len(filenames)):
        raise ValueError("oof_probs, labels, filenames must have equal length")

    path = oof_dir / f"{_safe(method)}.npz"
    arrays = dict(
        method=np.array([method], dtype=object),
        oof_probs=oof_probs,
        labels=labels,
        filenames=np.array(filenames, dtype=object),
        meta=np.array([repr(meta or {})], dtype=object),
    )
    if test_probs is not None and test_filenames is not None:
        arrays["test_probs"] = np.asarray(test_probs, dtype=np.float32)
        arrays["test_filenames"] = np.array([str(f) for f in test_filenames],
                                            dtype=object)
    np.savez_compressed(path, **arrays)
    return path


def load_oof(path: Path) -> Dict:
    """Load one ``.npz`` OOF record into a plain dict."""
    d = np.load(Path(path), allow_pickle=True)
    out: Dict = {
        "method": str(d["method"][0]),
        "oof_probs": d["oof_probs"],
        "labels": d["labels"],
        "filenames": [str(x) for x in d["filenames"]],
    }
    try:
        out["meta"] = eval(str(d["meta"][0]))  # noqa: S307 - trusted self-written
    except Exception:
        out["meta"] = {}
    if "test_probs" in d.files:
        out["test_probs"] = d["test_probs"]
        out["test_filenames"] = [str(x) for x in d["test_filenames"]]
    return out


def list_oof(oof_dir: Optional[Path] = None) -> List[Path]:
    """Return all saved OOF ``.npz`` files under ``OOF_DIR``."""
    oof_dir = Path(oof_dir) if oof_dir is not None else config.OOF_DIR
    if not oof_dir.exists():
        return []
    return sorted(oof_dir.glob("*.npz"))


def align_by_filename(
    filenames: Sequence[str],
    probs: np.ndarray,
    target_filenames: Sequence[str],
) -> np.ndarray:
    """Reorder ``probs`` (rows keyed by ``filenames``) to match ``target_filenames``.

    Rows whose filename is absent get a uniform distribution (so a method that
    only predicted part of the set degrades gracefully in the average).
    """
    probs = np.asarray(probs, dtype=np.float32)
    C = probs.shape[1]
    idx = {f: i for i, f in enumerate(filenames)}
    out = np.full((len(target_filenames), C), 1.0 / C, dtype=np.float32)
    for r, f in enumerate(target_filenames):
        if f in idx:
            out[r] = probs[idx[f]]
    return out
