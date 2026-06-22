"""Persist & load the *de-anonymized* semantic names for each ``Class_X``.

The labels in this task are anonymized (``Class_0..4`` carry no meaning). The
concept-retrieval step (``experiments/mllm_01_clip_probe.py --identify``) guesses
a histology concept for each class from the 250 labeled images alone. We persist
that guess to ``config.SEMANTICS_PATH`` so every downstream generative-route
script (zero-shot, QLoRA SFT, RAG/ICL) can substitute strong text for the empty
``Class_X`` placeholder — which is the single biggest lever for prompt quality.

Torch-free (json + stdlib only).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .. import config


def save_semantics(
    semantic_names: Sequence[str],
    *,
    backbone: str = "",
    ranked: Optional[List[List]] = None,
    path: Optional[Path] = None,
) -> Path:
    """Write the per-class semantic guess to JSON.

    Parameters
    ----------
    semantic_names:
        One human-readable phrase per class, aligned to ``config.CLASS_NAMES``
        (index i describes ``Class_i``). E.g. ``["tumor epithelium", "stroma",
        "lymphocytes", "necrosis", "adipose"]``.
    backbone:
        Which CLIP backbone produced the guess (provenance for the report).
    ranked:
        Optional full top-k ``[[ (concept, score), ... ], ... ]`` per class.
    """
    path = Path(path) if path is not None else config.SEMANTICS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(semantic_names) != config.NUM_CLASSES:
        raise ValueError(
            f"expected {config.NUM_CLASSES} semantic names, got {len(semantic_names)}")
    payload: Dict = {
        "class_names": config.CLASS_NAMES,
        "semantic_names": [str(s) for s in semantic_names],
        "mapping": {config.CLASS_NAMES[i]: str(semantic_names[i])
                    for i in range(config.NUM_CLASSES)},
        "backbone": backbone,
        "ranked": ranked or [],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    return path


def load_semantics(path: Optional[Path] = None) -> Optional[Dict]:
    """Load the persisted semantics dict, or ``None`` if it does not exist."""
    path = Path(path) if path is not None else config.SEMANTICS_PATH
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def semantic_names(
    path: Optional[Path] = None,
    fallback: Optional[Sequence[str]] = None,
) -> List[str]:
    """Return the 5 semantic phrases if available, else ``fallback``/``Class_X``.

    Use this anywhere you build a prompt: it gracefully degrades to the
    anonymized class names when de-anonymization has not been run yet.
    """
    data = load_semantics(path)
    if data and data.get("semantic_names"):
        return list(data["semantic_names"])
    if fallback is not None:
        return list(fallback)
    return list(config.CLASS_NAMES)
