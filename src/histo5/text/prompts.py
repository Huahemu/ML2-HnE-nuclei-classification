"""Prompts, a pathology concept bank, and zero-shot math (all torch-free / numpy).

The provided labels are **anonymized** (``Class_0..4`` carry no semantics), so a
naive CLIP zero-shot classifier has nothing to write in its text prompts. Two
ways out, both supported here:

1. **Identify what each class is.** Embed a curated bank of H&E tissue concepts
   with the model's text tower, embed the 50 images/class with its image tower,
   and match each class prototype to its nearest concept(s)
   (``identify_classes_by_concepts``). This yields a human-readable guess per
   class — useful for prompts, for error analysis, and for the report. It uses
   only the provided images as labels (no external labeled data).

2. **Learn the prompts** (CoOp): keep concept text fixed or learn soft context
   tokens from the 50 examples (training lives in an experiment script; this
   module supplies the templates and the numpy evaluation math).

Everything here is numpy + pure-Python so it unit-tests without torch.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Prompt templates — adapted from CLIP's ImageNet ensembles to histopathology.
# Each has a single ``{}`` slot for a concept phrase.
# --------------------------------------------------------------------------- #
PROMPT_TEMPLATES: List[str] = [
    "a histopathology image of {}.",
    "an H&E stained histopathology image of {}.",
    "a microscopy image showing {}.",
    "a pathology slide of {}.",
    "a tissue patch of {}.",
    "histology showing {}.",
    "a hematoxylin and eosin stained section of {}.",
    "a digital pathology patch containing {}.",
]

# --------------------------------------------------------------------------- #
# Concept bank — candidate tissue / structure phrases for identifying classes.
# Each entry maps a short concept name -> a few synonymous surface phrases.
# Deliberately generic H&E vocabulary (no assumption about the hidden dataset).
# --------------------------------------------------------------------------- #
PATHOLOGY_CONCEPTS: Dict[str, List[str]] = {
    "tumor_epithelium": ["tumor epithelium", "carcinoma cells",
                          "malignant epithelial tissue", "cancer cells"],
    "normal_epithelium": ["normal epithelium", "benign glandular tissue",
                          "normal mucosa"],
    "stroma": ["stroma", "connective tissue stroma", "fibrous stroma"],
    "lymphocytes": ["lymphocytes", "immune cell infiltrate",
                    "dense lymphoid tissue"],
    "smooth_muscle": ["smooth muscle", "muscularis tissue"],
    "adipose": ["adipose tissue", "fat cells"],
    "necrosis": ["necrotic debris", "tissue necrosis"],
    "mucus": ["mucus", "mucin", "mucinous tissue"],
    "blood": ["red blood cells", "blood and erythrocytes"],
    "background": ["empty background", "glass slide background", "no tissue"],
}


def build_prompts(concept_phrases: Sequence[str],
                  templates: Sequence[str] = PROMPT_TEMPLATES) -> List[str]:
    """Cross product of ``templates`` x ``concept_phrases`` -> flat prompt list.

    >>> build_prompts(["stroma"], ["a photo of {}."])
    ['a photo of stroma.']
    """
    out: List[str] = []
    for phrase in concept_phrases:
        for t in templates:
            out.append(t.format(phrase))
    return out


def build_concept_bank(
    concepts: Dict[str, List[str]] = PATHOLOGY_CONCEPTS,
    templates: Sequence[str] = PROMPT_TEMPLATES,
) -> Tuple[List[str], List[List[str]]]:
    """Return ``(concept_names, prompts_per_concept)`` ready for a text tower.

    ``prompts_per_concept[i]`` are all prompts for ``concept_names[i]`` (every
    synonym x every template); embed + average them to get one vector/concept.
    """
    names = list(concepts.keys())
    prompts_per_concept = [build_prompts(concepts[n], templates) for n in names]
    return names, prompts_per_concept


# --------------------------------------------------------------------------- #
# Numpy zero-shot / prototype math
# --------------------------------------------------------------------------- #
def l2_normalize(X: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=axis, keepdims=True)
    return X / np.maximum(n, eps)


def class_prototypes(image_feats: np.ndarray, labels: Sequence[int],
                     num_classes: int) -> np.ndarray:
    """Mean (then L2-normalized) image embedding per class -> ``[C, D]``.

    Classes with no samples get a zero row.
    """
    image_feats = np.asarray(image_feats, dtype=np.float32)
    labels = np.asarray(labels)
    D = image_feats.shape[1]
    proto = np.zeros((num_classes, D), dtype=np.float32)
    for c in range(num_classes):
        m = labels == c
        if m.any():
            proto[c] = image_feats[m].mean(axis=0)
    return l2_normalize(proto, axis=1)


def zeroshot_logits(image_feats: np.ndarray, class_weights: np.ndarray,
                    logit_scale: float = 100.0) -> np.ndarray:
    """Cosine-similarity logits ``[N, C]`` = scale * (img . class_weightsᵀ).

    Both inputs are L2-normalized first, so this is a scaled cosine similarity
    exactly as CLIP scores zero-shot classification.
    """
    img = l2_normalize(image_feats, axis=1)
    w = l2_normalize(class_weights, axis=1)
    return logit_scale * (img @ w.T)


def identify_classes_by_concepts(
    class_protos: np.ndarray,
    concept_feats: np.ndarray,
    concept_names: Sequence[str],
    topk: int = 3,
) -> List[List[Tuple[str, float]]]:
    """For each class prototype, rank concept vectors by cosine similarity.

    Returns, per class, a list of ``(concept_name, similarity)`` of length
    ``topk`` (best first). This is how we *guess the semantic identity* of each
    anonymized ``Class_X`` from the 50 labeled images alone.
    """
    protos = l2_normalize(class_protos, axis=1)
    cfeats = l2_normalize(concept_feats, axis=1)
    sims = protos @ cfeats.T                       # [C, K]
    names = list(concept_names)
    out: List[List[Tuple[str, float]]] = []
    for row in sims:
        order = np.argsort(-row)[:topk]
        out.append([(names[j], float(row[j])) for j in order])
    return out
