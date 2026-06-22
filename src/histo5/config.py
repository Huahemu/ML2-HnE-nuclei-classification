"""Project-wide configuration: paths, class names, normalization constants.

Torch-free. Paths are resolved relative to the repository root (two levels up
from this file: ``<repo>/src/histo5/config.py``) and can be overridden with
environment variables, which is handy when train/test data live elsewhere.

Env overrides:
    ML2_REPO_ROOT   -> repository root
    ML2_DATA_RAW    -> labeled training data root (the Class_* folders)
    ML2_TEST_DIR    -> test images directory (released separately)
    ML2_ARTIFACTS   -> root for splits/features/outputs
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
_THIS = Path(__file__).resolve()
REPO_ROOT = Path(os.environ.get("ML2_REPO_ROOT", _THIS.parents[2]))

# Labeled few-shot training data: <root>/datasets/raw/Class_{0..4}/*.png
DATA_RAW = Path(os.environ.get("ML2_DATA_RAW", REPO_ROOT / "datasets" / "raw"))

# Test images (released later); a sensible default location.
TEST_DIR = Path(os.environ.get("ML2_TEST_DIR", REPO_ROOT / "datasets" / "test"))

# Generated artifacts (git-ignored).
ARTIFACTS = Path(os.environ.get("ML2_ARTIFACTS", REPO_ROOT / "artifacts"))
SPLITS_DIR = ARTIFACTS / "splits"
FEATURES_DIR = ARTIFACTS / "features"
OUTPUTS_DIR = ARTIFACTS / "outputs"      # predictions, logs, figures
SUBMISSIONS_DIR = REPO_ROOT / "submissions"

# Model weights live under <repo>/models (HF cache layout: models/hub). Trained
# adapters / heads (LoRA, CoOp ctx, ...) are persisted under models/finetuned.
# Everything is repo-relative so the project is portable between Windows and the
# Linux GPU box (override with ML2_MODELS if weights live on another disk).
MODELS_DIR = Path(os.environ.get("ML2_MODELS", REPO_ROOT / "models"))
HF_HUB_CACHE_DIR = MODELS_DIR / "hub"
FINETUNED_DIR = MODELS_DIR / "finetuned"

# De-anonymized semantic class names (written by mllm_01 --identify) and the
# per-method out-of-fold probability store consumed by the ensemble script.
SEMANTICS_PATH = OUTPUTS_DIR / "semantics.json"
OOF_DIR = OUTPUTS_DIR / "oof"

# --------------------------------------------------------------------------- #
# Classes
# --------------------------------------------------------------------------- #
NUM_CLASSES = 5
CLASS_NAMES = [f"Class_{i}" for i in range(NUM_CLASSES)]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: name for i, name in enumerate(CLASS_NAMES)}

# --------------------------------------------------------------------------- #
# Image / normalization
# --------------------------------------------------------------------------- #
RAW_IMAGE_SIZE = 32          # native size of every patch (H == W == 32)

# DINOv2 (and all ImageNet-pretrained ViTs) expect ImageNet statistics.
# Match the *pretraining* normalization; do NOT use dataset-specific stats here.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# CLIP / OpenCLIP image normalization (OpenAI stats). Most CLIP-family models —
# including the pathology ones (PLIP, CONCH, QuiltNet, BiomedCLIP) — expect these
# rather than ImageNet stats. Always prefer the values reported by the loaded
# model's own preprocessor when available; these are the standard fallback.
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# Empirical stats of THIS dataset (for reference / stain-norm experiments only;
# H&E patches skew pink/purple). Not used to normalize DINOv2 inputs.
DATASET_MEAN = (0.6688, 0.4792, 0.7145)
DATASET_STD = (0.2066, 0.2323, 0.1590)

# ViT patch size -> input edge must be a multiple of 14.
PATCH_SIZE = 14
DEFAULT_INPUT_SIZE = 224     # 16x16 patches; matches DINOv2 default
ALT_INPUT_SIZE = 112         # 8x8 patches; cheaper resolution-ablation option

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
DEFAULT_SEED = 42
DEFAULT_N_SPLITS = 5


def ensure_dirs() -> None:
    """Create the artifact directories if they do not yet exist."""
    for d in (ARTIFACTS, SPLITS_DIR, FEATURES_DIR, OUTPUTS_DIR, SUBMISSIONS_DIR,
              MODELS_DIR, HF_HUB_CACHE_DIR, FINETUNED_DIR, OOF_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)


def setup_hf_cache() -> Path:
    """Point the HuggingFace cache at ``<repo>/models`` (relative & portable).

    Call this at the top of any script that downloads/loads HF weights so that
    *all* model files land under the repo's ``models/`` directory (matching the
    existing DINOv2 layout ``models/hub/models--...``) instead of ``~/.cache``.
    Respects an already-set ``HF_ENDPOINT`` (e.g. the China mirror
    ``https://hf-mirror.com``) — it never overrides what the user exported.
    Returns the models directory.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    HF_HUB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(MODELS_DIR))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_HUB_CACHE_DIR))
    os.environ.setdefault("HF_HUB_CACHE", str(HF_HUB_CACHE_DIR))
    return MODELS_DIR


def summary() -> str:
    """Human-readable view of the resolved configuration (for logs)."""
    return (
        f"REPO_ROOT   = {REPO_ROOT}\n"
        f"DATA_RAW    = {DATA_RAW}  (exists={Path(DATA_RAW).exists()})\n"
        f"TEST_DIR    = {TEST_DIR}  (exists={Path(TEST_DIR).exists()})\n"
        f"ARTIFACTS   = {ARTIFACTS}\n"
        f"CLASSES     = {CLASS_NAMES}\n"
        f"NORM(mean)  = {IMAGENET_MEAN}\n"
    )
