"""histo5 — shared toolkit for the few-shot 5-class histopathology project.

This package holds *approach-agnostic* infrastructure used by every modeling
route (DINOv2, CLIP, LLM+RAG, ...):

    config      paths, class names, normalization constants
    utils       seeding / reproducibility helpers
    data        dataset scanning, stratified CV splits, transforms
    features    frozen-feature extractor protocol + on-disk cache
    backbones   DINOv2 (general + pathology) backbone registry/loaders
    eval        macro-F1 / balanced-accuracy metrics + submission writer

Keep this top-level __init__ light: do NOT import torch-heavy submodules here,
so that `import histo5` (and the torch-free utilities) work without torch.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
