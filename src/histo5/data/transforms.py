"""Image transforms / augmentation presets (torchvision; lazy-imported).

Resolution handling (plan §3): 32x32 patches are upsampled with **bicubic** to a
multiple of 14 (default 224, alt 112) and normalized with **ImageNet** stats to
match DINOv2 pretraining.

Augmentation presets are **histology-aware** (plan §0, §4): flips in both axes
and rotations are label-preserving for tissue, while colour ops are kept mild
because H&E stain colour is diagnostic.

Each builder pairs with a short ``transform_id`` string so feature caches and
experiment logs can record exactly which preprocessing produced them.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .. import config


def transform_id(size: int, aug: str) -> str:
    """Stable tag describing a transform, e.g. ``r224_eval`` / ``r224_medium``."""
    return f"r{size}_{aug}"


class ReinhardStainNorm:
    """Reinhard color normalization in LAB space (PIL -> PIL).

    Removes inter-slide H&E **staining variation** by matching each patch's LAB
    channel mean/std to a fixed reference. The 5 classes here differ in texture,
    not gross colour, so standardizing stain lets the encoder focus on structure.
    Uses PIL's built-in LAB conversion (no extra dependency).
    """

    def __init__(self, ref_mean, ref_std):
        self.m = np.asarray(ref_mean, np.float32)
        self.s = np.asarray(ref_std, np.float32)

    def __call__(self, im):
        from PIL import Image
        lab = np.asarray(im.convert("LAB"), np.float32)
        flat = lab.reshape(-1, 3)
        m = flat.mean(0)
        s = flat.std(0) + 1e-6
        lab = (lab - m) / s * self.s + self.m
        return Image.fromarray(np.clip(lab, 0, 255).astype(np.uint8), "LAB").convert("RGB")


def compute_stain_reference(pil_list):
    """Average LAB mean/std across images -> reference for :class:`ReinhardStainNorm`."""
    ms, ss = [], []
    for im in pil_list:
        lab = np.asarray(im.convert("LAB"), np.float32).reshape(-1, 3)
        ms.append(lab.mean(0)); ss.append(lab.std(0))
    return np.mean(ms, 0).tolist(), np.mean(ss, 0).tolist()


def build_eval_transform(
    size: int = config.DEFAULT_INPUT_SIZE,
    mean: Tuple[float, float, float] = config.IMAGENET_MEAN,
    std: Tuple[float, float, float] = config.IMAGENET_STD,
    stain: Optional[object] = None,
):
    """Deterministic eval/inference transform: (stain) -> resize -> tensor -> normalize."""
    from torchvision import transforms as T
    from torchvision.transforms import InterpolationMode

    pre = [stain] if stain is not None else []
    return T.Compose(pre + [
        T.Resize((size, size), interpolation=InterpolationMode.BICUBIC, antialias=True),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


def build_train_transform(
    size: int = config.DEFAULT_INPUT_SIZE,
    aug: str = "light",
    mean: Tuple[float, float, float] = config.IMAGENET_MEAN,
    std: Tuple[float, float, float] = config.IMAGENET_STD,
    stain: Optional[object] = None,
):
    """Training transform at one of five augmentation strengths.

    ``aug`` in {``"none"``, ``"light"``, ``"gentle"``, ``"gentle_plus"``, ``"medium"``}:
      * none        - same as eval (resize/normalize only)
      * light       - + H/V flips + 90-degree rotations  (safe for tissue)
      * gentle      - + H/V flips + +/-15-degree continuous rotation + weak ColorJitter
                     (friend-v02 augmentation; mild but continuous rotation)
      * gentle_plus - + {0,90,180,270} discrete rotation + H/V flips
                     + additional +/-15° continuous rotation + weak ColorJitter
                     (strongest structure-preserving augmentation)
      * medium      - + arbitrary rotation, mild colour jitter, gentle RandomResizedCrop
    """
    from torchvision import transforms as T
    from torchvision.transforms import InterpolationMode

    bicubic = InterpolationMode.BICUBIC
    norm = [T.ToTensor(), T.Normalize(mean, std)]

    if aug == "none":
        pre = [T.Resize((size, size), interpolation=bicubic, antialias=True)]
    elif aug == "light":
        pre = [
            T.Resize((size, size), interpolation=bicubic, antialias=True),
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.5),
            T.RandomChoice([
                T.RandomRotation((0, 0)),
                T.RandomRotation((90, 90)),
                T.RandomRotation((180, 180)),
                T.RandomRotation((270, 270)),
            ]),
        ]
    elif aug == "gentle":
        # Friend-v02 augmentation: continuous +/-15° rotation + weak jitter
        pre = [
            T.Resize((size, size), interpolation=bicubic, antialias=True),
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.5),
            T.RandomRotation(15, interpolation=bicubic),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
        ]
    elif aug == "gentle_plus":
        # Strongest structure-preserving: discrete 90° + flip + additional ±15° + jitter
        pre = [
            T.Resize((size, size), interpolation=bicubic, antialias=True),
            T.RandomChoice([
                T.RandomRotation((0, 0)),
                T.RandomRotation((90, 90)),
                T.RandomRotation((180, 180)),
                T.RandomRotation((270, 270)),
            ]),
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.5),
            T.RandomRotation(15, interpolation=bicubic),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
        ]
    elif aug == "medium":
        pre = [
            T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1),
                                interpolation=bicubic, antialias=True),
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.5),
            T.RandomRotation(180, interpolation=bicubic),
            # Mild: stain colour carries signal, so keep jitter small.
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
        ]
    else:
        raise ValueError(f"unknown aug preset: {aug!r}")

    stain_pre = [stain] if stain is not None else []
    return T.Compose(stain_pre + pre + norm)
