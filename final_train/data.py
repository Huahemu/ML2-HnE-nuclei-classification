"""Dataset utilities shared by make_splits / train_lora / self_train / infer_lora.

Layout expected:
  <train_dir>/Class_0/*.png ... Class_4/*.png   (labeled)
  <test_dir>/*.png                              (flat, unlabeled)
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

CLASS_NAMES: List[str] = [f"Class_{i}" for i in range(5)]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASS_NAMES)}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def build_transform(image_size: int = 224, train: bool = False) -> T.Compose:
    """Build eval or train transform (used by features.py extract())."""
    if train:
        return T.Compose([
            T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(image_size),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomApply([T.RandomRotation(15, interpolation=T.InterpolationMode.BICUBIC)], p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def list_train_samples(train_dir) -> Tuple[List[str], np.ndarray]:
    """Scan ``train_dir/Class_X/*.png`` -> (paths, labels)."""
    train_dir = Path(train_dir)
    paths: List[str] = []
    labels: List[int] = []
    for c in CLASS_NAMES:
        cdir = train_dir / c
        if not cdir.is_dir():
            continue
        for f in sorted(cdir.glob("*.png")):
            paths.append(str(f))
            labels.append(CLASS_TO_IDX[c])
    return paths, np.asarray(labels, dtype=np.int64)


def list_test_samples(test_dir) -> List[str]:
    """Flat directory of unlabeled test images -> sorted list of paths."""
    return [str(f) for f in sorted(Path(test_dir).glob("*.png"))]


class ImagePathDataset(Dataset):
    """Returns ``(image_tensor, label_int)`` if labels given, else
    ``(image_tensor, filename_str)``."""

    def __init__(self, paths, labels: Optional[np.ndarray], transform):
        self.paths = list(paths)
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        x = self.transform(img)
        if self.labels is not None:
            return x, int(self.labels[i])
        return x, Path(self.paths[i]).name
