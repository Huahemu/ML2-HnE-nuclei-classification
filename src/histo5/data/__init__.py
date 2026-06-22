"""Data layer: dataset scanning, stratified CV splits, transforms.

`scan_samples`, `make_stratified_kfold`, save/load split helpers are torch-free.
The torch `Dataset` and torchvision transforms lazy-import torch on use.
"""
from .dataset import Sample, scan_samples, load_image, HistoPatchDataset
from .splits import (
    make_stratified_kfold,
    stratified_holdout,
    save_splits,
    load_splits,
)

__all__ = [
    "Sample",
    "scan_samples",
    "load_image",
    "HistoPatchDataset",
    "make_stratified_kfold",
    "stratified_holdout",
    "save_splits",
    "load_splits",
]
