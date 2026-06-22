"""Frozen-feature extraction: a small protocol, a result bundle, and a cache.

Most DINOv2 experiments reuse the SAME frozen embeddings many times (kNN,
logistic regression, SVM, different heads, ...). Extract once, cache to disk,
then iterate on heads in seconds.

`FeatureBundle` and `FeatureCache` are torch-free (NumPy ``.npz``). The
`extract_features` driver lazy-imports torch and a DataLoader.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from .. import config
from ..data.dataset import Sample


@runtime_checkable
class FeatureExtractor(Protocol):
    """Anything that turns a batch of image tensors into ``[B, D]`` features.

    Backbone wrappers (see ``histo5.backbones``) implement this.
    """

    dim: int

    def embed(self, images):  # images: torch.Tensor [B,3,H,W] -> [B, D]
        ...


@dataclass
class FeatureBundle:
    """Extracted features + aligned labels/filenames + provenance metadata."""

    X: np.ndarray                      # [N, D] float32
    labels: np.ndarray                 # [N] int   (-1 for unlabeled/test)
    filenames: List[str]
    meta: Dict = field(default_factory=dict)

    def __post_init__(self):
        self.X = np.asarray(self.X, dtype=np.float32)
        self.labels = np.asarray(self.labels, dtype=np.int64)
        if len(self.X) != len(self.labels) or len(self.X) != len(self.filenames):
            raise ValueError("X, labels and filenames must have equal length")

    @property
    def dim(self) -> int:
        return int(self.X.shape[1]) if self.X.ndim == 2 else 0

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            X=self.X,
            labels=self.labels,
            filenames=np.array(self.filenames, dtype=object),
            meta=np.array([repr(self.meta)], dtype=object),
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "FeatureBundle":
        d = np.load(Path(path), allow_pickle=True)
        meta = {}
        try:
            meta = eval(str(d["meta"][0]))  # noqa: S307 - trusted, self-written
        except Exception:
            meta = {}
        return cls(
            X=d["X"],
            labels=d["labels"],
            filenames=[str(x) for x in d["filenames"]],
            meta=meta,
        )


class FeatureCache:
    """Directory-backed cache of :class:`FeatureBundle` objects.

    A cache key is a stable tag built from the things that change the features:
    backbone id, transform id, feature type, and an optional split tag.
    """

    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root is not None else config.FEATURES_DIR
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(backbone_id: str, transform_id: str, feature: str,
                 split_tag: str = "all") -> str:
        safe = lambda s: str(s).replace("/", "-").replace(" ", "_")
        return f"{safe(backbone_id)}__{safe(transform_id)}__{safe(feature)}__{safe(split_tag)}"

    def path_for(self, key: str) -> Path:
        return self.root / f"{key}.npz"

    def has(self, key: str) -> bool:
        return self.path_for(key).exists()

    def save(self, key: str, bundle: FeatureBundle) -> Path:
        return bundle.save(self.path_for(key))

    def load(self, key: str) -> FeatureBundle:
        return FeatureBundle.load(self.path_for(key))


def extract_features(
    backbone: FeatureExtractor,
    samples: Sequence[Sample],
    transform,
    *,
    batch_size: int = 64,
    device: str = "cuda",
    num_workers: int = 2,
    meta: Optional[Dict] = None,
) -> FeatureBundle:
    """Run the frozen ``backbone`` over ``samples`` and return a FeatureBundle.

    Lazy-imports torch. ``backbone.embed`` must map a ``[B,3,H,W]`` tensor to a
    ``[B, D]`` tensor; this driver moves data to ``device`` and runs in eval /
    no-grad mode.
    """
    import torch
    from torch.utils.data import DataLoader

    from ..data.dataset import HistoPatchDataset

    ds = HistoPatchDataset(samples, transform=transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    feats: List[np.ndarray] = []
    labels: List[int] = []
    was_training = getattr(backbone, "training", False)
    if hasattr(backbone, "eval"):
        backbone.eval()
    with torch.no_grad():
        for images, y in loader:
            images = images.to(device, non_blocking=True)
            out = backbone.embed(images)
            feats.append(out.detach().float().cpu().numpy())
            labels.extend([int(v) for v in y])
    if was_training and hasattr(backbone, "train"):
        backbone.train()

    X = np.concatenate(feats, axis=0)
    filenames = [s.filename for s in samples]
    return FeatureBundle(X=X, labels=np.asarray(labels), filenames=filenames,
                         meta=meta or {})
