"""Dataset scanning and loading.

`scan_samples` / `load_image` are torch-free (PIL + stdlib only) so they can be
used and tested without PyTorch. `HistoPatchDataset` is a thin
``torch.utils.data.Dataset`` that lazy-imports torch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from .. import config


@dataclass(frozen=True)
class Sample:
    """One image sample.

    Attributes
    ----------
    path:        absolute path to the image file
    filename:    basename (e.g. ``Class_0_001.png`` or ``test_00001.png``)
    label:       integer class index, or ``-1`` if unknown (test set)
    class_name:  ``Class_X`` string, or ``""`` if unknown
    """
    path: str
    filename: str
    label: int
    class_name: str


_IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def scan_samples(
    root: Optional[Path] = None,
    class_names: Optional[Sequence[str]] = None,
) -> List[Sample]:
    """Scan a ``root/Class_X/*.png`` directory into a deterministic sample list.

    Samples are sorted by (class index, filename) so the ordering is stable
    across machines — important for reproducible splits and feature caches.

    Parameters
    ----------
    root:
        Directory containing the ``Class_*`` subfolders. Defaults to
        ``config.DATA_RAW``.
    class_names:
        Class folder names. Defaults to ``config.CLASS_NAMES``.
    """
    root = Path(root) if root is not None else config.DATA_RAW
    class_names = list(class_names) if class_names is not None else config.CLASS_NAMES
    if not root.exists():
        raise FileNotFoundError(f"Data root does not exist: {root}")

    samples: List[Sample] = []
    for idx, cname in enumerate(class_names):
        cdir = root / cname
        if not cdir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {cdir}")
        files = sorted(
            p for p in cdir.iterdir()
            if p.is_file() and p.suffix.lower() in _IMG_EXTS
        )
        for p in files:
            samples.append(
                Sample(str(p), p.name, idx, cname)
            )
    return samples


def scan_test_dir(root: Optional[Path] = None) -> List[Sample]:
    """Scan a flat directory of unlabeled test images (``label = -1``).

    Sorted by filename for stable ordering.
    """
    root = Path(root) if root is not None else config.TEST_DIR
    if not root.exists():
        raise FileNotFoundError(f"Test dir does not exist: {root}")
    files = sorted(
        p for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in _IMG_EXTS
    )
    return [Sample(str(p.resolve()), p.name, -1, "") for p in files]


def labels_of(samples: Sequence[Sample]) -> List[int]:
    """Return the list of integer labels for a sample sequence."""
    return [s.label for s in samples]


def load_image(path: str):
    """Load an image as an RGB ``PIL.Image`` (torch-free)."""
    from PIL import Image

    with Image.open(path) as im:
        return im.convert("RGB")


class HistoPatchDataset:
    """``torch.utils.data.Dataset`` over a list of :class:`Sample`.

    Lazy-imports torch so this module stays importable without it. Returns
    ``(image_tensor, label)`` when a transform is given, else ``(PIL, label)``.

    Parameters
    ----------
    samples:    list of :class:`Sample`
    transform:  optional callable applied to the PIL image
    indices:    optional subset of indices into ``samples`` (e.g. a CV fold)
    """

    def __init__(
        self,
        samples: Sequence[Sample],
        transform: Optional[Callable] = None,
        indices: Optional[Sequence[int]] = None,
    ):
        # Make HistoPatchDataset usable only where torch exists.
        import torch.utils.data as _tud  # noqa: F401  (validates availability)

        self.samples = list(samples)
        self.transform = transform
        self.indices = list(indices) if indices is not None else list(range(len(self.samples)))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        s = self.samples[self.indices[i]]
        img = load_image(s.path)
        if self.transform is not None:
            img = self.transform(img)
        return img, s.label
