"""Reproducibility helpers."""
from __future__ import annotations

import os
import random


def set_seed(seed: int = 42, deterministic_torch: bool = True) -> int:
    """Seed Python, NumPy and (if installed) PyTorch RNGs.

    Torch is imported lazily so this works in environments without it.

    Parameters
    ----------
    seed:
        The seed value.
    deterministic_torch:
        If True and torch is available, request deterministic cuDNN behaviour.

    Returns
    -------
    int
        The seed that was set (handy for logging).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:  # NumPy is a hard dependency, but guard anyway.
        import numpy as np

        np.random.seed(seed)
    except Exception:  # pragma: no cover
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        # torch not installed -> fine for the torch-free utilities.
        pass

    return seed
