"""Write and validate ``submission.csv``.

Required format (with header)::

    filename,label
    test_00001.png,Class_3
    test_00002.png,Class_0
    ...

``label`` is the class *name* (``Class_X``), not the integer index.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from .. import config

LabelLike = Union[int, str]


def _to_class_name(label: LabelLike, class_names: Sequence[str]) -> str:
    """Coerce an int index or a string into a validated ``Class_X`` name."""
    if isinstance(label, str):
        name = label
    else:
        i = int(label)
        if not (0 <= i < len(class_names)):
            raise ValueError(f"label index {i} out of range [0,{len(class_names)})")
        name = class_names[i]
    if name not in class_names:
        raise ValueError(f"label {name!r} not in {list(class_names)}")
    return name


def write_submission(
    filenames: Sequence[str],
    labels: Sequence[LabelLike],
    path: Union[str, Path],
    class_names: Optional[Sequence[str]] = None,
) -> Path:
    """Write a submission CSV. ``labels`` may be ints or ``Class_X`` strings.

    Returns the written path. Raises on length mismatch or invalid labels.
    """
    class_names = list(class_names) if class_names is not None else config.CLASS_NAMES
    if len(filenames) != len(labels):
        raise ValueError(f"filenames ({len(filenames)}) != labels ({len(labels)})")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "label"])
        for fn, lab in zip(filenames, labels):
            w.writerow([str(fn), _to_class_name(lab, class_names)])
    return path


def validate_submission(
    path: Union[str, Path],
    expected_filenames: Optional[Sequence[str]] = None,
    class_names: Optional[Sequence[str]] = None,
) -> Dict:
    """Validate a submission file's structure and contents.

    Checks: exact header ``filename,label``; every label is a known class;
    no duplicate filenames; (optionally) the filename set matches
    ``expected_filenames`` exactly.

    Returns a report dict ``{"ok": bool, "n_rows": int, "errors": [...],
    "label_counts": {...}}``.
    """
    class_names = set(class_names) if class_names is not None else set(config.CLASS_NAMES)
    path = Path(path)
    errors: List[str] = []
    rows: List[List[str]] = []

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = [r for r in reader if r]  # drop blank lines

    if not rows:
        return {"ok": False, "n_rows": 0, "errors": ["file is empty"], "label_counts": {}}

    header = [c.strip() for c in rows[0]]
    if header != ["filename", "label"]:
        errors.append(f"header is {header}, expected ['filename', 'label']")

    seen = set()
    counts: Dict[str, int] = {}
    data = rows[1:]
    for ln, r in enumerate(data, start=2):
        if len(r) != 2:
            errors.append(f"line {ln}: expected 2 fields, got {len(r)}")
            continue
        fn, lab = r[0].strip(), r[1].strip()
        if lab not in class_names:
            errors.append(f"line {ln}: invalid label {lab!r}")
        if fn in seen:
            errors.append(f"line {ln}: duplicate filename {fn!r}")
        seen.add(fn)
        counts[lab] = counts.get(lab, 0) + 1

    if expected_filenames is not None:
        exp = set(expected_filenames)
        missing = exp - seen
        extra = seen - exp
        if missing:
            errors.append(f"{len(missing)} expected filenames missing (e.g. {sorted(missing)[:3]})")
        if extra:
            errors.append(f"{len(extra)} unexpected filenames (e.g. {sorted(extra)[:3]})")

    return {
        "ok": len(errors) == 0,
        "n_rows": len(data),
        "errors": errors,
        "label_counts": counts,
    }
