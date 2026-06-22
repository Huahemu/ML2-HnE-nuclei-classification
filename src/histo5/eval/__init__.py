"""Evaluation: metrics (macro-F1 / balanced accuracy) and submission I/O."""
from .metrics import compute_metrics, aggregate_cv, format_report
from .submission import write_submission, validate_submission
from .oof import save_oof, load_oof, list_oof, align_by_filename

__all__ = [
    "compute_metrics",
    "aggregate_cv",
    "format_report",
    "write_submission",
    "validate_submission",
    "save_oof",
    "load_oof",
    "list_oof",
    "align_by_filename",
]
