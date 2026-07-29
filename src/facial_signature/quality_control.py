"""Channel-level quality control.

Removes the three head-pose channels and near-constant AU channels (AU11),
reducing 2,208 candidates to 1,824 eligible features.

This module is a documented namespace over :mod:`facial_signature.core`; it
re-exports, and does not reimplement, the functions listed in ``__all__``.
"""

from facial_signature.core import (  # noqa: F401
    qc_filter,
    feature_au,
    is_pose,
    degenerate_aus,
    QC_RANGE_THRESH,
)

__all__ = [
    "qc_filter",
    "feature_au",
    "is_pose",
    "degenerate_aus",
    "QC_RANGE_THRESH",
]
