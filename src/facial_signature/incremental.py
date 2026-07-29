"""Incremental-value analyses.

Change in explained variance (in-sample, continuous outcome) and change in AUROC
(cross-validated, binary outcome) when the FSS is added to a base model. These are
distinct estimands and are not expected to agree.

This module is a documented namespace over :mod:`facial_signature.core`; it
re-exports, and does not reimplement, the functions listed in ``__all__``.
"""

from facial_signature.core import (  # noqa: F401
    loso_classify,
    loso_regress,
    load_breathe,
    load_psopt,
    breathe_randomization,
)

__all__ = [
    "loso_classify",
    "loso_regress",
    "load_breathe",
    "load_psopt",
    "breathe_randomization",
]
