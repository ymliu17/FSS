"""Data loading for both cohorts.

All paths resolve through :mod:`facial_signature.config`. None of the input
files is distributed with this repository.

This module is a documented namespace over :mod:`facial_signature.core`; it
re-exports, and does not reimplement, the functions listed in ``__all__``.
"""

from facial_signature.core import (  # noqa: F401
    load_breathe,
    load_psopt,
    common_candidates,
    BREATHE_SIG,
    BREATHE_WINDOWS,
    PSOPT_SIG,
    PSOPT_WINDOWS,
    EF_LABELS,
    EM_LABELS,
    PSOPT_LABELS,
    BREATHE_MERGED,
)

__all__ = [
    "load_breathe",
    "load_psopt",
    "common_candidates",
    "BREATHE_SIG",
    "BREATHE_WINDOWS",
    "PSOPT_SIG",
    "PSOPT_WINDOWS",
    "EF_LABELS",
    "EM_LABELS",
    "PSOPT_LABELS",
    "BREATHE_MERGED",
]
