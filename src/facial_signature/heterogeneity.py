"""Intervention-arm and cognitive-status analyses.

Tests whether the FSS-outcome association differs by randomisation arm or by
baseline cognitive status (healthy control vs mild cognitive impairment).

This module is a documented namespace over :mod:`facial_signature.core`; it
re-exports, and does not reimplement, the functions listed in ``__all__``.
"""

from facial_signature.core import (  # noqa: F401
    load_breathe,
    load_psopt,
    breathe_randomization,
    breathe_groups,
    subgroup_auroc,
)

__all__ = [
    "load_breathe",
    "load_psopt",
    "breathe_randomization",
    "breathe_groups",
    "subgroup_auroc",
]
