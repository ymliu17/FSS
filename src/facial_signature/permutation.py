"""Permutation inference.

The internal test permutes the outcome and re-runs the ENTIRE pipeline including
feature selection (full-pipeline null). The external test is conditional on the
locked signature. Both use 1,000 permutations and are one-sided.

This module is a documented namespace over :mod:`facial_signature.core`; it
re-exports, and does not reimplement, the functions listed in ``__all__``.
"""

from facial_signature.core import (  # noqa: F401
    SEED,
    symmetric_directional_select,
    facial_signature_score,
    loso_classify,
)

__all__ = [
    "SEED",
    "symmetric_directional_select",
    "facial_signature_score",
    "loso_classify",
]
