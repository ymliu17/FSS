"""The locked probability link and calibration assessment.

logit(p) = 0.6126 + 1.6002 x FSS -- two fitted parameters, estimated on the
development cohort only. Used for probability estimation and calibration only;
discrimination is computed directly from the FSS, which the monotone link leaves
unchanged.

This module is a documented namespace over :mod:`facial_signature.core`; it
re-exports, and does not reimplement, the functions listed in ``__all__``.
"""

from facial_signature.core import (  # noqa: F401
    loso_probs,
    facial_signature_score,
    PRIMARY_TOP3,
    PRIMARY_DIRECTIONS,
)

__all__ = [
    "loso_probs",
    "facial_signature_score",
    "PRIMARY_TOP3",
    "PRIMARY_DIRECTIONS",
]
