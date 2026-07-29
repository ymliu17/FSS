"""The equal-weight Facial Signature Score -- the marker of record.

FSS = [-z(AU10 feature) - z(AU17 feature) + z(AU05 feature)] / 3.
Equal weights, fixed signs (-1, -1, +1), no fitted feature weights.

This module is a documented namespace over :mod:`facial_signature.core`; it
re-exports, and does not reimplement, the functions listed in ``__all__``.
"""

from facial_signature.core import (  # noqa: F401
    facial_signature_score,
    PRIMARY_TOP3,
    PRIMARY_DIRECTIONS,
    SHORT_LABELS,
    short_labels,
)

__all__ = [
    "facial_signature_score",
    "PRIMARY_TOP3",
    "PRIMARY_DIRECTIONS",
    "SHORT_LABELS",
    "short_labels",
]
