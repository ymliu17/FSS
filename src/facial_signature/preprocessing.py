"""Window-level preparation and session/participant aggregation.

``session_stats`` and ``subject_stats`` implement the two aggregation levels that
generate the 2,208 candidate features.

This module is a documented namespace over :mod:`facial_signature.core`; it
re-exports, and does not reimplement, the functions listed in ``__all__``.
"""

from facial_signature.core import (  # noqa: F401
    _prep_breathe_windows,
    _prep_psopt_windows,
    session_stats,
    subject_stats,
    AU,
    POSE,
    FEAT,
    WF,
    slope,
    iqr,
)

__all__ = [
    "_prep_breathe_windows",
    "_prep_psopt_windows",
    "session_stats",
    "subject_stats",
    "AU",
    "POSE",
    "FEAT",
    "WF",
    "slope",
    "iqr",
]
