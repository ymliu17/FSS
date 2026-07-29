"""Leave-one-task-out and single-task analyses.

Rebuilds features from window-level data with tasks excluded or isolated, then
re-evaluates the locked signature.

This module is a documented namespace over :mod:`facial_signature.core`; it
re-exports, and does not reimplement, the functions listed in ``__all__``.
"""

from facial_signature.core import (  # noqa: F401
    _prep_breathe_windows,
    _prep_psopt_windows,
    build_pct_signature,
    build_range_signature,
    _signature_from_windows,
)

__all__ = [
    "_prep_breathe_windows",
    "_prep_psopt_windows",
    "build_pct_signature",
    "build_range_signature",
    "_signature_from_windows",
]
