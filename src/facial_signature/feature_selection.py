"""The development-cohort selection cascade.

Spearman screen (p<0.05) -> per-AU deduplication by |biweight midcorrelation| ->
top-K=3 with a bidirectional-coverage constraint. Outcome-informed throughout, so
it must be re-run inside each training fold of a nested cross-validation.

This module is a documented namespace over :mod:`facial_signature.core`; it
re-exports, and does not reimplement, the functions listed in ``__all__``.
"""

from facial_signature.core import (  # noqa: F401
    spearman_screen,
    biweight_midcorr,
    symmetric_directional_select,
    greedy_decorrelate,
    select_cumulative_topk,
    DECORR_THRESH,
)

__all__ = [
    "spearman_screen",
    "biweight_midcorr",
    "symmetric_directional_select",
    "greedy_decorrelate",
    "select_cumulative_topk",
    "DECORR_THRESH",
]
