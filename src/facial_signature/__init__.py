"""Facial-signature analysis package.

Early-session facial dynamics predict executive-function response to digital
cognitive interventions in older adults (development: BREATHE; external
validation: PSOPT).

The marker of record is the equal-weight Facial Signature Score (FSS). See
:mod:`facial_signature.fss` for its definition and :mod:`facial_signature.core`
for the shared implementation.

Layout
------
``core``
    The shared implementation: feature handling, quality control, screening,
    selection, the FSS, cross-validation, and validation metrics.
``feature_construction``
    The window -> session -> participant feature-construction engine, including
    its command-line interface.
``config`` / ``runtime``
    Path resolution and per-run bookkeeping.
The remaining modules are thin, documented namespaces over ``core``; they exist
so that each analysis stage has an obvious import location. They re-export, and
never reimplement, the functions in ``core``.
"""

__version__ = "1.0.0"

FSS_FEATURES = (
    "training_sd_early_late_change_AU10_mean",
    "training_sd_session_sd_AU17_mean",
    "training_median_session_median_AU05_mean",
)
#: Fixed FSS signs, aligned to :data:`FSS_FEATURES`.
FSS_DIRECTIONS = (-1, -1, +1)
#: Locked development-fitted probability link: logit(p) = INTERCEPT + SLOPE * FSS.
LINK_INTERCEPT = 0.6126
LINK_SLOPE = 1.6002

__all__ = ["FSS_FEATURES", "FSS_DIRECTIONS", "LINK_INTERCEPT", "LINK_SLOPE", "__version__"]
