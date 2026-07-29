"""Internal and external validation.

Internal performance uses leave-one-subject-out cross-validation with every
outcome-informed step repeated inside each training fold. External validation
applies the locked signature to PSOPT; PSOPT outcomes never inform development.

This module is a documented namespace over :mod:`facial_signature.core`; it
re-exports, and does not reimplement, the functions listed in ``__all__``.
"""

from facial_signature.core import (  # noqa: F401
    loso_classify,
    loso_probs,
    loso_regress,
    transfer_eval,
    subgroup_auroc,
    SEED,
)

__all__ = [
    "loso_classify",
    "loso_probs",
    "loso_regress",
    "transfer_eval",
    "subgroup_auroc",
    "SEED",
]
