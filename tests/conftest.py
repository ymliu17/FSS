"""Shared fixtures. Tests that need restricted data skip cleanly when it is absent."""
from __future__ import annotations

import pytest

PUBLISHED = {
    "breathe_nested_auroc": 0.77,
    "breathe_fixed_auroc": 0.80,
    "psopt_frozen_auroc": 0.78,
    "psopt_recalibrated_auroc": 0.79,
    "breathe_permutation_p": 0.030,
    "psopt_permutation_p": 0.002,
}


def _have_real_data() -> bool:
    """True only when the configured inputs exist AND are not the synthetic examples."""
    try:
        from facial_signature import config
        cfg = config.load_config()
        if "example" in str(config.data_root(cfg)):
            return False
        return all(config.input_path(k, cfg).is_file()
                   for k in ("breathe_signatures", "psopt_signatures",
                             "ef_labels", "psopt_labels"))
    except Exception:
        return False


HAVE_DATA = _have_real_data()
requires_data = pytest.mark.skipif(
    not HAVE_DATA,
    reason=("requires the restricted study data; configure config/paths.yaml to point at "
            "an authorised copy. See docs/privacy_and_data_access.md."),
)


@pytest.fixture(scope="session")
def cohorts():
    from facial_signature import pipeline as pl
    return pl.load_cohorts()


@pytest.fixture(scope="session")
def published() -> dict[str, float]:
    return dict(PUBLISHED)
