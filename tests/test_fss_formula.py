"""The FSS definition is the marker of record; these tests pin it down.

Checks 1-5 of the reproducibility protocol: exact feature names, the direction
vector, equal-weight averaging, the locked probability link, and the absence of
any fitted three-feature logistic coefficient in the marker.
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

import facial_signature as fs
from facial_signature import core

EXPECTED_FEATURES = (
    "training_sd_early_late_change_AU10_mean",
    "training_sd_session_sd_AU17_mean",
    "training_median_session_median_AU05_mean",
)


# ---- check 1: the three exact feature names -------------------------------
def test_feature_names_exact():
    assert tuple(core.PRIMARY_TOP3) == EXPECTED_FEATURES
    assert tuple(fs.FSS_FEATURES) == EXPECTED_FEATURES


def test_feature_names_agree_with_config():
    from facial_signature.config import analysis_settings
    assert tuple(analysis_settings()["fss"]["features"]) == EXPECTED_FEATURES


# ---- check 2: direction vector is exactly [-1, -1, +1] --------------------
def test_direction_vector():
    dirs = [core.PRIMARY_DIRECTIONS[f] for f in EXPECTED_FEATURES]
    assert dirs == [-1, -1, +1]
    assert list(fs.FSS_DIRECTIONS) == [-1, -1, +1]


def test_direction_vector_agrees_with_config():
    from facial_signature.config import analysis_settings
    assert list(analysis_settings()["fss"]["directions"]) == [-1, -1, +1]


# ---- check 3: equal-weight averaging -------------------------------------
def test_equal_weight_averaging_is_computed_not_asserted():
    """Score a hand-built frame and verify the arithmetic equals the mean of signed z."""
    df = pd.DataFrame({
        EXPECTED_FEATURES[0]: [1.0, 2.0, 3.0, 4.0],
        EXPECTED_FEATURES[1]: [4.0, 3.0, 2.0, 1.0],
        EXPECTED_FEATURES[2]: [1.0, 3.0, 2.0, 4.0],
    })
    mu, sd = df.mean(), df.std().replace(0, 1)
    got = core.facial_signature_score(
        df, feats=list(EXPECTED_FEATURES), mu=mu, sd=sd,
        directions=core.PRIMARY_DIRECTIONS,
    ).to_numpy()
    z = (df - mu) / sd
    signs = np.array([core.PRIMARY_DIRECTIONS[f] for f in EXPECTED_FEATURES])
    expected = (z.to_numpy() * signs).mean(axis=1)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_permuting_feature_order_does_not_change_the_score():
    """Equal weighting implies order invariance; unequal weighting would not."""
    df = pd.DataFrame({
        EXPECTED_FEATURES[0]: [0.5, 1.5, 2.5, 3.5],
        EXPECTED_FEATURES[1]: [2.0, 1.0, 3.0, 0.0],
        EXPECTED_FEATURES[2]: [1.0, 4.0, 2.0, 3.0],
    })
    mu, sd = df.mean(), df.std().replace(0, 1)
    a = core.facial_signature_score(df, feats=list(EXPECTED_FEATURES), mu=mu, sd=sd,
                                    directions=core.PRIMARY_DIRECTIONS).to_numpy()
    order = [EXPECTED_FEATURES[2], EXPECTED_FEATURES[0], EXPECTED_FEATURES[1]]
    b = core.facial_signature_score(df, feats=order, mu=mu, sd=sd,
                                    directions=core.PRIMARY_DIRECTIONS).to_numpy()
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def test_score_scales_with_sign_flip():
    """Flipping every sign must negate the score exactly -- no hidden intercept."""
    df = pd.DataFrame({f: [1.0, 2.0, 4.0, 8.0] for f in EXPECTED_FEATURES})
    df[EXPECTED_FEATURES[1]] = [8.0, 4.0, 2.0, 1.0]
    mu, sd = df.mean(), df.std().replace(0, 1)
    pos = core.facial_signature_score(df, feats=list(EXPECTED_FEATURES), mu=mu, sd=sd,
                                      directions=core.PRIMARY_DIRECTIONS).to_numpy()
    flipped = {f: -v for f, v in core.PRIMARY_DIRECTIONS.items()}
    neg = core.facial_signature_score(df, feats=list(EXPECTED_FEATURES), mu=mu, sd=sd,
                                      directions=flipped).to_numpy()
    np.testing.assert_allclose(pos, -neg, rtol=1e-12, atol=1e-12)


# ---- check 4: the locked probability link --------------------------------
def test_locked_link_constants():
    assert fs.LINK_INTERCEPT == pytest.approx(0.6126, abs=1e-6)
    assert fs.LINK_SLOPE == pytest.approx(1.6002, abs=1e-6)
    from facial_signature.config import analysis_settings
    link = analysis_settings()["probability_link"]
    assert link["intercept"] == pytest.approx(0.6126, abs=1e-6)
    assert link["slope"] == pytest.approx(1.6002, abs=1e-6)
    assert link["threshold"] == pytest.approx(0.50)


def test_link_is_monotone_so_auroc_is_scale_invariant():
    """AUROC from the FSS must equal AUROC from its probability mapping."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(42)
    fss = rng.normal(size=200)
    y = (rng.random(200) < 1 / (1 + np.exp(-(fs.LINK_INTERCEPT + fs.LINK_SLOPE * fss)))).astype(int)
    prob = 1 / (1 + np.exp(-(fs.LINK_INTERCEPT + fs.LINK_SLOPE * fss)))
    assert roc_auc_score(y, fss) == pytest.approx(roc_auc_score(y, prob), abs=1e-12)


# ---- check 5: no fitted three-feature logistic coefficients in the marker --
def test_scoring_function_fits_nothing():
    """facial_signature_score must not reference any estimator."""
    src = inspect.getsource(core.facial_signature_score)
    for forbidden in ("LogisticRegression", "Logit", "Ridge", ".fit(", "coef_"):
        assert forbidden not in src, (
            f"{forbidden!r} appears in facial_signature_score; the marker of record "
            f"must use fixed equal weights with no fitted feature weights."
        )


def test_superseded_signatures_are_not_the_primary():
    """Historical signatures are retained but must differ from the marker."""
    assert tuple(core.PEARSON_3AU) != EXPECTED_FEATURES
    assert tuple(core.RETIRED_2AU) != EXPECTED_FEATURES
    assert "AU04" in " ".join(core.PEARSON_3AU)
    assert "AU04" not in " ".join(core.PRIMARY_TOP3)


def test_score_ignores_feature_magnitude_after_standardisation():
    """Rescaling a feature's units must not change the score."""
    df = pd.DataFrame({
        EXPECTED_FEATURES[0]: [1.0, 2.0, 3.0, 4.0],
        EXPECTED_FEATURES[1]: [4.0, 1.0, 3.0, 2.0],
        EXPECTED_FEATURES[2]: [2.0, 4.0, 1.0, 3.0],
    })
    scaled = df.copy()
    scaled[EXPECTED_FEATURES[0]] *= 1000.0
    a = core.facial_signature_score(df, feats=list(EXPECTED_FEATURES), mu=df.mean(),
                                    sd=df.std().replace(0, 1),
                                    directions=core.PRIMARY_DIRECTIONS).to_numpy()
    b = core.facial_signature_score(scaled, feats=list(EXPECTED_FEATURES), mu=scaled.mean(),
                                    sd=scaled.std().replace(0, 1),
                                    directions=core.PRIMARY_DIRECTIONS).to_numpy()
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
