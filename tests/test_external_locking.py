"""Checks 8-9: frozen validation uses development scaling; recalibration changes only that."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_data
from facial_signature import pipeline as pl


@requires_data
def test_frozen_uses_development_standardisation(cohorts):
    """The frozen FSS must equal the FSS computed with the development mu/sd."""
    mu_b, sd_b = cohorts.dev_scaling()
    expected = cohorts.fss(cohorts.ext, mu_b, sd_b)
    _row, _fss, link = pl.develop_fixed_signature(cohorts)
    rows = pl.external_validation(cohorts, link)
    frozen = next(r for r in rows if "frozen" in r["analysis"])
    from sklearn.metrics import roc_auc_score
    assert frozen["auroc"] == pytest.approx(
        round(roc_auc_score(cohorts.y_ext, expected), 3), abs=1e-9
    )


@requires_data
def test_development_scaling_comes_from_development_rows_only(cohorts):
    mu_b, sd_b = cohorts.dev_scaling()
    X = cohorts.dev[cohorts.features].apply(lambda s: s.astype(float))
    X = X.fillna(X.median())
    np.testing.assert_allclose(mu_b.to_numpy(), X.mean().to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(sd_b.to_numpy(), X.std().replace(0, 1).to_numpy(), rtol=1e-12)


@requires_data
def test_recalibration_changes_only_predictor_standardisation(cohorts):
    """The two external modes must differ in mu/sd and in nothing else."""
    mu_b, sd_b = cohorts.dev_scaling()
    mu_p, sd_p = cohorts.ext_scaling()
    assert not np.allclose(mu_b.to_numpy(), mu_p.to_numpy()), (
        "the two scalings are identical, so the sensitivity analysis is vacuous"
    )
    # Same features, same directions, same link -- only mu/sd differ.
    frozen = cohorts.fss(cohorts.ext, mu_b, sd_b)
    recal = cohorts.fss(cohorts.ext, mu_p, sd_p)
    # A z-score change is an affine map per feature, so the two scores must be
    # highly (not perfectly) correlated and must rank-order almost identically.
    assert np.corrcoef(frozen, recal)[0, 1] > 0.9


@requires_data
def test_recalibration_is_outcome_independent(cohorts):
    """Permuting the external outcome must leave the recalibrated predictors unchanged."""
    mu_before, sd_before = cohorts.ext_scaling()
    shuffled = cohorts.ext.copy()
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(shuffled))
    shuffled["ef_responder"] = shuffled["ef_responder"].to_numpy()[idx]
    shuffled["ef_change"] = shuffled["ef_change"].to_numpy()[idx]
    import dataclasses
    permuted = dataclasses.replace(cohorts, ext=shuffled)
    mu_after, sd_after = permuted.ext_scaling()
    np.testing.assert_allclose(mu_before.to_numpy(), mu_after.to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(sd_before.to_numpy(), sd_after.to_numpy(), rtol=1e-12)


@requires_data
def test_external_permutation_is_conditional_on_the_locked_signature(cohorts):
    """The external null must not re-run selection."""
    import inspect
    src = inspect.getsource(pl.permutation_tests)
    external_block = src.split("mu_b, sd_b = c.dev_scaling()")[1]
    assert "select_on" not in external_block, (
        "the external null must be conditional on the locked signature"
    )
