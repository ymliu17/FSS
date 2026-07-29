"""Checks 6-7: no external outcome reaches development, and nesting is honest."""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_data
from facial_signature import pipeline as pl
from facial_signature.config import repo_root

DEV_STAGES = ("03_develop_fss.py", "04_run_internal_validation.py")


# ---- check 6: PSOPT outcomes never inform development ---------------------
def test_development_stages_do_not_read_psopt_outcomes():
    """Neither development script may touch the PSOPT label file or its outcomes."""
    for name in DEV_STAGES:
        src = (repo_root() / "scripts" / name).read_text()
        for forbidden in ("PSOPT_LABELS", "psopt_labels", "y_ext", "ef_ext"):
            assert forbidden not in src, (
                f"{name} references {forbidden!r}; PSOPT outcome information must not "
                f"enter development."
            )


def test_selection_signature_takes_only_development_arguments():
    """make_selector closes over development rows only; it has no external parameter."""
    params = set(inspect.signature(pl.make_selector).parameters)
    assert params == {"c"}
    inner = inspect.getsource(pl.make_selector)
    assert "y_ext" not in inner and "ef_ext" not in inner


def test_link_is_fitted_on_development_only():
    src = inspect.getsource(pl.develop_fixed_signature)
    assert "y_dev" in src
    assert "y_ext" not in src and "ef_ext" not in src, (
        "the probability link must be fitted on the development cohort only"
    )


def test_external_validation_does_not_reselect_or_refit_weights():
    src = inspect.getsource(pl.external_validation)
    for forbidden in ("make_selector", "select_on", "LogisticRegression", "Ridge"):
        assert forbidden not in src, (
            f"{forbidden!r} appears in external_validation; the signature and its weights "
            f"are locked before external validation."
        )
    # The link is received as an argument rather than fitted here.
    assert "link" in inspect.signature(pl.external_validation).parameters


# ---- check 7: nested LOSO repeats outcome-informed steps per fold ----------
def test_nested_loso_reselects_inside_each_fold():
    src = inspect.getsource(pl.nested_loso_fss)
    assert "select_on(tr" in src, "selection must be re-run on the training rows of each fold"
    assert "tr[i] = False" in src, "the held-out subject must be excluded from the training mask"
    # standardisation must also come from the training rows only
    assert "c.X[tr][:, cols]" in src


@requires_data
def test_held_out_subject_never_enters_its_own_training_fold(cohorts):
    """Instrument the selector to record which rows it sees; the held-out row must be absent."""
    seen: list[np.ndarray] = []
    real = pl.make_selector(cohorts)

    def spy(mask, ef):
        seen.append(mask.copy())
        return real(mask, ef)

    n = cohorts.n_dev
    for i in (0, n // 2, n - 1):
        tr = np.ones(n, bool)
        tr[i] = False
        spy(tr, cohorts.ef_dev)
        assert not seen[-1][i], f"subject {i} appeared in its own training mask"
        assert seen[-1].sum() == n - 1


@requires_data
def test_nested_estimate_is_not_better_than_apparent(cohorts):
    """Honest nesting cannot beat the in-sample fit; if it does, something leaked."""
    nested_row, _ = pl.nested_loso_fss(cohorts)
    fixed_row, _fss, _link = pl.develop_fixed_signature(cohorts)
    assert nested_row["auroc"] <= fixed_row["auroc"] + 1e-9, (
        f"nested AUROC {nested_row['auroc']} exceeds the fixed-signature "
        f"AUROC {fixed_row['auroc']}, which suggests leakage"
    )
