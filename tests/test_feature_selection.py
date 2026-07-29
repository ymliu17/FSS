"""The selection cascade: screen, deduplicate, rank, and cover both directions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import requires_data
from facial_signature import core
from facial_signature.config import analysis_settings


def test_configured_cascade_counts_are_internally_consistent():
    cfg = analysis_settings()
    fc, qc, fsel = cfg["feature_construction"], cfg["quality_control"], cfg["feature_selection"]
    # 4 channels removed x 96 features per channel = 384
    removed = fc["n_candidate_features"] - qc["n_eligible_features"]
    assert removed == len(qc["exclude_channels"]) * 96 == 384
    assert fsel["k"] == 3
    assert fsel["screen_statistic"] == "spearman"
    assert fsel["screen_alpha"] == 0.05
    assert fsel["bidirectional_coverage"] is True


def test_screen_gate_is_spearman_only():
    """The Pearson gate was removed; only Spearman may gate selection."""
    import inspect
    src = inspect.getsource(core.spearman_screen)
    assert "spearman" in src.lower()
    # A Pearson p-value must not appear in any comparison that filters rows.
    for line in src.split("\n"):
        if ("<" in line or ">" in line) and "0.05" in line:
            assert "pearson" not in line.lower(), (
                f"a Pearson p-value appears to gate selection: {line.strip()!r}"
            )


def test_deprecated_alias_warns_and_delegates():
    assert callable(core.dual_stat_screen)
    import inspect
    assert "spearman_screen" in inspect.getsource(core.dual_stat_screen)


def test_qc_excludes_pose_and_near_constant_channels():
    cfg = analysis_settings()["quality_control"]
    assert set(cfg["exclude_channels"]) == {"AU11", "Pitch", "Roll", "Yaw"}
    assert core.is_pose("training_sd_session_sd_Pitch_mean")
    assert not core.is_pose("training_sd_session_sd_AU17_mean")


def test_feature_au_parses_the_channel():
    assert core.feature_au("training_sd_early_late_change_AU10_mean") == "AU10"
    assert core.feature_au("training_sd_session_sd_AU17_mean") == "AU17"
    assert core.feature_au("training_median_session_median_AU05_mean") == "AU05"


def test_biweight_midcorr_is_robust_to_a_single_outlier():
    """A robust statistic must move less than Pearson under one contaminated point."""
    rng = np.random.default_rng(42)
    x = pd.Series(rng.normal(size=80))
    y = pd.Series(0.6 * x + rng.normal(scale=0.5, size=80))
    clean_b = abs(core.biweight_midcorr(x, y))
    clean_p = abs(np.corrcoef(x, y)[0, 1])
    xo, yo = x.copy(), y.copy()
    xo.iloc[0], yo.iloc[0] = 40.0, -40.0
    shift_b = abs(clean_b - abs(core.biweight_midcorr(xo, yo)))
    shift_p = abs(clean_p - abs(np.corrcoef(xo, yo)[0, 1]))
    assert shift_b < shift_p


def test_biweight_midcorr_bounds():
    rng = np.random.default_rng(7)
    for _ in range(5):
        x = pd.Series(rng.normal(size=60))
        y = pd.Series(rng.normal(size=60))
        assert -1.0 <= core.biweight_midcorr(x, y) <= 1.0


@requires_data
def test_selection_recovers_the_published_signature(cohorts):
    """On the full development cohort the cascade must return the reported three AUs."""
    from facial_signature.pipeline import make_selector
    select_on = make_selector(cohorts)
    cols, signs = select_on(np.ones(cohorts.n_dev, bool), cohorts.ef_dev)
    assert len(cols) == 3
    aus = {core.feature_au(cohorts.eligible[i]) for i in cols}
    assert aus == {"AU10", "AU17", "AU05"}
    # bidirectional coverage: both signs present
    assert len(set(np.sign(signs))) == 2


@requires_data
def test_cascade_stage_counts_match_the_published_table(cohorts):
    """Reproduce the Table S4A cascade counts.

    NOTE ON SAMPLE SIZE. The published cascade is computed on the FULL development
    frame (all participants with an EF-change value, n=90), not on the complete-case
    subset used to fit the model (n=87). Screening on n=87 instead yields 193
    surviving features rather than 187, because the Spearman p-values shift with N.
    The counts below therefore use the full frame, matching how Table S4A was
    produced. See docs/reproducibility.md for why this distinction matters.
    """
    cfg = analysis_settings()["feature_selection"]
    assert len(cohorts.eligible) == analysis_settings()["quality_control"]["n_eligible_features"]

    surviving = core.spearman_screen(cohorts.breathe_raw, cohorts.eligible, target="ef_change")
    assert len(surviving) == cfg["n_screened"]
    per_au = {core.feature_au(f) for f in surviving["feature"]}
    assert len(per_au) == cfg["n_after_dedup"]


@requires_data
def test_screening_count_is_sensitive_to_the_analysis_frame(cohorts):
    """Document the n=90 vs n=87 difference so it cannot silently drift."""
    on_full = len(core.spearman_screen(cohorts.breathe_raw, cohorts.eligible, target="ef_change"))
    on_complete = len(core.spearman_screen(cohorts.dev, cohorts.eligible, target="ef_change"))
    assert on_full == 187, "Table S4A stage 3 count (full frame, n=90)"
    assert on_complete == 193, "complete-case frame (n=87) gives a different count"
    assert on_full != on_complete
