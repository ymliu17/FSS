"""Path and module resolution for the analysis scripts.

The analysis scripts were written to run from a single flat project directory, using
``ROOT = Path(__file__).parent`` and importing one another by their original
filenames (e.g. ``import D2_early_session``). In this repository the scripts live under
``scripts/`` and ``scripts/sensitivity/`` and were renamed, so both idioms break.

This module restores them without touching any analysis logic:

``ROOT``
    A drop-in replacement for the original ``ROOT``. ``ROOT / "label/..."`` and
    ``ROOT / "data/..."`` resolve to the restricted data store (``data_root`` in
    ``config/paths.yaml``); ``ROOT / "analysis_outputs/<x>"`` resolves to the working
    output directory (``outputs.working_dir``); anything else resolves to the
    repository root.

``legacy(name)``
    Imports a script by its ORIGINAL module name (``legacy("D2_early_session")``
    returns ``scripts/06b_run_early_course_detail.py``).

Importing this module also puts ``scripts/`` and its sub-folders on ``sys.path``.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

from facial_signature import config as _config

_SCRIPTS = _config.repo_root() / "scripts"
for _p in (_SCRIPTS, _SCRIPTS / "sensitivity", _SCRIPTS / "preprocessing"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

#: original module name -> module name in this repository
LEGACY_MODULES: dict[str, str] = {
    "D1_main_prediction": "04b_run_internal_subgroups",
    "D2_early_session": "06b_run_early_course_detail",
    "E1_external_psopt": "05b_run_external_detail",
    "D1c_incremental_two_base": "07_run_incremental_analyses",
    "E4_external_incremental": "07b_run_external_incremental",
    "C_batch3_audit": "09_run_heterogeneity",
    "E5_external_arm_interaction": "09b_run_external_heterogeneity",
    "D1b_covariate_incremental": "incremental_over_covariates",
    "D1c_early_incremental": "incremental_early_intervals",
    "E4_early_incremental": "external_incremental_early",
    "E5_early_arm": "arm_interaction_early",
    "V1_permutation": "permutation_lr_precursor",
    "V2_calibration_operating": "calibration_operating_points",
    "V3_sample_flow_quality": "02_run_quality_control",
    "V4_selection_stability": "selection_stability",
    "V5_quality_confound": "02b_run_quality_confound",
    "V6_cohort_comparison": "cohort_comparison",
    "E3_robust_directional": "directional_coverage_sensitivity",
}


#: feature-construction products read from the data store when not regenerated locally
STAGE01_PRODUCTS = frozenset(f"analysis_outputs/{f}" for f in (
    "window_dataset.csv", "session_level_temporal_features.csv",
    "subject_level_temporal_signatures.csv", "feature_block_dictionary.json",
    "feature_group_summary.json", "missingness_summary.csv", "data_qc_summary.csv"))


def resolve(rel: str | Path) -> Path:
    """Resolve a project-relative path the way the original flat layout did."""
    rel = str(rel).replace("\\", "/").lstrip("./")
    head = rel.split("/", 1)[0]
    if head in ("label", "data"):
        return _config.data_root() / rel
    if head == "analysis_outputs":
        out = _config.output_root() / rel[len("analysis_outputs"):].lstrip("/")
        # Stage-01 (feature construction) products are restricted precomputed inputs that
        # normally live in the data store. Fall back to the data store for THESE FILES ONLY;
        # every other analysis_outputs path -- in particular any output directory -- always
        # resolves to the working directory, so nothing is ever written into the data store.
        if rel in STAGE01_PRODUCTS and not out.exists():
            stored = _config.data_root() / rel
            if stored.is_file():
                return stored
        return out
    return _config.repo_root() / rel


class _Root:
    """``ROOT / "x"`` -> :func:`resolve`("x")."""

    def __truediv__(self, rel):
        return resolve(rel)

    def __repr__(self) -> str:
        return (f"<ROOT data={_config.data_root()} outputs={_config.output_root()} "
                f"repo={_config.repo_root()}>")


ROOT = _Root()


def legacy(name: str):
    """Import a script by its original module name."""
    return importlib.import_module(LEGACY_MODULES.get(name, name))


__all__ = ["ROOT", "resolve", "legacy", "LEGACY_MODULES"]
