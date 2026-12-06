#!/usr/bin/env python3
"""Stage 14 -- assemble the published results tree.

Concatenates the per-stage outputs of scripts 03-06 into the primary results
table, then copies the curated, non-identifiable subset of outputs into
``results/`` under their publication filenames.

Nothing participant-level is copied. The mapping from working filename to
publication filename is the single source of truth for the rename map recorded in
paper_release_audit/rename_map.csv.

Usage
-----
    python scripts/14_collect_published_results.py --config config/paths.yaml
"""

import json
import shutil
from pathlib import Path

import pandas as pd

from facial_signature.runtime import start_run
from facial_signature import pipeline as pl
from facial_signature.config import output_root, repo_root

_RUN = start_run(__file__)
WORK = output_root()
PUB = repo_root() / "results"

#: working path (relative to the output dir) -> published path (relative to results/)
PUBLISH = {
    "figures/figure2_new.pdf":   "figures/figure_2_fss_validation.pdf",
    "figures/figure2_new.png":   "figures/figure_2_fss_validation.png",
    "figures/figure3.pdf":       "figures/figure_3_incremental_robustness.pdf",
    "figures/figure3.png":       "figures/figure_3_incremental_robustness.png",
    "figures/figureS1.pdf":      "figures/figure_s1_flow_and_quality.pdf",
    "figures/figureS1.png":      "figures/figure_s1_flow_and_quality.png",
    "figures/figureS2.pdf":      "figures/figure_s2_validation_diagnostics.pdf",
    "figures/figureS2.png":      "figures/figure_s2_validation_diagnostics.png",
    "figures/figureS3.pdf":      "figures/figure_s3_heterogeneity.pdf",
    "figures/figureS3.png":      "figures/figure_s3_heterogeneity.png",
    "figures/figureS4_decision_curve.pdf": "figures/figure_s4_decision_curve.pdf",
    "figures/figureS4_decision_curve.png": "figures/figure_s4_decision_curve.png",
    "figures/fig_roc.pdf":       "figures/figure_2b_roc_curves.pdf",
    "figures/fig_roc.png":       "figures/figure_2b_roc_curves.png",
    "figures/fig_fss_scatter.pdf": "figures/figure_2c_fss_scatter.pdf",
    "figures/fig_fss_scatter.png": "figures/figure_2c_fss_scatter.png",
    "figures/fig_interval.pdf":  "figures/figure_2de_interval_analysis.pdf",
    "figures/fig_interval.png":  "figures/figure_2de_interval_analysis.png",
    "supplement/TableS1A_cognitive_challenges.csv": "tables/table_s1a_cognitive_challenges.csv",
    "supplement/TableS1B_measure_definitions.csv":  "tables/table_s1b_measure_definitions.csv",
    "supplement/TableS2_participant_flow.csv":      "tables/table_s2_participant_flow.csv",
    "supplement/TableS3_feature_dictionary.csv":    "tables/table_s3_feature_dictionary.csv",
    "supplement/TableS4A_selection_cascade.csv":    "tables/table_s4a_selection_cascade.csv",
    "supplement/TableS4B_AU_level_ranking.csv":     "tables/table_s4b_au_level_ranking.csv",
    "supplement/TableS4C_final_signature.csv":      "tables/table_s4c_final_signature.csv",
    "supplement/TableS5A_model_specification.csv":  "tables/table_s5a_model_specification.csv",
    "supplement/TableS5B_primary_validation.csv":   "tables/table_s5b_primary_validation.csv",
    "supplement/TableS5C_early_course.csv":         "tables/table_s5c_early_course.csv",
    "supplement/TableS6_incremental_value.csv":     "tables/table_s6_incremental_value.csv",
    "supplement/TableS7A_task_robustness.csv":      "tables/table_s7a_task_robustness.csv",
    "supplement/TableS7B_heterogeneity.csv":        "tables/table_s7b_heterogeneity.csv",
    "supplement/Table1_participant_characteristics.csv": "tables/table_1_participant_characteristics.csv",
    "supplement/TableS8_responder_definitions.csv": "tables/table_s8_outcome_threshold_sensitivity.csv",
    "supplement/TableS9A_sessions_used.csv":        "tables/table_s9a_sessions_used.csv",
    "supplement/TableS9B_excluded_vs_retained.csv": "tables/table_s9b_excluded_vs_retained.csv",
    "supplement/TableS9C_early_model_locked_vs_denovo.csv": "tables/table_s9c_early_model_locked_vs_denovo.csv",
    "supplement/TableS10_psopt_session_matching.csv": "tables/table_s10_psopt_session_matching.csv",
    "supplement/TableS11A_subgroups.csv":           "tables/table_s11a_subgroups.csv",
    "supplement/TableS11B_CU_vs_MCI.csv":           "tables/table_s11b_cu_vs_mci.csv",
    "supplement/TableS12_signature_composition.csv": "tables/table_s12_signature_composition.csv",
    "supplement/TableS13_decision_curve.csv":       "tables/table_s13_decision_curve.csv",
    "supplement/decision_curve_net_benefit.csv":    "final_metrics/decision_curve/decision_curve_net_benefit.csv",
    "supplement/locked_probability_link.json":      "final_metrics/locked_probability_link.json",
    "permutation/fss_permutation.csv":              "final_metrics/fss_permutation.csv",
    "permutation/fss_null_internal.csv":            "final_metrics/permutation_nulls/fss_null_internal.csv",
    "permutation/fss_null_external.csv":            "final_metrics/permutation_nulls/fss_null_external.csv",
}


def assemble_primary_table() -> Path:
    stage_dir = WORK / "supplement" / "_stages"
    stages = {}
    for f in sorted(stage_dir.glob("*.json")):
        stages[f.stem] = json.loads(f.read_text())
        _RUN.note_input(f)
    if not stages:
        raise FileNotFoundError(
            f"No stage outputs found in {stage_dir}. Run scripts 03-06 first."
        )
    df = pl.collect_results(stages)
    missing = [k for k in pl.RESULT_ORDER if k not in set(df["analysis"])]
    if missing:
        print(f"  WARNING: {len(missing)} expected row(s) absent "
              f"(the producing stage has not been run): {missing}")
    out = PUB / "final_metrics" / "fss_primary_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    _RUN.note_output(out)
    print(f"  assembled {len(df)} row(s) -> {out}")
    return out


def main() -> None:
    assemble_primary_table()
    copied = absent = 0
    for src_rel, dst_rel in PUBLISH.items():
        src, dst = WORK / src_rel, PUB / dst_rel
        if not src.is_file():
            print(f"  absent (stage not run): {src_rel}")
            absent += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        _RUN.note_input(src)
        _RUN.note_output(dst)
        copied += 1
    print(f"\nPublished {copied} file(s); {absent} absent.")
    if absent:
        print("Absent files are NOT silently ignored: rerun the producing stage "
              "(see docs/analysis_workflow.md) before releasing.")


if __name__ == "__main__":
    main()
