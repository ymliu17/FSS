#!/usr/bin/env python3
"""
Prepare session-level labels for AID-v2 model training.

Reads BREATHE_merged.csv and outputs a clean label file with:
  - Unified subject_id format ('sNNN', matching the pipeline convention)
  - Primary targets: fatigue_change (regression), fatigue_increase (classification)
  - Covariate columns retained for post-hoc analysis (RT, accuracy, demographics)
  - Class weight for fatigue_increase imbalance
  - Summary statistics printed to stdout

Output:
  label/session_labels.csv   — one row per subject × session

Usage:
  python prepare_labels.py
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------


import json
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
INPUT_CSV  = ROOT / "label" / "BREATHE_merged.csv"
OUTPUT_CSV = ROOT / "label" / "session_labels.csv"

# ---------------------------------------------------------------------------
# Columns to carry through to session_labels.csv
# ---------------------------------------------------------------------------

# Identifiers
ID_COLS = ["subject_id", "session_id"]

# Primary model targets
TARGET_COLS = [
    "fatigue_change",       # regression target: post − pre
    "fatigue_increase",     # classification target: 1 if fatigue_change >= 1
]

# Fatigue raw inputs (for reference / sanity check; NOT model inputs)
FATIGUE_RAW = ["fatigue_mean_pre", "fatigue_mean_post"]

# Post-hoc validation columns (RT, accuracy, IIV — kept clean, NOT used in training)
POSTHOC_COLS = [
    "mot_mean_rt",   "rsvp_mean_rt",   "search_mean_rt",
    "sweep_mean_rt", "ufov_center_mean_rt", "ufov_periphery_mean_rt",
    "mot_std_rt",    "rsvp_std_rt",    "search_std_rt",
    "sweep_std_rt",  "ufov_center_std_rt",  "ufov_periphery_std_rt",
    "mot_accuracy",  "rsvp_accuracy",  "search_accuracy",
    "sweep_accuracy","ufov_center_accuracy","ufov_periphery_accuracy",
    "mot_iivrt_cv",  "rsvp_iivrt_cv",  "search_iivrt_cv",
    "sweep_iivrt_cv","ufov_center_iivrt_cv","ufov_periphery_iivrt_cv",
    "mot_iivrt_mu",  "rsvp_iivrt_mu",  "search_iivrt_mu",
    "sweep_iivrt_mu","ufov_center_iivrt_mu","ufov_periphery_iivrt_mu",
    "mot_iivrt_sigma","rsvp_iivrt_sigma","search_iivrt_sigma",
    "sweep_iivrt_sigma","ufov_center_iivrt_sigma","ufov_periphery_iivrt_sigma",
    "mot_iivrt_tau", "rsvp_iivrt_tau", "search_iivrt_tau",
    "sweep_iivrt_tau","ufov_center_iivrt_tau","ufov_periphery_iivrt_tau",
]

# Demographic / clinical covariates (for subgroup analyses)
COVARIATE_COLS = [
    "randomization", "cognitive_status", "cluster",
    "age_demo", "gender_demo", "ethinicity_demo", "race_demo",
    "education_years_demo", "moca_total_score",
    "gds15_total", "cal_total_adl",
    "Comp1_Score.1", "Comp3_Score.1",
    "RMSSD_rest", "RMSSD_task", "RMSSD_delta",
]

OUTPUT_COLS = (
    ID_COLS + TARGET_COLS + FATIGUE_RAW + COVARIATE_COLS +
    POSTHOC_COLS
)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    df = pd.read_csv(INPUT_CSV)

    # ------------------------------------------------------------------
    # Standardise subject_id: int NNN → str 'sNNN'
    # ------------------------------------------------------------------
    df["subject_id"] = "s" + df["subject_id"].astype(int).astype(str)

    # Rename 'session' → 'session_id' (string, matching pipeline convention)
    df = df.rename(columns={"session": "session_id"})
    df["session_id"] = df["session_id"].astype(str)

    # ------------------------------------------------------------------
    # Derive fatigue_increase
    # ------------------------------------------------------------------
    df["fatigue_increase"] = (df["fatigue_change"] >= 1).astype(float)
    # NaN where fatigue_change is missing
    df.loc[df["fatigue_change"].isna(), "fatigue_increase"] = np.nan

    # ------------------------------------------------------------------
    # Keep only needed columns (fill missing output cols with NaN)
    # ------------------------------------------------------------------
    for col in OUTPUT_COLS:
        if col not in df.columns:
            df[col] = np.nan

    out = df[OUTPUT_COLS].copy()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_CSV, index=False)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    fc   = out["fatigue_change"].dropna()
    fi   = out["fatigue_increase"].dropna()
    pos  = (fi == 1).sum()
    neg  = (fi == 0).sum()
    cw   = neg / pos if pos > 0 else np.nan

    print(f"Output → {OUTPUT_CSV}")
    print(f"Rows: {len(out)}  |  Subjects: {out['subject_id'].nunique()}")
    print()
    print("=== fatigue_change ===")
    print(fc.describe().to_string())
    print()
    print("=== fatigue_increase ===")
    print(f"  positive (>=1) : {int(pos):4d}  ({pos/len(fi):.1%})")
    print(f"  negative (<1)  : {int(neg):4d}  ({neg/len(fi):.1%})")
    print(f"  missing        : {out['fatigue_increase'].isna().sum()}")
    print(f"  class_weight (pos) : {cw:.3f}   → use pos_weight={cw:.3f} in BCEWithLogitsLoss")
    print()
    print("=== Label coverage ===")
    has_fc = out["fatigue_change"].notna()
    has_rt = out["mot_mean_rt"].notna()
    print(f"  fatigue_change + RT : {(has_fc & has_rt).sum()}")
    print(f"  fatigue_change only : {(has_fc & ~has_rt).sum()}")
    print(f"  RT only             : {(~has_fc & has_rt).sum()}")
    print(f"  neither             : {(~has_fc & ~has_rt).sum()}")

    # Class weight as JSON for easy loading in training script
    meta = {
        "fatigue_increase_pos_weight": round(float(cw), 4),
        "fatigue_change_mean":  round(float(fc.mean()), 4),
        "fatigue_change_std":   round(float(fc.std()),  4),
        "n_sessions_total":     len(out),
        "n_sessions_with_fatigue": int(has_fc.sum()),
    }
    meta_path = OUTPUT_CSV.parent / "label_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nMeta written → {meta_path}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
