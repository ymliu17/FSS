#!/usr/bin/env python3
"""
Export a single BREATHE master CSV, one row per subject, with:
  - subject_id
  - demographics: age, sex, education_years
  - group: cognitive_status (0=HC/CN, 1=MCI) + randomization arm
  - baseline cognition: ef_pre (+ em_pre)
  - post-intervention cognition: ef_post (+ em_post), ef_change, ef_responder
  - subject-level 3 AU features (the primary top-3)
  - single composite AU score (equal-weight Facial Signature Score)
  - baseline (T1) network FC  -> fc_T1_<pair>
  - post-intervention (T2) network FC -> fc_T2_<pair>
  - z-transformed FC change (z-score of T2-T1 across subjects) -> fcZ_change_<pair>
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
from facial_signature import core as tc
from facial_signature.feature_construction import normalize_subject_id

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/breathe_master_table"; OUT.mkdir(parents=True, exist_ok=True)
FEATS = tc.PRIMARY_TOP3
AU_SHORT = {FEATS[0]: "AU17_sd_session_sd", FEATS[1]: "AU17_median_session_range",
            FEATS[2]: "AU10_sd_early_late_change"}


def main():
    # ---- signatures + EF/EM outcomes (already merged, per-subject) ----
    b = tc.load_breathe()

    # ---- composite (equal-weight facial signature score, cohort z) ----
    b = b.copy()
    b["facial_signature_score"] = tc.facial_signature_score(b, FEATS)

    # drop the signature file's own (stale) demographics; use BREATHE_merged as
    # the source of truth (carries the corrected label for one participant;
    # see docs/data_dictionary.md)
    b = b.drop(columns=[c for c in ["age", "sex", "education", "cognitive_status",
                                    "treatment_group"] if c in b.columns])

    # ---- demographics + arm + cognitive status ----
    m = pd.read_csv(ROOT / "label/BREATHE_merged.csv", low_memory=False)
    m["subject_id"] = normalize_subject_id(m["subject_id"].astype(str))
    demo = m[["subject_id", "age_demo", "gender_demo", "education_years_demo",
              "randomization", "cognitive_status"]].drop_duplicates("subject_id")

    # ---- functional connectivity: T1 (baseline), T2 (post), z(change) ----
    fc = pd.read_csv(ROOT / "label/fc_breathe_8network.csv", low_memory=False)
    fc["subject_id"] = normalize_subject_id(fc["ID"].astype(str).str.replace("sub-", "", regex=False))
    net_cols = [c for c in fc.columns if c not in ("ID", "timepoint", "subject_id")]
    t1 = fc[fc["timepoint"] == "T1"].set_index("subject_id")[net_cols]
    t2 = fc[fc["timepoint"] == "T2"].set_index("subject_id")[net_cols]
    fc_t1 = t1.rename(columns={c: f"fc_T1_{c}" for c in net_cols}).reset_index()
    fc_t2 = t2.rename(columns={c: f"fc_T2_{c}" for c in net_cols}).reset_index()

    # change T2-T1 (only subjects with both), then z-score each pair across subjects
    common = t1.index.intersection(t2.index)
    chg = (t2.loc[common] - t1.loc[common])
    chgz = (chg - chg.mean(axis=0)) / chg.std(axis=0, ddof=0)
    chgz = chgz.rename(columns={c: f"fcZ_change_{c}" for c in net_cols}).reset_index()

    # ---- head motion (mean FD, resting run 1); T1 = baseline, T2 = post ----
    fd = pd.read_csv(ROOT / "label/breathe_mean_fd_all_timepoints.csv", low_memory=False)
    fd["subject_id"] = normalize_subject_id(fd["ID"].astype(str).str.replace("sub-", "", regex=False))
    fd["FD_rest_run1"] = pd.to_numeric(fd["FD_rest_run1"], errors="coerce")
    fd_t1 = fd[fd["timepoint"] == "T1"][["subject_id", "FD_rest_run1"]].rename(columns={"FD_rest_run1": "meanFD_T1"})
    fd_t2 = fd[fd["timepoint"] == "T2"][["subject_id", "FD_rest_run1"]].rename(columns={"FD_rest_run1": "meanFD_T2"})

    # ---- assemble ----
    df = (b.merge(demo, on="subject_id", how="left")
            .merge(fd_t1, on="subject_id", how="left")
            .merge(fd_t2, on="subject_id", how="left")
            .merge(fc_t1, on="subject_id", how="left")
            .merge(fc_t2, on="subject_id", how="left")
            .merge(chgz, on="subject_id", how="left"))

    df = df.rename(columns={
        "age_demo": "age", "gender_demo": "sex", "education_years_demo": "education_years",
        "cognitive_status": "cognitive_status_0HC_1MCI", "randomization": "randomization_arm",
        **AU_SHORT,
    })

    # ---- keep only the subjects actually used in discovery: complete primary
    #      top-3 features + EF outcome (this is the set D1 LOSO trains/tests on) ----
    n_before = len(df)
    df = df.dropna(subset=list(AU_SHORT.values()) + ["ef_change", "ef_responder"]).reset_index(drop=True)
    print(f"[discovery filter] {n_before} -> {len(df)} subjects (complete top-3 + EF outcome)")

    # ---- z-standardized change scores (within discovery cohort) for cross-outcome comparability ----
    for c in ["ef_change", "em_change"]:
        v = pd.to_numeric(df[c], errors="coerce")
        df[f"{c}_z"] = (v - v.mean()) / v.std()

    lead = ["subject_id", "age", "sex", "education_years",
            "cognitive_status_0HC_1MCI", "randomization_arm",
            "meanFD_T1", "meanFD_T2",
            "ef_pre", "ef_post", "ef_change", "ef_change_z", "ef_responder",
            "em_pre", "em_post", "em_change", "em_change_z", "em_responder",
            AU_SHORT[FEATS[0]], AU_SHORT[FEATS[1]], AU_SHORT[FEATS[2]],
            "facial_signature_score"]
    lead = [c for c in lead if c in df.columns]

    # ---- availability flags for the neuroimaging subset ----
    df["has_fc_T1"] = df[[c for c in df.columns if c.startswith("fc_T1_")]].notna().all(axis=1).astype(int)
    df["has_fc_T2"] = df[[c for c in df.columns if c.startswith("fc_T2_")]].notna().all(axis=1).astype(int)
    df["has_fc_change"] = df[[c for c in df.columns if c.startswith("fcZ_change_")]].notna().all(axis=1).astype(int)
    lead = lead + ["has_fc_T1", "has_fc_T2", "has_fc_change"]

    fc_ordered = ([c for c in df.columns if c.startswith("fc_T1_")]
                  + [c for c in df.columns if c.startswith("fc_T2_")]
                  + [c for c in df.columns if c.startswith("fcZ_change_")])
    df = df[lead + fc_ordered]

    out = OUT / "breathe_master_table.csv"
    df.to_csv(out, index=False)
    print(f"[export] N={len(df)} subjects, {df.shape[1]} columns -> {out}")
    print(f"  demographics/outcomes/AU/composite cols: {len(lead)}")
    print(f"  FC cols: T1={sum(c.startswith('fc_T1_') for c in df.columns)}, "
          f"T2={sum(c.startswith('fc_T2_') for c in df.columns)}, "
          f"zChange={sum(c.startswith('fcZ_change_') for c in df.columns)}")
    print(f"  subjects with any T1 FC: {df.filter(like='fc_T1_').notna().any(axis=1).sum()}; "
          f"with T2 FC: {df.filter(like='fc_T2_').notna().any(axis=1).sum()}; "
          f"with zChange: {df.filter(like='fcZ_change_').notna().any(axis=1).sum()}")


if __name__ == "__main__":
    main()
