#!/usr/bin/env python3
"""
V6 -- BREATHE vs PSOPT cohort comparison (development vs external-validation).
Compares age, sex, EF-responder rate, and sessions/subject; education available
for BREATHE only. Establishes that external validation spans a genuinely
different population/site.
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from facial_signature import core as tc
from facial_signature.feature_construction import normalize_subject_id

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/V6_cohort_comparison"; OUT.mkdir(parents=True, exist_ok=True)
FEATS = tc.PRIMARY_TOP3


def main():
    # BREATHE final cohort
    b = tc.load_breathe().dropna(subset=FEATS + ["ef_responder"]).reset_index(drop=True)
    m = pd.read_csv(ROOT / "label/BREATHE_merged.csv", low_memory=False); m["subject_id"] = normalize_subject_id(m["subject_id"].astype(str))
    md = m[["subject_id", "age_demo", "gender_demo", "education_years_demo"]].drop_duplicates("subject_id")
    b = b.merge(md, on="subject_id", how="left")
    b_age = pd.to_numeric(b["age_demo"], errors="coerce")
    b_female = (pd.to_numeric(b["gender_demo"], errors="coerce") == 2).mean()  # assume 2=female
    b_edu = pd.to_numeric(b["education_years_demo"], errors="coerce")
    bw = pd.read_csv(tc.BREATHE_WINDOWS, low_memory=False); bw["subject_id"] = normalize_subject_id(bw["subject_id"])
    b_sess = bw.groupby("subject_id")["session_id"].nunique().reindex(b["subject_id"]).dropna()

    # PSOPT final cohort
    p = tc.load_psopt().dropna(subset=FEATS + ["ef_responder"]).reset_index(drop=True)
    p["record_id"] = p["subject_id"].astype(str).str.replace("P", "", regex=False)
    pr = pd.read_csv(ROOT / "label/PSOPTRCT_DATA_2026-06-29_1849.csv", low_memory=False)
    pr["record_id"] = pr["record_id"].astype(str)
    prd = pr.groupby("record_id").agg(age=("age_demos", "first"), gender=("gender", "first")).reset_index()
    p = p.merge(prd, on="record_id", how="left")
    p_age = pd.to_numeric(p["age"], errors="coerce")          # drops the few date-format entries
    p_female = (pd.to_numeric(p["gender"], errors="coerce") == 2).mean()
    pw = pd.read_csv(tc.PSOPT_WINDOWS, low_memory=False); pw["subject_id"] = pw["subject_id"].astype(str)
    pw["sn"] = pd.to_numeric(pw["session_id"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    p_sess = pw.groupby("subject_id")["sn"].nunique().reindex(p["subject_id"]).dropna()

    # tests
    age_t = stats.ttest_ind(b_age.dropna(), p_age.dropna(), equal_var=False)
    resp_ct = pd.DataFrame({"BREATHE": [b["ef_responder"].sum(), (1-b["ef_responder"]).sum()],
                            "PSOPT": [p["ef_responder"].sum(), (1-p["ef_responder"]).sum()]})
    resp_chi = stats.chi2_contingency(resp_ct.values)[1]

    rows = [
        {"variable": "N", "BREATHE": len(b), "PSOPT": len(p), "test_p": np.nan},
        {"variable": "age (mean±sd)", "BREATHE": f"{b_age.mean():.1f}±{b_age.std():.1f}", "PSOPT": f"{p_age.mean():.1f}±{p_age.std():.1f}", "test_p": round(age_t.pvalue, 4)},
        {"variable": "% female", "BREATHE": f"{100*b_female:.0f}%", "PSOPT": f"{100*p_female:.0f}%", "test_p": np.nan},
        {"variable": "education yrs (mean±sd)", "BREATHE": f"{b_edu.mean():.1f}±{b_edu.std():.1f}", "PSOPT": "n/a", "test_p": np.nan},
        {"variable": "EF-responder rate", "BREATHE": f"{b['ef_responder'].mean():.2f}", "PSOPT": f"{p['ef_responder'].mean():.2f}", "test_p": round(resp_chi, 3)},
        {"variable": "sessions/subj (median)", "BREATHE": f"{b_sess.median():.0f}", "PSOPT": f"{p_sess.median():.0f}", "test_p": np.nan},
    ]
    tab = pd.DataFrame(rows); tab.to_csv(OUT / "v6_cohort_comparison.csv", index=False)
    print("=== V6 BREATHE vs PSOPT ===")
    print(tab.to_string(index=False))

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].hist(b_age.dropna(), bins=12, alpha=0.7, color="#4C72B0", label="BREATHE")
    axes[0].hist(p_age.dropna(), bins=12, alpha=0.7, color="#DD8452", label="PSOPT")
    axes[0].set_xlabel("age"); axes[0].set_ylabel("subjects"); axes[0].set_title(f"Age (Welch p={age_t.pvalue:.3f})"); axes[0].legend()
    axes[1].bar(["BREATHE", "PSOPT"], [b["ef_responder"].mean(), p["ef_responder"].mean()], color=["#4C72B0", "#DD8452"])
    axes[1].set_ylim(0, 1); axes[1].set_ylabel("EF-responder rate"); axes[1].set_title(f"Responder rate (chi2 p={resp_chi:.2f})")
    axes[2].bar(["BREATHE", "PSOPT"], [b_sess.median(), p_sess.median()], color=["#4C72B0", "#DD8452"])
    axes[2].set_ylabel("median sessions/subject"); axes[2].set_title("Training course length")
    plt.suptitle("V6 -- Development (BREATHE) vs external (PSOPT) cohort")
    plt.tight_layout(); plt.savefig(OUT / "V6_cohort_comparison.png", dpi=200); plt.close()
    print(f"Outputs -> {OUT}")


if __name__ == "__main__":
    main()
