#!/usr/bin/env python3
"""
V3 -- Sample flow (CONSORT-style) + data-quality reporting for both cohorts.
Traces subject attrition from raw signatures -> EF label -> final analysis N,
and summarizes face-capture quality (has_face rate, valid windows/subject,
sessions/subject).
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from facial_signature import core as tc
from facial_signature.feature_construction import normalize_subject_id, read_outcomes

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/V3_sample_flow_quality"; OUT.mkdir(parents=True, exist_ok=True)
FEATS = tc.PRIMARY_TOP3


def main():
    flow = []

    # ---- BREATHE flow ----
    bsig = pd.read_csv(tc.BREATHE_SIG, low_memory=False); bsig["subject_id"] = normalize_subject_id(bsig["subject_id"])
    bsig = bsig.drop(columns=[c for c in ["ef_pre", "ef_post", "ef_change", "ef_responder", "em_pre", "em_post", "em_change", "em_responder"] if c in bsig.columns])
    n_bsig = bsig["subject_id"].nunique()
    bo = read_outcomes(tc.EF_LABELS, tc.EM_LABELS)
    n_ef = bsig.merge(bo, on="subject_id", how="inner").dropna(subset=["ef_responder", "ef_change"])["subject_id"].nunique()
    bfin = tc.load_breathe().dropna(subset=FEATS + ["ef_responder", "ef_change"])
    n_bfin = bfin["subject_id"].nunique()
    flow.append(("BREATHE", "subjects with facial signature", n_bsig))
    flow.append(("BREATHE", "∩ with EF pre/post outcome", n_ef))
    flow.append(("BREATHE", "final analysis (top-3 + EF complete)", n_bfin))

    # BREATHE quality from windows
    bw = pd.read_csv(tc.BREATHE_WINDOWS, low_memory=False); bw["subject_id"] = normalize_subject_id(bw["subject_id"])
    has_face_rate = bw["has_face"].fillna(False).mean()
    bwf = bw[bw["has_face"].fillna(False)]
    b_valid_win = bwf.groupby("subject_id").size()
    b_sessions = bw.groupby("subject_id")["session_id"].nunique()

    # ---- PSOPT flow ----
    psig = pd.read_csv(tc.PSOPT_SIG, low_memory=False); psig["subject_id"] = psig["subject_id"].astype(str)
    n_psig = psig["subject_id"].nunique()
    pl = pd.read_csv(tc.PSOPT_LABELS); pl["subject_id"] = pl["subject_id"].astype(str)
    n_pusable = pl[pl["usable_strict"] == True]["subject_id"].nunique()
    pfin = tc.load_psopt().dropna(subset=FEATS + ["ef_responder", "ef_change"])
    n_pfin = pfin["subject_id"].nunique()
    flow.append(("PSOPT", "subjects with facial signature", n_psig))
    flow.append(("PSOPT", "∩ usable EF (usable_strict)", n_pusable))
    flow.append(("PSOPT", "final analysis (top-3 + EF complete)", n_pfin))

    pw = pd.read_csv(tc.PSOPT_WINDOWS, low_memory=False); pw["subject_id"] = pw["subject_id"].astype(str)
    pw["session_number"] = pd.to_numeric(pw["session_id"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    p_valid_win = pw.groupby("subject_id").size()
    p_sessions = pw.groupby("subject_id")["session_number"].nunique()

    fdf = pd.DataFrame(flow, columns=["cohort", "stage", "n"])
    fdf.to_csv(OUT / "v3_sample_flow.csv", index=False)
    print("=== SAMPLE FLOW ===")
    for _, r in fdf.iterrows():
        print(f"  {r['cohort']:8s} {r['stage']:40s} N={r['n']}")

    qual = pd.DataFrame([
        {"cohort": "BREATHE", "has_face_window_rate": has_face_rate,
         "sessions_per_subj_median": b_sessions.median(), "sessions_iqr": f"{b_sessions.quantile(.25):.0f}-{b_sessions.quantile(.75):.0f}",
         "valid_windows_per_subj_median": b_valid_win.median(), "valid_windows_iqr": f"{b_valid_win.quantile(.25):.0f}-{b_valid_win.quantile(.75):.0f}"},
        {"cohort": "PSOPT", "has_face_window_rate": np.nan,
         "sessions_per_subj_median": p_sessions.median(), "sessions_iqr": f"{p_sessions.quantile(.25):.0f}-{p_sessions.quantile(.75):.0f}",
         "valid_windows_per_subj_median": p_valid_win.median(), "valid_windows_iqr": f"{p_valid_win.quantile(.25):.0f}-{p_valid_win.quantile(.75):.0f}"},
    ])
    qual.to_csv(OUT / "v3_data_quality.csv", index=False)
    print("\n=== DATA QUALITY ===")
    print(f"  BREATHE: has_face window rate={has_face_rate:.2f}; sessions/subj median={b_sessions.median():.0f} "
          f"({b_sessions.quantile(.25):.0f}-{b_sessions.quantile(.75):.0f}); valid windows/subj median={b_valid_win.median():.0f}")
    print(f"  PSOPT:   sessions/subj median={p_sessions.median():.0f} "
          f"({p_sessions.quantile(.25):.0f}-{p_sessions.quantile(.75):.0f}); valid windows/subj median={p_valid_win.median():.0f}")

    # figure: flow bars + quality distributions
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    ax = axes[0]
    for i, coh in enumerate(["BREATHE", "PSOPT"]):
        sub = fdf[fdf["cohort"] == coh]
        ax.bar(np.arange(3) + i*0.4, sub["n"], 0.38, label=coh, color=["#4C72B0", "#DD8452"][i])
    ax.set_xticks(np.arange(3) + 0.2); ax.set_xticklabels(["signature", "+EF outcome", "final"], fontsize=9)
    ax.set_ylabel("N subjects"); ax.set_title("V3 Sample flow (attrition)"); ax.legend()
    for i, coh in enumerate(["BREATHE", "PSOPT"]):
        for j, v in enumerate(fdf[fdf["cohort"] == coh]["n"].values):
            ax.text(j + i*0.4, v + 1, str(v), ha="center", fontsize=8)

    axes[1].hist(b_sessions, bins=range(0, int(b_sessions.max())+2), color="#4C72B0", alpha=0.7, label="BREATHE")
    axes[1].hist(p_sessions, bins=range(0, int(p_sessions.max())+2), color="#DD8452", alpha=0.7, label="PSOPT")
    axes[1].set_xlabel("sessions per subject"); axes[1].set_ylabel("subjects"); axes[1].set_title("V3 Sessions/subject"); axes[1].legend()

    axes[2].hist(b_valid_win, bins=20, color="#4C72B0", alpha=0.7, label="BREATHE")
    axes[2].hist(p_valid_win, bins=20, color="#DD8452", alpha=0.7, label="PSOPT")
    axes[2].set_xlabel("valid (face) windows per subject"); axes[2].set_ylabel("subjects"); axes[2].set_title("V3 Valid windows/subject"); axes[2].legend()
    plt.suptitle("V3 -- Sample flow & data quality")
    plt.tight_layout(); plt.savefig(OUT / "V3_sample_flow_quality.png", dpi=200); plt.close()
    print(f"Outputs -> {OUT}")


if __name__ == "__main__":
    main()
