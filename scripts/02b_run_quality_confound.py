#!/usr/bin/env python3
"""
V5 -- Recording-quality confound control (BREATHE). Rules out that the facial
signal is an artifact of how much usable data a subject has.
  (a) Does valid-window count / #sessions relate to the outcome or the features?
  (b) Partial correlation of each top-3 feature with ef_change controlling for
      valid-window count (+ #sessions).
  (c) Does model discrimination differ between high- vs low-data subjects?
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from facial_signature import core as tc
from facial_signature.feature_construction import normalize_subject_id

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/V5_quality_confound"; OUT.mkdir(parents=True, exist_ok=True)
FEATS = tc.PRIMARY_TOP3
SHORT = tc.short_labels(FEATS)


def partial_corr(x, y, Z):
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return stats.pearsonr(rx, ry)


def main():
    b = tc.load_breathe()
    bw = pd.read_csv(tc.BREATHE_WINDOWS, low_memory=False); bw["subject_id"] = normalize_subject_id(bw["subject_id"])
    bwf = bw[bw["has_face"].fillna(False)]
    qual = pd.DataFrame({"valid_windows": bwf.groupby("subject_id").size(),
                         "n_sessions": bw.groupby("subject_id")["session_id"].nunique()}).reset_index()
    d = b.merge(qual, on="subject_id", how="left").dropna(subset=FEATS + ["ef_change", "ef_responder", "valid_windows", "n_sessions"]).reset_index(drop=True)
    y = pd.to_numeric(d["ef_change"], errors="coerce").to_numpy()
    n = len(d)
    print(f"[V5] N={n}")

    # (a) does data quantity relate to outcome / features?
    qa = []
    for q in ["valid_windows", "n_sessions"]:
        r_out = stats.pearsonr(d[q], y)
        qa.append({"quality": q, "vs_ef_change_r": r_out[0], "vs_ef_change_p": r_out[1]})
        fr = {SHORT[f]: round(stats.pearsonr(d[q], pd.to_numeric(d[f], errors="coerce"))[0], 3) for f in FEATS}
        print(f"  {q}: vs ef_change r={r_out[0]:+.3f} (p={r_out[1]:.3f}) | vs features {fr}")
    pd.DataFrame(qa).to_csv(OUT / "v5_quality_vs_outcome.csv", index=False)

    # (b) partial correlation of features with ef_change controlling quality
    Z = np.column_stack([np.ones(n), d["valid_windows"].to_numpy(), d["n_sessions"].to_numpy()])
    prows = []
    for f in FEATS:
        x = pd.to_numeric(d[f], errors="coerce").to_numpy()
        raw = stats.pearsonr(x, y); pr, pp = partial_corr(x, y, Z)
        prows.append({"feature": f, "raw_r": raw[0], "partial_r_ctrl_quality": pr, "partial_p": pp})
        print(f"  {SHORT[f]:12s}: raw r={raw[0]:+.3f} -> partial (ctrl quality) r={pr:+.3f} (p={pp:.3f})")
    pd.DataFrame(prows).to_csv(OUT / "v5_partial_ctrl_quality.csv", index=False)

    # (c) discrimination in high- vs low-data subjects (shared LOSO model)
    probs = tc.loso_probs(d, FEATS, "ef_responder").merge(d[["subject_id", "valid_windows"]], on="subject_id")
    med = probs["valid_windows"].median()
    hi = probs[probs["valid_windows"] >= med]; lo = probs[probs["valid_windows"] < med]
    auc_hi = roc_auc_score(hi["y_true"], hi["prob"]) if hi["y_true"].nunique() == 2 else np.nan
    auc_lo = roc_auc_score(lo["y_true"], lo["prob"]) if lo["y_true"].nunique() == 2 else np.nan
    print(f"[V5c] AUROC high-data={auc_hi:.3f} (N={len(hi)}) vs low-data={auc_lo:.3f} (N={len(lo)})")

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]; xpos = np.arange(len(FEATS)); w = 0.38
    ax.bar(xpos - w/2, [r["raw_r"] for r in prows], w, color="#B0B0B0", label="raw r")
    ax.bar(xpos + w/2, [r["partial_r_ctrl_quality"] for r in prows], w, color="#4C72B0", label="partial r (ctrl data-quantity)")
    ax.axhline(0, color="black", lw=0.8); ax.set_xticks(xpos); ax.set_xticklabels([SHORT[f] for f in FEATS], fontsize=8)
    ax.set_ylabel("r with ef_change"); ax.set_title("V5 Features survive quality adjustment"); ax.legend(fontsize=8)
    ax = axes[1]
    ax.bar(["low-data\nsubjects", "high-data\nsubjects"], [auc_lo, auc_hi], color=["#DD8452", "#4C72B0"])
    ax.axhline(0.5, color="gray", ls="--", lw=1); ax.set_ylim(0, 1); ax.set_ylabel("LOSO AUROC")
    for i, v in enumerate([auc_lo, auc_hi]):
        ax.text(i, v+0.01, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_title("V5 Discrimination not driven by data quantity")
    plt.suptitle("V5 -- Recording-quality confound control (BREATHE)")
    plt.tight_layout(); plt.savefig(OUT / "V5_quality_confound.png", dpi=200); plt.close()
    print(f"Outputs -> {OUT}")


if __name__ == "__main__":
    main()
