"""
D1c-early -- Early-session robustness of the facial signature's incremental value.
Repeats the D1c incremental analysis (FSS over two base models) but with the FSS
computed from ONLY the first 25% / 50% of each participant's BREATHE sessions,
alongside the full-course reference. Base models (behavioral, baseline) are held
fixed; only the FSS window changes, isolating whether the facial signal carries
incremental value already at early stages.
Output: analysis_outputs/D1c_incremental_two_base/d1c_early_incremental.csv
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import numpy as np, pandas as pd
from pathlib import Path
from facial_signature import core as tc
from facial_signature.paths import legacy
D1c = legacy("D1c_incremental_two_base")
from facial_signature.paths import legacy
_legacy_E1_external_psopt = legacy("E1_external_psopt")
sig_from = _legacy_E1_external_psopt.sig_from
cut = _legacy_E1_external_psopt.cut
from facial_signature.feature_construction import normalize_subject_id

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/D1c_incremental_two_base"; OUT.mkdir(parents=True, exist_ok=True)
F = tc.PRIMARY_TOP3
BASES = [(["fat_mean", "acc_mean", "iiv_mean"], "session-process (fatigue+accuracy+IIV-RT)"),
         (["age", "sex", "education_years", "adsct"], "baseline-characteristics (age+sex+edu+adsct)"),
         (["age", "sex", "education_years", "adsct", "ef_pre"], "baseline-characteristics + baseline EF")]


def early_features(bw, kind, param):
    """Rebuild the 3-AU features from an early BREATHE window; cols named as F."""
    sig = sig_from(cut(bw, kind, param))
    sig["subject_id"] = normalize_subject_id(sig["subject_id"].astype(str))
    return sig[["subject_id"] + F].copy()


def main():
    base = D1c.assemble()                      # covariates + labels + full-course F + FSS
    base["subject_id"] = normalize_subject_id(base["subject_id"].astype(str))
    cov = base.drop(columns=F + ["FSS"])       # keep everything except facial cols
    bw = tc._prep_breathe_windows()

    rows = []
    for wname, kind, param in [("pct25%", "pct", 0.25), ("pct50%", "pct", 0.50), ("full", "pct", 1.0)]:
        ef = early_features(bw, kind, param)
        d = cov.merge(ef, on="subject_id", how="left")
        d["FSS"] = tc.facial_signature_score(d, feats=F, directions=tc.PRIMARY_DIRECTIONS)
        for base_cols, tag in BASES:
            r = D1c.incr(d, base_cols, f"{tag} @ {wname}")
            r["window"] = wname
            rows.append(r)
    out = pd.DataFrame(rows)[["window", "base_model", "n", "base_R2", "plus_facial_R2",
                              "incr_R2", "partial_F_p", "spearman_partial_r", "spearman_partial_p",
                              "base_auroc", "plus_facial_auroc", "dAUROC", "dAUROC_lo", "dAUROC_hi"]]
    out.to_csv(OUT / "d1c_early_incremental.csv", index=False)
    print(f"\nOutputs -> {OUT}/d1c_early_incremental.csv")


if __name__ == "__main__":
    main()
