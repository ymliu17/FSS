"""
E4-early -- Early-session robustness of the EXTERNAL incremental value (PSOPT).
Repeats E4's external partial-correlation / incremental-R2 analysis but with the
deployment-frozen FSS computed from only the first 25% / 50% of each PSOPT
participant's sessions (BREATHE-early scaling frozen and applied to the matched
PSOPT-early window), alongside the full-course reference. Covariate base =
age, sex, education, baseline EF (the only covariates available externally).
Output: analysis_outputs/E4_external_incremental/e4_early_incremental.csv
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from facial_signature import core as tc
from facial_signature.paths import legacy
E4 = legacy("E4_external_incremental")
from facial_signature.paths import legacy
_legacy_E1_external_psopt = legacy("E1_external_psopt")
sig_from = _legacy_E1_external_psopt.sig_from
cut = _legacy_E1_external_psopt.cut
merge_breathe = _legacy_E1_external_psopt.merge_breathe
merge_psopt = _legacy_E1_external_psopt.merge_psopt
from facial_signature.core import facial_signature_score, PRIMARY_TOP3 as F, PRIMARY_DIRECTIONS as D

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/E4_external_incremental"; OUT.mkdir(parents=True, exist_ok=True)
CTRL = ["age", "sex", "edu", "ef_pre"]


def window_frozen_fss(bw, pw, kind, param):
    b = merge_breathe(sig_from(cut(bw, kind, param))) if kind else tc.load_breathe()
    p = merge_psopt(sig_from(cut(pw, kind, param))) if kind else tc.load_psopt()
    Xb = b[F].apply(pd.to_numeric, errors="coerce")
    mu, sd = Xb.mean(0), Xb.std(0).replace(0, 1)
    p = p.copy()
    p["FSS"] = facial_signature_score(p, feats=F, mu=mu, sd=sd, directions=D)
    p["ef_change"] = pd.to_numeric(p["ef_change"], errors="coerce")
    return p


def main():
    cov = E4.load_covariates()
    bw, pw = tc._prep_breathe_windows(), tc._prep_psopt_windows()
    rows = []
    for wname, kind, param in [("pct25%", "pct", 0.25), ("pct50%", "pct", 0.50), ("full", None, None)]:
        p = window_frozen_fss(bw, pw, kind, param).merge(cov, on="subject_id", how="left")
        d = p.dropna(subset=["FSS", "ef_change"] + CTRL).reset_index(drop=True)
        n = len(d); y = d["ef_change"].to_numpy(float)
        Z = d[CTRL].to_numpy(float)
        # incremental R2 (linear, variance framework)
        Z0 = np.column_stack([np.ones(n), Z]); Z1 = np.column_stack([Z0, d["FSS"].to_numpy(float)])
        r2 = lambda M: 1 - (y - M @ np.linalg.lstsq(M, y, rcond=None)[0]).var() / y.var()
        r20, r21 = r2(Z0), r2(Z1); dR2 = r21 - r20
        from scipy.stats import f as fdist
        df2 = n - Z1.shape[1]; Fst = (dR2 / 1) / ((1 - r21) / df2); pF = fdist.sf(Fst, 1, df2)
        # Spearman partial (rank partial, dof = n-k-2 via E4.partial_corr)
        Zr = np.column_stack([stats.rankdata(d[c]) for c in CTRL])
        sr, sp, _ = E4.partial_corr(stats.rankdata(d["FSS"]), stats.rankdata(y), Zr)
        raw_sr, raw_sp = stats.spearmanr(d["FSS"], y)
        rows.append({"window": wname, "n": n, "raw_spearman_r": raw_sr, "raw_spearman_p": raw_sp,
                     "spearman_partial_r": sr, "spearman_partial_p": sp,
                     "base_R2": r20, "plus_facial_R2": r21, "incr_R2": dR2, "partial_F_p": pF})
        print(f"[E4-early {wname:6s}] N={n} | Spearman partial r={sr:+.3f} p={sp:.3f} "
              f"(raw {raw_sr:+.3f}) | incr R2={dR2:.3f} pF={pF:.3f}")
    pd.DataFrame(rows).to_csv(OUT / "e4_early_incremental.csv", index=False)
    print(f"Outputs -> {OUT}/e4_early_incremental.csv")


if __name__ == "__main__":
    main()
