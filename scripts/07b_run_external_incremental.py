"""
E4 -- External incremental value of the facial signature over baseline / demographic
predictors, in PSOPT. Mirrors the BREATHE D1b analysis but on the independent cohort.

BREATHE (D1b): facial top-3 added modest, borderline value over age/sex/edu/ef_pre
(nested AUROC 0.748->0.802, dAUROC +0.054 p=0.16; continuous dR2=0.035 p=0.06; only
AU10 survived adjustment). E4 asks whether ANY incremental facial signal transports.

Design rules (audit-consistent):
  * frozen BREATHE signature (PRIMARY_TOP3 / PRIMARY_DIRECTIONS); no selection on PSOPT.
  * PRIMARY external readout = PARTIAL CORRELATION of FSS with ef_change controlling
    age/sex/education/ef_pre (single d.f. -> far less power-hungry than a 7-predictor
    model comparison at N~40).
  * SECONDARY (EXPLORATORY, underpowered): nested-LOSO AUROC of covariates-only (M0)
    vs covariates+FSS (M2), + incremental partial-F on continuous ef_change.
  * N~40 -> all model-comparison numbers are exploratory with wide CIs.

Outputs: analysis_outputs/E4_external_incremental/
  - e4_partial_correlation.csv
  - e4_incremental_models.csv
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from pathlib import Path

from facial_signature.core import (SEED, load_breathe, load_psopt,
                         facial_signature_score, PRIMARY_TOP3, PRIMARY_DIRECTIONS,
                         SECONDARY_3AU, SECONDARY_3AU_DIRECTIONS)

OUT = ROOT / "analysis_outputs/E4_external_incremental"
OUT.mkdir(parents=True, exist_ok=True)
NEW_PSOPT = ROOT / "label/PSOPTRCT_DATA_2026-07-14_1049.csv"
PSOPT_LABELS = ROOT / "label/psopt_ef_responder_labels_4task.csv"


def load_covariates():
    d = pd.read_csv(NEW_PSOPT, low_memory=False, dtype=str)
    idc = "record_id"
    d = d[d["age_demos"].notna()].copy()
    d["subject_id"] = "P" + d[idc].astype(str)
    d["age"] = pd.to_numeric(d["age_demos"], errors="coerce")
    d["sex"] = pd.to_numeric(d["gender"], errors="coerce")            # 1/2
    d["edu"] = pd.to_numeric(d["stnedu_years_demos"], errors="coerce").replace(999, np.nan)  # standardized years; 999 = unknown
    cov = d[["subject_id", "age", "sex", "edu"]].drop_duplicates("subject_id")
    # ef_pre from labels
    pl = pd.read_csv(PSOPT_LABELS)
    pl["subject_id"] = pl["subject_id"].astype(str)
    pl["ef_pre"] = pd.to_numeric(pl["ef_pre"], errors="coerce")
    return cov.merge(pl[["subject_id", "ef_pre"]], on="subject_id", how="left")


def partial_corr(x, y, Z):
    """partial corr(x,y | Z) via residualization; returns (r, p, n)."""
    m = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
    x, y, Z = x[m], y[m], Z[m]
    n = len(x)
    Zc = np.column_stack([np.ones(n), Z])
    rx = x - Zc @ np.linalg.lstsq(Zc, x, rcond=None)[0]
    ry = y - Zc @ np.linalg.lstsq(Zc, y, rcond=None)[0]
    r, _ = stats.pearsonr(rx, ry)
    k = Z.shape[1]
    dof = n - k - 2
    t = r * np.sqrt(dof / max(1e-12, 1 - r**2))
    p = 2 * stats.t.sf(abs(t), dof)
    return r, p, n


def run_signature(tag, feats, directions):
    print(f"\n========== {tag} ({'+'.join(feats)}) ==========")
    # frozen BREATHE scaling
    b = load_breathe()
    Xb = b[feats].apply(pd.to_numeric, errors="coerce")
    mu, sd = Xb.mean(axis=0), Xb.std(axis=0).replace(0, 1)

    p = load_psopt().merge(load_covariates(), on="subject_id", how="left")
    p["FSS"] = facial_signature_score(p, feats=feats, mu=mu, sd=sd, directions=directions)
    p["ef_change"] = pd.to_numeric(p["ef_change"], errors="coerce")
    d = p.dropna(subset=["FSS", "ef_change", "age", "sex", "edu", "ef_pre"]).reset_index(drop=True)
    print(f"[E4] PSOPT with FSS + full covariates + ef_change: N={len(d)}")
    suffix = "" if tag == "primary" else f"_{tag}"

    # ---- PRIMARY: partial correlation FSS ~ ef_change | age,sex,edu,ef_pre
    Z = d[["age", "sex", "edu", "ef_pre"]].to_numpy(float)
    raw_r, raw_p = stats.pearsonr(d["FSS"], d["ef_change"])
    pr, pp, n = partial_corr(d["FSS"].to_numpy(float), d["ef_change"].to_numpy(float), Z)
    # rank (Spearman) partial = partial correlation on ranks; uses the same
    # partial_corr helper, so the p-value uses the proper dof = n - k - 2
    # (k=4 covariates), consistent with the Pearson partial above.
    Zr = np.column_stack([stats.rankdata(d[c]) for c in ["age", "sex", "edu", "ef_pre"]])
    sr, sp, _ = partial_corr(stats.rankdata(d["FSS"]), stats.rankdata(d["ef_change"]), Zr)
    raw_sr, raw_sp = stats.spearmanr(d["FSS"], d["ef_change"])
    print(f"[E4] raw   corr(FSS, ef_change)          Pearson r={raw_r:+.3f} p={raw_p:.3f} | Spearman r={raw_sr:+.3f} p={raw_sp:.3f}")
    print(f"[E4] PARTIAL corr | age,sex,edu,ef_pre   Pearson r={pr:+.3f} p={pp:.3f} | Spearman r={sr:+.3f} p={sp:.3f} (n={n})")
    pd.DataFrame([
        {"model": "raw", "method": "pearson", "r": raw_r, "p": raw_p, "n": len(d), "controls": "none"},
        {"model": "raw", "method": "spearman", "r": raw_sr, "p": raw_sp, "n": len(d), "controls": "none"},
        {"model": "partial", "method": "pearson", "r": pr, "p": pp, "n": n, "controls": "age+sex+edu+ef_pre"},
        {"model": "partial", "method": "spearman", "r": sr, "p": sp, "n": n, "controls": "age+sex+edu+ef_pre"},
    ]).to_csv(OUT / f"e4_partial_correlation{suffix}.csv", index=False)

    # ---- SECONDARY (exploratory): incremental partial-F on continuous ef_change
    m0 = smf.ols("ef_change ~ age + sex + edu + ef_pre", data=d).fit()
    m2 = smf.ols("ef_change ~ age + sex + edu + ef_pre + FSS", data=d).fit()
    dR2 = m2.rsquared - m0.rsquared
    from statsmodels.stats.anova import anova_lm
    ftab = anova_lm(m0, m2)
    F = ftab["F"].iloc[-1]; pF = ftab["Pr(>F)"].iloc[-1]
    print(f"[E4] continuous incremental: R2 {m0.rsquared:.3f}->{m2.rsquared:.3f} "
          f"(dR2={dR2:.3f}), partial F={F:.2f} p={pF:.3f}")

    # ---- SECONDARY (exploratory): nested-LOSO AUROC M0 vs M2 (ef_responder)
    d["ef_responder"] = (d["ef_change"] > 0).astype(int)
    y = d["ef_responder"].to_numpy()
    def nested_auroc(cols):
        probs = np.full(len(d), np.nan)
        for i in range(len(d)):
            tr = np.ones(len(d), bool); tr[i] = False
            sc = StandardScaler().fit(d.loc[tr, cols])
            Xtr = sc.transform(d.loc[tr, cols]); Xte = sc.transform(d.loc[[i], cols])
            lr = LogisticRegression(max_iter=1000).fit(Xtr, y[tr])
            probs[i] = lr.predict_proba(Xte)[0, 1]
        return roc_auc_score(y, probs)
    cov_cols = ["age", "sex", "edu", "ef_pre"]
    auc_m0 = nested_auroc(cov_cols)
    auc_m2 = nested_auroc(cov_cols + ["FSS"])
    print(f"[E4] nested LOSO AUROC (EXPLORATORY, N={len(d)}): "
          f"M0 cov={auc_m0:.3f}  M2 cov+FSS={auc_m2:.3f}  dAUROC={auc_m2-auc_m0:+.3f}")

    pd.DataFrame([
        {"model": "M0 covariates", "R2": m0.rsquared, "nested_auroc": auc_m0},
        {"model": "M2 cov+FSS", "R2": m2.rsquared, "nested_auroc": auc_m2},
        {"model": "delta", "R2": dR2, "nested_auroc": auc_m2 - auc_m0},
        {"model": "partialF_p", "R2": pF, "nested_auroc": np.nan},
    ]).to_csv(OUT / f"e4_incremental_models{suffix}.csv", index=False)

    print(f"[E4] SUMMARY [{tag}]: external incremental facial signal is "
          f"{'present' if pp < 0.05 else 'not significant'} at N={len(d)} "
          f"(partial r={pr:+.3f}, p={pp:.3f}); model-comparison numbers exploratory (underpowered).")
    return {"tag": tag, "n": len(d), "raw_r": raw_r, "partial_r": pr, "partial_p": pp,
            "dR2": dR2, "dAUROC": auc_m2 - auc_m0}


if __name__ == "__main__":
    np.random.seed(SEED)
    from facial_signature import core as _tc
    res = [run_signature("primary", PRIMARY_TOP3, PRIMARY_DIRECTIONS),
           run_signature("retired_2AU", _tc.RETIRED_2AU, _tc.RETIRED_2AU_DIRECTIONS)]
    print("\n=== E4 COMPARISON ===")
    print(pd.DataFrame(res).to_string(index=False))
