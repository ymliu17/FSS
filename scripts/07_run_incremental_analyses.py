"""
D1c -- Incremental value of the facial signature (equal-weight FSS, 1 df) over two
interpretable base models, BREATHE-internal:
  (1) session-related process measures: mean fatigue + mean reaction time
  (2) baseline patient characteristics: age, sex, education, AD-signature cortical
      thickness (adsct_jack); and (2b) additionally baseline EF (ef_pre).
Outcome = ef_change. Reports base R2, +FSS R2, incremental R2, partial F-test p
(df1=1), and nested leave-one-subject-out AUROC (base vs base+FSS) with bootstrap
ΔAUROC CI. Rank (Spearman) partial correlations reported as sensitivity.
Output: analysis_outputs/D1c_incremental_two_base/d1c_two_base.csv
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import f as fdist
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from facial_signature import core as tc
from facial_signature.paths import legacy
D1b = legacy("D1b_covariate_incremental")
from facial_signature.feature_construction import normalize_subject_id

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/D1c_incremental_two_base"; OUT.mkdir(parents=True, exist_ok=True)
F = tc.PRIMARY_TOP3; SEED = 42


def assemble():
    b = tc.load_breathe(); b["FSS"] = tc.facial_signature_score(b, F)
    b["subject_id"] = normalize_subject_id(b["subject_id"].astype(str))
    b["age"] = pd.to_numeric(b["age"], errors="coerce"); b["sex"] = pd.to_numeric(b["sex"], errors="coerce")
    mt = pd.read_csv(ROOT / "analysis_outputs/breathe_master_table/breathe_master_table.csv")
    mt["subject_id"] = normalize_subject_id(mt["subject_id"].astype(str))
    b = b.merge(mt[["subject_id", "education_years"]], on="subject_id", how="left")
    m = pd.read_csv(ROOT / "label/BREATHE_merged.csv", low_memory=False)
    m["subject_id"] = normalize_subject_id(m["subject_id"].astype(str))
    ad = m[["subject_id", "adsct_jack.1"]].copy()
    ad["adsct"] = pd.to_numeric(ad["adsct_jack.1"], errors="coerce")
    ad = ad.dropna(subset=["adsct"]).drop_duplicates("subject_id")
    b = b.merge(ad[["subject_id", "adsct"]], on="subject_id", how="left")
    b = b.merge(D1b.build_fatigue()[["subject_id", "fat_mean"]], on="subject_id", how="left")
    b = b.merge(D1b.build_rt()[["subject_id", "rt_mean"]], on="subject_id", how="left")
    b = b.merge(D1b.build_accuracy()[["subject_id", "acc_mean"]], on="subject_id", how="left")
    # IIV-RT coefficient of variation (intra-individual RT variability), same construction as build_rt
    mi = pd.read_csv(ROOT / "label/BREATHE_merged.csv", low_memory=False)
    mi["subject_id"] = normalize_subject_id(mi["subject_id"].astype(str))
    icols = [f"{t}_iivrt_cv" for t in D1b.RT_TASKS if f"{t}_iivrt_cv" in mi.columns]
    for c in icols:
        v = pd.to_numeric(mi[c], errors="coerce"); mi[c] = (v - v.mean()) / v.std()
    mi["iiv"] = mi[icols].mean(axis=1, skipna=True)
    iiv = D1b.subject_level_course(mi[["subject_id", "session", "iiv"]], "session", "iiv")
    b = b.merge(iiv[["subject_id", "iiv_mean"]], on="subject_id", how="left")
    return b


def incr(b, base_cols, tag):
    d = b.dropna(subset=F + ["ef_change", "ef_responder", "FSS"] + base_cols).reset_index(drop=True)
    y = d["ef_change"].to_numpy(); n = len(d)
    Z0 = np.column_stack([np.ones(n)] + [d[c].to_numpy(float) for c in base_cols])
    Z1 = np.column_stack([Z0, d["FSS"].to_numpy(float)])
    r2 = lambda Z: 1 - (y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]).var() / y.var()
    r20, r21 = r2(Z0), r2(Z1); dR2 = r21 - r20
    df2 = n - Z1.shape[1]; Fst = (dR2 / 1) / ((1 - r21) / df2); pF = fdist.sf(Fst, 1, df2)
    # partial Spearman (sensitivity): rank-residualise FSS and y on base_cols
    def presid(v):
        vr = stats.rankdata(v); Zr = np.column_stack([np.ones(n)] + [stats.rankdata(d[c]) for c in base_cols])
        return vr - Zr @ np.linalg.lstsq(Zr, vr, rcond=None)[0]
    sp_r, sp_p = stats.pearsonr(presid(d["FSS"].to_numpy(float)), presid(y))
    # fixed-signature LOSO AUROC: features FIXED, but FSS standardization + classifier
    # re-estimated on the training fold only (held-out participant does not influence
    # its own FSS scaling -> fully out-of-sample preprocessing).
    yr = d["ef_responder"].astype(int).to_numpy()
    dirs = tc.PRIMARY_DIRECTIONS
    def fss_foldwise(tr_mask):
        Xf = d[F].apply(pd.to_numeric, errors="coerce")
        mu = Xf[tr_mask].mean(); sd = Xf[tr_mask].std().replace(0, 1)
        signs = pd.Series({f: dirs.get(f, 1) for f in F})
        Z = ((Xf - mu) / sd) * signs
        return Z.mean(axis=1).to_numpy()
    def loso(cols, add_fss):
        pr = np.full(n, np.nan)
        for i in range(n):
            tr = np.ones(n, bool); tr[i] = False
            Xtr = d.loc[tr, cols].to_numpy(float); Xte = d.iloc[[i]][cols].to_numpy(float)
            if add_fss:
                f_all = fss_foldwise(tr)  # train-only feature scaling
                Xtr = np.column_stack([Xtr, f_all[tr]]); Xte = np.column_stack([Xte, f_all[i]])
            sc = StandardScaler().fit(Xtr)
            lr = LogisticRegression(C=1, class_weight="balanced", max_iter=2000).fit(sc.transform(Xtr), yr[tr])
            pr[i] = lr.predict_proba(sc.transform(Xte))[0, 1]
        return pr
    p0, p1 = loso(base_cols, False), loso(base_cols, True)
    a0, a1 = roc_auc_score(yr, p0), roc_auc_score(yr, p1)
    rng = np.random.default_rng(SEED); dd = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        if len(np.unique(yr[idx])) > 1:
            dd.append(roc_auc_score(yr[idx], p1[idx]) - roc_auc_score(yr[idx], p0[idx]))
    lo, hi = np.percentile(dd, [2.5, 97.5])
    row = {"base_model": tag, "n": n, "base_R2": r20, "plus_facial_R2": r21, "incr_R2": dR2,
           "partial_F_p": pF, "spearman_partial_r": sp_r, "spearman_partial_p": sp_p,
           "base_auroc": a0, "plus_facial_auroc": a1, "dAUROC": a1 - a0, "dAUROC_lo": lo, "dAUROC_hi": hi}
    print(f"[{tag}] N={n} | R2 {r20:.3f}->{r21:.3f} dR2={dR2:.3f} pF={pF:.3f} | "
          f"nested AUROC {a0:.3f}->{a1:.3f} (Δ{a1-a0:+.3f} [{lo:+.3f},{hi:+.3f}]) | "
          f"Spearman partial r={sp_r:+.3f} p={sp_p:.3f}")
    return row


def nested_incremental(b, base_cols, tag, eligible):
    """Fully nested incremental value (JMIR reviewer DO-2; npj revision).

    Within every LOSO training fold: rerun the complete selection cascade (Spearman screen,
    per-AU dedup, top-3 with bidirectional coverage) on training rows only, align signs and
    scale on training rows, compute the FSS for the held-out participant, then refit the base
    and base+FSS models. Logistic settings are identical to `incr`. Also reports the
    cross-validated R2 of OLS models on continuous EF change.
    """
    from sklearn.linear_model import LinearRegression
    from facial_signature.pipeline import make_selector_from
    d = b.dropna(subset=F + ["ef_change", "ef_responder"] + base_cols).reset_index(drop=True)
    n = len(d); y = d["ef_responder"].astype(int).to_numpy(); yc = d["ef_change"].to_numpy(float)
    X = d[eligible].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    select_on = make_selector_from(X, np.array([tc.feature_au(f) for f in eligible]))
    B = d[base_cols].to_numpy(float)
    p = {k: np.full(n, np.nan) for k in ("base", "nested")}; q = {k: np.full(n, np.nan) for k in ("base", "nested")}
    for i in range(n):
        tr = np.ones(n, bool); tr[i] = False
        cols, signs = select_on(tr, yc)
        Xt = X[tr][:, cols]; mu = Xt.mean(0); sd = Xt.std(0); sd[sd == 0] = 1
        fss = ((X[:, cols] - mu) / sd * np.array(signs)).mean(1)
        for k, Z in (("base", B), ("nested", np.column_stack([B, fss]))):
            sc = StandardScaler().fit(Z[tr])
            lr = LogisticRegression(C=1, class_weight="balanced", max_iter=2000).fit(sc.transform(Z[tr]), y[tr])
            p[k][i] = lr.predict_proba(sc.transform(Z[[i]]))[0, 1]
            q[k][i] = LinearRegression().fit(Z[tr], yc[tr]).predict(Z[[i]])[0]
    a0, a1 = roc_auc_score(y, p["base"]), roc_auc_score(y, p["nested"])
    sst = ((yc - yc.mean()) ** 2).sum(); r20 = 1 - ((yc - q["base"]) ** 2).sum() / sst; r21 = 1 - ((yc - q["nested"]) ** 2).sum() / sst
    rng = np.random.default_rng(SEED); da, dr = [], []
    for _ in range(2000):
        ix = rng.integers(0, n, n)
        if len(np.unique(y[ix])) < 2:
            continue
        da.append(roc_auc_score(y[ix], p["nested"][ix]) - roc_auc_score(y[ix], p["base"][ix]))
        s = ((yc[ix] - yc[ix].mean()) ** 2).sum()
        dr.append((((yc[ix] - q["base"][ix]) ** 2).sum() - ((yc[ix] - q["nested"][ix]) ** 2).sum()) / s)
    lo, hi = np.percentile(da, [2.5, 97.5]); rlo, rhi = np.percentile(dr, [2.5, 97.5])
    print(f"[{tag}] NESTED N={n} | AUROC {a0:.3f}->{a1:.3f} (Δ{a1-a0:+.3f} [{lo:+.3f},{hi:+.3f}]) | "
          f"R2cv {r20:.3f}->{r21:.3f} (Δ{r21-r20:+.3f} [{rlo:+.3f},{rhi:+.3f}])")
    return {"base_model": tag, "n": n, "base_auroc": a0, "nested_auroc": a1, "dAUROC_nested": a1 - a0,
            "dAUROC_nested_lo": lo, "dAUROC_nested_hi": hi, "base_R2cv": r20, "nested_R2cv": r21,
            "dR2cv_nested": r21 - r20, "dR2cv_nested_lo": rlo, "dR2cv_nested_hi": rhi}


def main():
    b = assemble()
    rows = [incr(b, ["fat_mean", "acc_mean", "iiv_mean"], "session-process (fatigue+accuracy+IIV-RT)"),
            incr(b, ["age", "sex", "education_years", "adsct"], "baseline-characteristics (age+sex+edu+adsct)"),
            incr(b, ["age", "sex", "education_years", "adsct", "ef_pre"], "baseline-characteristics + baseline EF")]
    pd.DataFrame(rows).to_csv(OUT / "d1c_two_base.csv", index=False)
    from facial_signature import pipeline as pl
    eligible = pl.load_cohorts().eligible
    nested = [nested_incremental(b, cols, r["base_model"], eligible) for cols, r in zip(
        (["fat_mean", "acc_mean", "iiv_mean"], ["age", "sex", "education_years", "adsct"],
         ["age", "sex", "education_years", "adsct", "ef_pre"]), rows)]
    pd.DataFrame(nested).to_csv(OUT / "d1c_nested_incremental.csv", index=False)
    print(f"Outputs -> {OUT}")


if __name__ == "__main__":
    main()
