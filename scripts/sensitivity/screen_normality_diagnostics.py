"""Full picture for the Spearman-screen signature {AU10-, AU17-, AU05+} vs the
current Pearson/dual signature {AU10-, AU17-, AU04+}: cross-fold selection stability,
internal nested + fixed LOSO, external frozen + recalibrated, early-window trajectory,
and incremental value. Prints a comparison; changes nothing on disk."""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import numpy as np, pandas as pd
from collections import Counter
from scipy import stats
from scipy.stats import f as fdist
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from facial_signature import core as tc
from facial_signature.paths import legacy
D1c = legacy("D1c_incremental_two_base")
from facial_signature.feature_construction import normalize_subject_id as norm

b = tc.load_breathe(); p = tc.load_psopt()
cand = tc.qc_filter(tc.common_candidates(b, p))
AU04F = tc.PRIMARY_TOP3
AU05F = ["training_sd_early_late_change_AU10_mean", "training_sd_session_sd_AU17_mean",
         "training_median_session_median_AU05_mean"]
AU05D = {AU05F[0]: -1, AU05F[1]: -1, AU05F[2]: +1}

def spearman_select(bb, k=3):
    y = pd.to_numeric(bb["ef_change"], errors="coerce"); rows = []
    for f in cand:
        x = pd.to_numeric(bb[f], errors="coerce"); mm = x.notna() & y.notna()
        if mm.sum() < 15 or x[mm].std() == 0: continue
        sr, sp = stats.spearmanr(x[mm], y[mm])
        if sp < .05:
            rows.append({"feature": f, "au": tc.feature_au(f), "sign": np.sign(sr),
                         "abs_b": abs(tc.biweight_midcorr(bb[f], y))})
    s = pd.DataFrame(rows)
    if s.empty: return []
    best = s.sort_values("abs_b", ascending=False).drop_duplicates("au")
    ranked = best.sort_values("abs_b", ascending=False).reset_index(drop=True); top = ranked.head(k).copy()
    if top["sign"].nunique() < 2:
        miss = ranked[ranked["sign"] == -top["sign"].iloc[0]]
        if len(miss): top = pd.concat([top.iloc[:-1], miss.head(1)])
    return top["feature"].tolist()

# ---------- 1. selection stability + nested LOSO (Spearman reselect) ----------
d = b.dropna(subset=["ef_change", "ef_responder"] + AU05F).reset_index(drop=True)
n = len(d); yb = d["ef_responder"].astype(int).to_numpy()
au_ct = Counter(); au05feat_ct = Counter(); prob_nested = np.full(n, np.nan)
for i in range(n):
    tr = np.ones(n, bool); tr[i] = False
    feats = spearman_select(d[tr])
    if not feats: continue
    for f in feats:
        au_ct[tc.feature_au(f)] += 1
        if tc.feature_au(f) == "AU05": au05feat_ct[f] += 1
    X = d[feats].apply(pd.to_numeric, errors="coerce"); X = X.fillna(X.median()).to_numpy()
    sc = StandardScaler().fit(X[tr])
    lr = LogisticRegression(C=1, class_weight="balanced", max_iter=2000).fit(sc.transform(X[tr]), yb[tr])
    prob_nested[i] = lr.predict_proba(sc.transform(X[i:i+1]))[0, 1]
ok = ~np.isnan(prob_nested)
print(f"=== Spearman signature: cross-fold selection stability (N={n} folds) ===")
print("  AU reselection frequency:", {a: f"{c/n:.0%}" for a, c in au_ct.most_common()})
print("  AU05 feature chosen:", {f[:45]: f"{c/n:.0%}" for f, c in au05feat_ct.most_common()})
print(f"  NESTED LOSO AUROC (reselect each fold) = {roc_auc_score(yb[ok], prob_nested[ok]):.3f}")

# ---------- 2. fixed-signature LOSO + external (frozen / recal) + FSS rho ----------
def evaluate(F, dirs, tag):
    dd = b.dropna(subset=F + ["ef_responder", "ef_change"]).reset_index(drop=True)
    pr = tc.loso_probs(dd, F, "ef_responder"); ai = roc_auc_score(pr["y_true"], pr["prob"])
    fss_i = tc.facial_signature_score(dd, feats=F, directions=dirs); ri = stats.spearmanr(fss_i, dd["ef_change"])[0]
    te = p.dropna(subset=F + ["ef_responder", "ef_change"]).reset_index(drop=True)
    Xtr = dd[F].apply(pd.to_numeric, errors="coerce"); Xtr = Xtr.fillna(Xtr.median()).to_numpy()
    Xte = te[F].apply(pd.to_numeric, errors="coerce"); Xte = Xte.fillna(Xte.median()).to_numpy()
    ytr = dd["ef_responder"].astype(int).to_numpy(); yte = te["ef_responder"].astype(int).to_numpy()
    mub, sdb = Xtr.mean(0), Xtr.std(0); sdb[sdb == 0] = 1
    mup, sdp = Xte.mean(0), Xte.std(0); sdp[sdp == 0] = 1
    lr = LogisticRegression(C=1, class_weight="balanced", max_iter=2000).fit((Xtr - mub) / sdb, ytr)
    af = roc_auc_score(yte, lr.predict_proba((Xte - mub) / sdb)[:, 1])
    ar = roc_auc_score(yte, lr.predict_proba((Xte - mup) / sdp)[:, 1])
    fss_e = tc.facial_signature_score(te, feats=F, directions=dirs); re = stats.spearmanr(fss_e, te["ef_change"])[0]
    print(f"  [{tag}] fixed-sig LOSO={ai:.3f} | ext frozen={af:.3f} recal={ar:.3f} | FSS ρ int={ri:.3f} ext={re:.3f}")

print("\n=== fixed-signature internal + external ===")
evaluate(AU04F, tc.PRIMARY_DIRECTIONS, "AU04 (current)")
evaluate(AU05F, AU05D, "AU05 (Spearman)")

# ---------- 3. early-window trajectory (internal AUROC + FSS rho) ----------
print("\n=== early-window internal (AU05 signature) ===")
bw = tc._prep_breathe_windows()
for frac, name in [(0.25, "First 25%"), (0.50, "First 50%"), (1.0, "Full")]:
    sig = tc.build_pct_signature(bw, frac); sig["subject_id"] = norm(sig["subject_id"].astype(str))
    lb = b.copy(); lb["subject_id"] = norm(lb["subject_id"].astype(str))
    dd = sig[["subject_id"] + AU05F].merge(lb[["subject_id", "ef_responder", "ef_change"]], on="subject_id", how="inner")
    dd = dd.dropna(subset=AU05F + ["ef_responder", "ef_change"]).reset_index(drop=True)
    pr = tc.loso_probs(dd, AU05F, "ef_responder"); a = roc_auc_score(pr["y_true"], pr["prob"])
    fss = tc.facial_signature_score(dd, feats=AU05F, directions=AU05D); r, pv = stats.spearmanr(fss, dd["ef_change"])
    print(f"  {name:9s} N={len(dd)} internal AUROC={a:.3f}  FSS ρ={r:.3f} (p={pv:.3f})")

# ---------- 4. incremental value (full course) ----------
def incr(dd, F, dirs, base_cols, tag):
    dd = dd.dropna(subset=F + ["ef_change", "ef_responder", "FSS"] + base_cols).reset_index(drop=True)
    y = dd["ef_change"].to_numpy(); nn = len(dd)
    Z0 = np.column_stack([np.ones(nn)] + [dd[c].to_numpy(float) for c in base_cols])
    Z1 = np.column_stack([Z0, dd["FSS"].to_numpy(float)])
    r2 = lambda Z: 1 - (y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]).var() / y.var()
    r20, r21 = r2(Z0), r2(Z1); dR2 = r21 - r20
    df2 = nn - Z1.shape[1]; pF = fdist.sf((dR2 / 1) / ((1 - r21) / df2), 1, df2)
    yr = dd["ef_responder"].astype(int).to_numpy()
    def foldfss(tr):
        Xf = dd[F].apply(pd.to_numeric, errors="coerce"); mu = Xf[tr].mean(); sd = Xf[tr].std().replace(0, 1)
        signs = pd.Series({f: dirs.get(f, 1) for f in F}); return (((Xf - mu) / sd) * signs).mean(axis=1).to_numpy()
    def loso(cols, add):
        pr = np.full(nn, np.nan)
        for i in range(nn):
            tr = np.ones(nn, bool); tr[i] = False
            Xtr = dd.loc[tr, cols].to_numpy(float); Xte = dd.iloc[[i]][cols].to_numpy(float)
            if add:
                fa = foldfss(tr); Xtr = np.column_stack([Xtr, fa[tr]]); Xte = np.column_stack([Xte, fa[i]])
            sc = StandardScaler().fit(Xtr)
            lr = LogisticRegression(C=1, class_weight="balanced", max_iter=2000).fit(sc.transform(Xtr), yr[tr])
            pr[i] = lr.predict_proba(sc.transform(Xte))[0, 1]
        return pr
    a0 = roc_auc_score(yr, loso(base_cols, False)); a1 = roc_auc_score(yr, loso(base_cols, True))
    print(f"  [{tag}] N={nn} ΔR²={dR2:.3f} (pF={pF:.3f}) | base AUROC={a0:.3f} +FSS={a1:.3f} (Δ{a1-a0:+.3f})")

print("\n=== incremental value, full course (AU05 signature) ===")
base = D1c.assemble(); base["subject_id"] = norm(base["subject_id"].astype(str))
lb = b.copy(); lb["subject_id"] = norm(lb["subject_id"].astype(str))
base = base.drop(columns=[c for c in AU04F if c in base.columns] + ["FSS"]).merge(
    lb[["subject_id"] + AU05F], on="subject_id", how="left")
base["FSS"] = tc.facial_signature_score(base, feats=AU05F, directions=AU05D)
incr(base, AU05F, AU05D, ["fat_mean", "acc_mean", "iiv_mean"], "behavioral")
incr(base, AU05F, AU05D, ["age", "sex", "education_years", "adsct"], "baseline-characteristics")
print("\n(reference AU04: behavioral ΔR²=0.182 Δded AUROC 0.28; baseline ΔR²=0.115 ΔAUROC 0.10)")
