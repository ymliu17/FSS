#!/usr/bin/env python3
"""
Batch-3 audit (context analyses). Reproducible (seed=42); raw data untouched.
Outputs -> analysis_outputs/C_batch3/.

C1 RCT arm interaction (BREATHE): ANCOVA ef_post ~ ef_pre + FSS + C(arm) + FSS:C(arm)
   (+cognitive_status), full + MCI-only. Omnibus arm F, omnibus FSS×arm F, arm-specific
   FSS slopes+CI, partial R². Responder logistic interaction (LRT). Prognostic vs
   predictive. PSOPT arm interaction now available (group var in 2026-07-14 export)
   and run separately in E5_external_arm_interaction.py.
C2 PSOPT task robustness (FROZEN BREATHE model): full / leave-one-task-out / single-task;
   AUROC/AUPRC + continuous r + boot CI + N + valid windows. Cross-task FSS ICC + pairwise r.
C3 fairness / recording-quality: quality (valid windows, #sessions) × cognitive_status/sex/age;
   feature~quality; quality~outcome; signature partial after quality; performance by quality
   stratum (CIs). Unavailable variables stated explicitly.
C4 FC-PCA audit: PCA on standardized ΔFC (36 measures, fit WITHOUT outcomes); eigenvalues,
   scree, Horn parallel analysis; per-PC omnibus 3-AU-bundle test (F, df, partial R², HC3 SE,
   participant permutation), PC~EF, PC~responder; FDR across 8 PCs and across 24 model×PC tests;
   PC4 loadings + prominence threshold. No mediation claims.
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from facial_signature import core as tc
from facial_signature.feature_construction import normalize_subject_id
from facial_signature.core import session_stats, subject_stats

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/C_batch3"; OUT.mkdir(parents=True, exist_ok=True)

# --- vendored from the archived B2_batch2_audit.py (not part of this release) ------------
# NOTE: this fits the SUPERSEDED fitted three-feature logistic regression, not the FSS.
# It is used only for the recording-quality stratum check (c3_quality_stratum_perf.csv),
# which is not reported in the paper. Switch to the FSS before reporting that analysis.
def _z_impute(Xtr, Xte):
    med = np.nanmedian(Xtr, 0)
    Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd == 0] = 1
    return (Xtr - mu) / sd, (Xte - mu) / sd


def _loso_probs_fixed_lr(d, feats=None):
    from sklearn.linear_model import LogisticRegression
    feats = feats or tc.PRIMARY_TOP3
    y = d["ef_responder"].astype(int).to_numpy(); X = d[feats].apply(pd.to_numeric, errors="coerce").to_numpy()
    prob = np.full(len(d), np.nan)
    for i in range(len(d)):
        tr = np.ones(len(d), bool); tr[i] = False
        Xtr, Xte = _z_impute(X[tr], X[i:i+1])
        prob[i] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Xtr, y[tr]).predict_proba(Xte)[0, 1]
    return prob
# -------------------------------------------------------------------------------------------

SEED = 42; N_BOOT = 2000; N_PERM = 2000
F = tc.PRIMARY_TOP3
WF = ["AU17_mean", "AU10_mean", "AU05_mean"]


def boot_ci(y, s, fn, seed=SEED, nb=N_BOOT):
    rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        out.append(fn(y[idx], s[idx]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


# ============================ C1 arm interaction ============================
def c1_arm():
    # Primary analysis sample: complete signature + EF outcome (N=87), as in every other analysis.
    b = tc.load_breathe().dropna(subset=list(F) + ["ef_change", "ef_responder"]).reset_index(drop=True)
    b["FSS"] = tc.facial_signature_score(b, F)
    b = b.drop(columns=[c for c in ["cognitive_status", "randomization"] if c in b.columns])
    g = tc.breathe_groups()  # subject_id, group, cognitive_status(source-of-truth), randomization
    d = b.merge(g[["subject_id", "randomization", "cognitive_status"]], on="subject_id", how="inner")
    d = d.dropna(subset=["ef_pre", "ef_post", "randomization"]).copy()
    d["arm"] = d["randomization"].astype(int).astype(str)
    d["cog"] = d["cognitive_status"].astype(int)
    d["efpre"] = pd.to_numeric(d["ef_pre"], errors="coerce")
    d["efpost"] = pd.to_numeric(d["ef_post"], errors="coerce")
    d = d.dropna(subset=["efpre", "efpost", "FSS"]).copy()
    # fully standardize (EF and FSS) on the full analysis cohort so the FSS coefficient reads as
    # a standardized beta: SD change in baseline-adjusted EF per 1-SD higher FSS (matches Methods).
    d["efchg"] = pd.to_numeric(d["ef_change"], errors="coerce")
    for c in ["FSS", "efpost", "efpre", "efchg"]:
        d[c] = (d[c] - d[c].mean()) / d[c].std()
    rows = []
    for scope, dd in [("full", d), ("MCI_only", d[d["cog"] == 1])]:
        dd = dd.copy()
        base = smf.ols("efpost ~ efpre + FSS + C(arm)", data=dd).fit(cov_type="HC3")
        full = smf.ols("efpost ~ efpre + FSS + C(arm) + FSS:C(arm)", data=dd).fit(cov_type="HC3")
        cov = "efpost ~ efpre + FSS + C(arm) + FSS:C(arm) + cog" if scope == "full" else None
        # omnibus tests
        arm_terms = [t for t in base.params.index if "C(arm)" in t and ":" not in t]
        int_terms = [t for t in full.params.index if "FSS:C(arm)" in t]
        arm_F = base.f_test(" , ".join([f"{t} = 0" for t in arm_terms])) if arm_terms else None
        int_F = full.f_test(" , ".join([f"{t} = 0" for t in int_terms])) if int_terms else None
        # partial R2 for interaction (full vs base)
        r2_base = base.rsquared; r2_full = full.rsquared
        dR2_int = r2_full - r2_base
        # FSS main-effect (prognostic) from base
        fss_beta = base.params.get("FSS", np.nan); fss_ci = base.conf_int().loc["FSS"].tolist() if "FSS" in base.params.index else [np.nan, np.nan]
        # arm-specific FSS slopes
        arm_slopes = {}
        for a in sorted(dd["arm"].unique()):
            sub = dd[dd["arm"] == a]
            if len(sub) >= 10:
                m = smf.ols("efpost ~ efpre + FSS", data=sub).fit(cov_type="HC3")
                ci = m.conf_int().loc["FSS"].tolist()
                arm_slopes[a] = (m.params["FSS"], ci[0], ci[1], len(sub))
        # sensitivity: unadjusted change-score form (no baseline-EF adjustment)
        base_u = smf.ols("efchg ~ FSS + C(arm)", data=dd).fit(cov_type="HC3")
        full_u = smf.ols("efchg ~ FSS * C(arm)", data=dd).fit(cov_type="HC3")
        int_u = full_u.f_test(" , ".join(f"{t} = 0" for t in full_u.params.index if "FSS:C(arm)" in t))
        rows.append({"scope": scope, "n": len(dd), "FSS_main_p": float(base.pvalues["FSS"]),
                     "unadj_FSS_beta": base_u.params["FSS"], "unadj_FSS_lo": base_u.conf_int().loc["FSS"][0],
                     "unadj_FSS_hi": base_u.conf_int().loc["FSS"][1], "unadj_FSS_p": float(base_u.pvalues["FSS"]),
                     "unadj_FSSxarm_p": float(int_u.pvalue), "unadj_FSSxarm_partial_R2": full_u.rsquared - base_u.rsquared,
                     "arm_omnibus_F": float(arm_F.fvalue) if arm_F else np.nan,
                     "arm_omnibus_p": float(arm_F.pvalue) if arm_F else np.nan,
                     "FSSxarm_omnibus_F": float(int_F.fvalue) if int_F else np.nan,
                     "FSSxarm_omnibus_p": float(int_F.pvalue) if int_F else np.nan,
                     "FSSxarm_partial_R2": dR2_int,
                     "FSS_prognostic_beta": fss_beta, "FSS_beta_lo": fss_ci[0], "FSS_beta_hi": fss_ci[1],
                     "arm_specific_FSS_slopes": {k: (round(v[0], 3), round(v[1], 3), round(v[2], 3), v[3]) for k, v in arm_slopes.items()}})
        print(f"[C1 {scope}] N={len(dd)} | arm omnibus p={rows[-1]['arm_omnibus_p']:.3f} | "
              f"FSS×arm omnibus p={rows[-1]['FSSxarm_omnibus_p']:.3f} (ΔR²={dR2_int:+.3f}) | "
              f"FSS prognostic β={fss_beta:+.3f} [{fss_ci[0]:+.3f},{fss_ci[1]:+.3f}]")
        print(f"          arm-specific FSS slopes: {rows[-1]['arm_specific_FSS_slopes']}")
    pd.DataFrame(rows).to_csv(OUT / "c1_arm_interaction.csv", index=False)

    # FSS-by-cognitive-status interaction within the single arm containing both HC and MCI
    mixed_rows = []
    for a in sorted(d["arm"].unique()):
        sub = d[d["arm"] == a]
        if sub["cog"].nunique() < 2:
            continue  # not a mixed-status arm
        n_hc = int((sub["cog"] == 0).sum()); n_mci = int((sub["cog"] == 1).sum())
        base_s = smf.ols("efpost ~ efpre + FSS + C(cog)", data=sub).fit(cov_type="HC3")
        full_s = smf.ols("efpost ~ efpre + FSS + C(cog) + FSS:C(cog)", data=sub).fit(cov_type="HC3")
        int_terms = [t for t in full_s.params.index if "FSS:C(cog)" in t]
        int_F = full_s.f_test(" , ".join([f"{t} = 0" for t in int_terms])) if int_terms else None
        mixed_rows.append({"arm": a, "n": len(sub), "n_HC": n_hc, "n_MCI": n_mci,
                           "FSSxstatus_omnibus_F": float(int_F.fvalue) if int_F else np.nan,
                           "FSSxstatus_omnibus_p": float(int_F.pvalue) if int_F else np.nan,
                           "FSSxstatus_partial_R2": full_s.rsquared - base_s.rsquared,
                           "FSS_pooled_beta": base_s.params.get("FSS", np.nan), "FSS_pooled_p": float(base_s.pvalues["FSS"]),
                           "FSS_pooled_lo": base_s.conf_int().loc["FSS"][0] if "FSS" in base_s.params.index else np.nan,
                           "FSS_pooled_hi": base_s.conf_int().loc["FSS"][1] if "FSS" in base_s.params.index else np.nan})
        print(f"[C1-status] arm {a} (mixed HC={n_hc}/MCI={n_mci}, N={len(sub)}): "
              f"FSS×cognitive-status p={mixed_rows[-1]['FSSxstatus_omnibus_p']:.3f} "
              f"(ΔR²={mixed_rows[-1]['FSSxstatus_partial_R2']:+.3f}) | "
              f"pooled FSS β={mixed_rows[-1]['FSS_pooled_beta']:+.3f} "
              f"[{mixed_rows[-1]['FSS_pooled_lo']:+.3f},{mixed_rows[-1]['FSS_pooled_hi']:+.3f}]")
    pd.DataFrame(mixed_rows).to_csv(OUT / "c1_status_interaction.csv", index=False)
    print("[C1] PSOPT arm interaction = N/A (no intervention-arm variable in PSOPT labels).")
    return rows


# ============================ C2 PSOPT task robustness ============================
def _psopt_sig(win):
    win = win.sort_values(["subject_id", "session_number", "task_idx", "window_idx_in_task"])
    sess = pd.DataFrame([session_stats(gg, WF) for _, gg in win.groupby(["subject_id", "session_number"])])
    if sess.empty:
        return pd.DataFrame()
    cols = [c for c in sess.columns if c not in ("subject_id", "session_number")]
    return pd.DataFrame([subject_stats(gg, cols) for _, gg in sess.groupby("subject_id")])


def c2_psopt_tasks():
    b = tc.load_breathe().dropna(subset=F + ["ef_responder", "ef_change"]).reset_index(drop=True)
    # frozen BREATHE model
    Xtr = b[F].apply(pd.to_numeric, errors="coerce"); Xtr = Xtr.fillna(Xtr.median()).to_numpy()
    ytr = b["ef_responder"].astype(int).to_numpy()
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd == 0] = 1
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((Xtr - mu) / sd, ytr)
    pl = pd.read_csv(tc.PSOPT_LABELS); pl["subject_id"] = pl["subject_id"].astype(str)
    lab = pl[["subject_id", "ef_change", "ef_responder", "usable_strict"]]
    pw = tc._prep_psopt_windows()
    tasks = sorted(pw["task_idx"].dropna().unique().tolist())
    rows = []; fss_by_task = {}

    def evaluate(win, name):
        sig = _psopt_sig(win)
        if sig.empty:
            return None
        sig = sig.merge(lab, on="subject_id", how="inner")
        sig = sig[sig["usable_strict"] == True].dropna(subset=F + ["ef_responder", "ef_change"]).reset_index(drop=True)
        if len(sig) < 12 or sig["ef_responder"].nunique() < 2:
            return None
        X = sig[F].apply(pd.to_numeric, errors="coerce"); X = X.fillna(X.median()).to_numpy()
        prob = lr.predict_proba((X - mu) / sd)[:, 1]           # frozen scaling
        y = sig["ef_responder"].astype(int).to_numpy(); chg = pd.to_numeric(sig["ef_change"], errors="coerce").to_numpy()
        auc = roc_auc_score(y, prob); lo, hi = boot_ci(y, prob, roc_auc_score)
        r = stats.pearsonr(prob, chg)[0]
        nwin = int(win.shape[0])
        return {"analysis": name, "n": len(sig), "n_windows": nwin, "auroc": auc, "auroc_lo": lo,
                "auroc_hi": hi, "auprc": average_precision_score(y, prob), "reg_r": r,
                "fss": tc.facial_signature_score(sig, F).to_numpy(), "sid": sig["subject_id"].to_numpy()}

    full = evaluate(pw, "full"); rows.append({k: v for k, v in full.items() if k not in ("fss", "sid")})
    print(f"[C2 full] N={full['n']} win={full['n_windows']} AUROC={full['auroc']:.3f}[{full['auroc_lo']:.2f},{full['auroc_hi']:.2f}] reg r={full['reg_r']:+.3f}")
    if len(tasks) < 2:
        print(f"[C2] LIMITATION: PSOPT facial windows are NOT task-labeled (task_idx has {len(tasks)} value). "
              "Leave-one-task-out / single-task / cross-task ICC are NOT computable for PSOPT. "
              "(Per-task robustness exists only for BREATHE, via D1's task_name; task-robustness is a "
              "BREATHE-internal sensitivity, not an external one.)")
        pd.DataFrame(rows).to_csv(OUT / "c2_psopt_task_robustness.csv", index=False)
        return
    for t in tasks:
        r_loto = evaluate(pw[pw["task_idx"] != t], f"leave_out_task{int(t)}")
        r_only = evaluate(pw[pw["task_idx"] == t], f"only_task{int(t)}")
        for rr in (r_loto, r_only):
            if rr:
                rows.append({k: v for k, v in rr.items() if k not in ("fss", "sid")})
        if r_only:
            fss_by_task[int(t)] = pd.Series(r_only["fss"], index=r_only["sid"])
            print(f"[C2 task{int(t)}] only: N={r_only['n']} win={r_only['n_windows']} AUROC={r_only['auroc']:.3f} | "
                  f"LOTO AUROC={r_loto['auroc'] if r_loto else float('nan'):.3f}")
    pd.DataFrame(rows).to_csv(OUT / "c2_psopt_task_robustness.csv", index=False)
    # cross-task FSS consistency
    if len(fss_by_task) >= 2:
        M = pd.DataFrame(fss_by_task).dropna()
        pw_corr = M.corr().where(~np.eye(M.shape[1], dtype=bool)).stack()
        # ICC(2,1) via one-way random effects across tasks
        x = M.to_numpy(); n, k = x.shape
        gm = x.mean(); ms_r = k * ((x.mean(1) - gm) ** 2).sum() / (n - 1)
        ms_w = ((x - x.mean(1, keepdims=True)) ** 2).sum() / (n * (k - 1))
        icc = (ms_r - ms_w) / (ms_r + (k - 1) * ms_w)
        print(f"[C2 cross-task] N_common={len(M)} tasks={list(M.columns)} mean pairwise r={pw_corr.mean():.3f} ICC(2,1)={icc:.3f}")
        pd.DataFrame({"metric": ["n_common", "mean_pairwise_r", "ICC"], "value": [len(M), pw_corr.mean(), icc]}).to_csv(OUT / "c2_crosstask_consistency.csv", index=False)


# ============================ C3 fairness / quality ============================
def c3_fairness():
    b = tc.load_breathe().dropna(subset=["ef_change"]).reset_index(drop=True)
    m = pd.read_csv(ROOT / "label/BREATHE_merged.csv", low_memory=False)
    m["subject_id"] = normalize_subject_id(m["subject_id"].astype(str))
    demo = m[["subject_id", "age_demo", "gender_demo", "cognitive_status"]].drop_duplicates("subject_id")
    b = b.drop(columns=[c for c in ["cognitive_status"] if c in b.columns])   # avoid merge suffix collision
    # quality metrics from windows
    bw = pd.read_csv(tc.BREATHE_WINDOWS, low_memory=False)
    bw["subject_id"] = normalize_subject_id(bw["subject_id"])
    q = bw.groupby("subject_id").agg(valid_windows=("has_face", lambda s: int(s.fillna(False).sum())),
                                     n_sessions=("session_id", "nunique")).reset_index()
    d = b.merge(demo, on="subject_id", how="left").merge(q, on="subject_id", how="left")
    d["FSS"] = tc.facial_signature_score(d, F)
    d["age"] = pd.to_numeric(d["age_demo"], errors="coerce")
    sx = pd.to_numeric(d["gender_demo"], errors="coerce"); d["male"] = (sx == sx.mode().iloc[0]).astype(int)
    rows = []
    # (1) quality across groups
    for qv in ["valid_windows", "n_sessions"]:
        for grp, a, bb in [("cog", d[d.cognitive_status == 0][qv], d[d.cognitive_status == 1][qv]),
                           ("sex", d[d.male == 1][qv], d[d.male == 0][qv])]:
            t = stats.mannwhitneyu(a.dropna(), bb.dropna())
            rows.append({"test": f"{qv}~{grp}", "stat": "MWU_p", "value": t.pvalue})
        rc = stats.spearmanr(d[qv], d["age"], nan_policy="omit")
        rows.append({"test": f"{qv}~age", "stat": "spearman_r", "value": rc[0]})
        # (2) feature~quality  (3) quality~outcome
        for f in F:
            rr = stats.spearmanr(pd.to_numeric(d[f], errors="coerce"), d[qv], nan_policy="omit")
            rows.append({"test": f"{tc.feature_au(f)}~{qv}", "stat": "spearman_r", "value": rr[0]})
        ro = stats.spearmanr(pd.to_numeric(d["ef_change"], errors="coerce"), d[qv], nan_policy="omit")
        rows.append({"test": f"ef_change~{qv}", "stat": "spearman_r", "value": ro[0]})
    # (4) FSS~outcome after quality adjustment (partial)
    dd = d.dropna(subset=["FSS", "ef_change", "valid_windows", "n_sessions"])
    Z = np.column_stack([np.ones(len(dd)), dd["valid_windows"], dd["n_sessions"]])
    def resid(v): return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    pr = stats.pearsonr(resid(dd["FSS"].to_numpy()), resid(pd.to_numeric(dd["ef_change"], errors="coerce").to_numpy()))
    rows.append({"test": "FSS~ef_change | quality-adjusted", "stat": "partial_r", "value": pr[0]})
    rows.append({"test": "FSS~ef_change | quality-adjusted", "stat": "partial_p", "value": pr[1]})
    # (5) performance by quality stratum (median split on valid_windows)
    loso_probs_fixed = _loso_probs_fixed_lr
    med = d["valid_windows"].median()
    perf = []
    for name, sub in [("high_quality", d[d.valid_windows >= med]), ("low_quality", d[d.valid_windows < med])]:
        sub = sub.dropna(subset=F + ["ef_responder"]).reset_index(drop=True)
        if len(sub) >= 15 and sub["ef_responder"].nunique() == 2:
            prob = loso_probs_fixed(sub, F); y = sub["ef_responder"].astype(int).to_numpy()
            ok = ~np.isnan(prob); auc = roc_auc_score(y[ok], prob[ok]); lo, hi = boot_ci(y[ok], prob[ok], roc_auc_score)
            perf.append({"stratum": name, "n": int(ok.sum()), "auroc": auc, "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(OUT / "c3_quality_tests.csv", index=False)
    pd.DataFrame(perf).to_csv(OUT / "c3_quality_stratum_perf.csv", index=False)
    print("[C3] quality~outcome spearman:", [(r["test"], round(r["value"], 3)) for r in rows if "ef_change~" in r["test"]])
    print("[C3] FSS~ef_change partial (quality-adj):",
          round([r["value"] for r in rows if r["test"].startswith("FSS") and r["stat"] == "partial_r"][0], 3),
          "p=", round([r["value"] for r in rows if r["stat"] == "partial_p"][0], 3))
    print("[C3] performance by quality stratum:", [(p["stratum"], round(p["auroc"], 3), p["n"]) for p in perf])
    print("[C3] UNAVAILABLE (cannot assess fairness on): race, ethnicity, lighting/brightness, "
          "occlusion, glasses, camera/site. Stated as limitation; fairness NOT established on these axes.")


# ============================ C4 FC-PCA audit ============================
def c4_fc_pca():
    b = tc.load_breathe()[["subject_id"] + F].copy()
    fc = pd.read_csv(ROOT / "label/fc_breathe_8network.csv", low_memory=False)
    fc["subject_id"] = normalize_subject_id(fc["ID"].astype(str).str.replace("sub-", "", regex=False))
    net = [c for c in fc.columns if c not in ("ID", "timepoint", "subject_id")]
    t1 = fc[fc.timepoint == "T1"].set_index("subject_id")[net]
    t2 = fc[fc.timepoint == "T2"].set_index("subject_id")[net]
    common = t1.index.intersection(t2.index)
    dFC = (t2.loc[common] - t1.loc[common])
    bo = tc.load_breathe()[["subject_id", "ef_change", "ef_responder"]]
    d = dFC.reset_index().merge(b, on="subject_id", how="inner").merge(bo, on="subject_id", how="inner")
    d = d.dropna(subset=net + F + ["ef_change", "ef_responder"]).reset_index(drop=True)
    N = len(d)
    X = d[net].to_numpy(); Xz = (X - X.mean(0)) / X.std(0)          # standardized ΔFC, fit WITHOUT outcomes
    pca = PCA(random_state=SEED).fit(Xz)
    scores = pca.transform(Xz)
    eig = pca.explained_variance_
    nk = int((eig > 1).sum()); vexp = pca.explained_variance_ratio_
    # Horn parallel analysis
    rng = np.random.default_rng(SEED); rand_eig = []
    for _ in range(500):
        R = rng.standard_normal(Xz.shape)
        rand_eig.append(np.linalg.svd(((R - R.mean(0)) / R.std(0)), compute_uv=False) ** 2 / (len(R) - 1))
    horn = np.percentile(np.array(rand_eig), 95, axis=0)
    n_parallel = int((eig > horn[:len(eig)]).sum())
    print(f"[C4] FC-PCA N={N}; eigenvalue>1 -> {nk} PCs ({vexp[:nk].sum()*100:.1f}% var); "
          f"Horn parallel-analysis retains {n_parallel} PCs")
    AU = d[F].apply(pd.to_numeric, errors="coerce").to_numpy()
    AUz = (AU - AU.mean(0)) / AU.std(0)
    ef = pd.to_numeric(d["ef_change"], errors="coerce").to_numpy()
    yr = d["ef_responder"].astype(int).to_numpy()
    rows = []
    K = max(nk, 4)
    for k in range(K):
        pc = scores[:, k]
        # (i) 3-AU bundle omnibus: pc ~ AU1+AU2+AU3 (HC3), F-test df=(3, N-4), partial R2
        Xd = sm.add_constant(AUz); mfit = sm.OLS(pc, Xd).fit(cov_type="HC3")
        ftest = mfit.f_test("x1=0, x2=0, x3=0")
        # participant permutation for the omnibus R2
        r2_obs = sm.OLS(pc, Xd).fit().rsquared
        null = []
        for _ in range(N_PERM):
            perm = rng.permutation(N)
            null.append(sm.OLS(pc[perm], Xd).fit().rsquared)
        p_perm = (1 + np.sum(np.array(null) >= r2_obs)) / (N_PERM + 1)
        # (ii) PC ~ ef_change ; (iii) PC ~ responder
        r_ef, p_ef = stats.pearsonr(pc, ef)
        try:
            p_resp = sm.Logit(yr, sm.add_constant(pc)).fit(disp=0).pvalues[1]
        except Exception:
            p_resp = np.nan
        rows.append({"PC": k + 1, "var_explained": vexp[k], "bundle_F": float(ftest.fvalue),
                     "bundle_df": f"3,{N-4}", "bundle_partial_R2": r2_obs, "bundle_p_HC3": float(ftest.pvalue),
                     "bundle_p_perm": p_perm, "PC_ef_r": r_ef, "PC_ef_p": p_ef, "PC_resp_p": p_resp})
    R = pd.DataFrame(rows)
    # FDR across 8 PCs (bundle test) and across 24 model×PC (bundle+ef+resp × PCs)
    R["bundle_q_8"] = multipletests(R["bundle_p_HC3"], method="fdr_bh")[1]
    allp = np.concatenate([R["bundle_p_HC3"], R["PC_ef_p"], R["PC_resp_p"].fillna(1)])
    q24 = multipletests(allp, method="fdr_bh")[1]
    R["bundle_q_24"] = q24[:len(R)]
    R.to_csv(OUT / "c4_fc_pca.csv", index=False)
    for _, r in R.iterrows():
        print(f"  PC{int(r['PC'])}: var={r['var_explained']*100:.1f}% | 3-AU bundle F(3,{N-4})={r['bundle_F']:.2f} "
              f"partialR²={r['bundle_partial_R2']:.3f} p_HC3={r['bundle_p_HC3']:.4f} p_perm={r['bundle_p_perm']:.4f} "
              f"q8={r['bundle_q_8']:.3f} q24={r['bundle_q_24']:.3f} | PC~EF p={r['PC_ef_p']:.3f} PC~resp p={r['PC_resp_p']:.3f}")
    # PC4 loadings + prominence threshold
    pc4 = pd.Series(pca.components_[3], index=net).sort_values(key=np.abs, ascending=False)
    thr = float(np.sqrt(1 / len(net)))  # prominence = |loading| > 1/sqrt(p)
    prom = pc4[pc4.abs() > thr]
    pc4.to_csv(OUT / "c4_pc4_loadings.csv")
    print(f"[C4] PC4 prominent loadings (|load|>{thr:.3f}): {dict(prom.round(2))}")
    print("[C4] '3-AU bundle' = OMNIBUS F-test of the 3 primary AU predictors (df=3). "
          "No mediation claimed; at most, the AU pattern relates to a distributed ΔFC component "
          "that is itself UNRELATED to EF change/responder.")


def main():
    print("========== C1 arm interaction =========="); c1_arm()
    print("\n========== C2 PSOPT task robustness =========="); c2_psopt_tasks()
    print("\n========== C3 fairness / quality =========="); c3_fairness()
    print("\n========== C4 FC-PCA audit =========="); c4_fc_pca()
    print(f"\nOutputs -> {OUT}")


if __name__ == "__main__":
    main()
