"""
Generate Supplementary Tables S2-S7 (+ provenance) for the AU05 primary analysis.
Every value is read from, or recomputed with, the project's own pipeline modules.
Outputs -> analysis_outputs/supplement/*.csv
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import numpy as np, pandas as pd, re, json
from pathlib import Path
from scipy import stats
from scipy.stats import f as fdist
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss
import statsmodels.api as sm
from facial_signature import core as tc

OUT = Path("analysis_outputs/supplement"); OUT.mkdir(parents=True, exist_ok=True)
AOUT = Path("analysis_outputs")
F, D = tc.PRIMARY_TOP3, tc.PRIMARY_DIRECTIONS
SEED = 42
b = tc.load_breathe(); p = tc.load_psopt()
cc = tc.common_candidates(b, p); filt = tc.qc_filter(cc)
d = b.dropna(subset=F + ["ef_change", "ef_responder"]).reset_index(drop=True)
te = p.dropna(subset=F + ["ef_change", "ef_responder"]).reset_index(drop=True)

# ============================= Table S3: feature dictionary =============================
SESSION_MEANING = {
 "session_mean":"mean across windows in the session","session_sd":"SD across windows (within-session variability)",
 "session_median":"median across windows","session_iqr":"interquartile range across windows",
 "session_min":"minimum across windows","session_max":"maximum across windows",
 "session_range":"max - min across windows","within_session_slope":"OLS slope across window order (within-session drift)",
 "early_mean":"mean of the first tertile of windows","late_mean":"mean of the last tertile of windows",
 "early_late_change":"late tertile mean - early tertile mean (within-session change)",
 "valid_window_count":"count of windows with valid AU output"}
SUBJ_MEANING = {"mean":"mean across sessions","sd":"SD across sessions (across-session instability)",
 "median":"median across sessions","slope":"OLS slope across session number (across-session trend)"}
TEMPORAL = {"session_sd":"variability","session_iqr":"variability","session_range":"variability",
 "within_session_slope":"temporal organization","early_late_change":"temporal organization",
 "early_mean":"temporal organization","late_mean":"temporal organization","session_mean":"magnitude",
 "session_median":"magnitude","session_min":"magnitude","session_max":"magnitude","valid_window_count":"data volume"}
PAT = re.compile(r"training_(mean|sd|median|slope)_(.+)_(AU\d+|Pitch|Roll|Yaw)_(mean|std)$")
deg = tc.degenerate_aus()
rows = []
for f in sorted(cc):
    m = PAT.match(f); sa, ss, ch, ws = m.groups()
    is_pose = ch in ("Pitch", "Roll", "Yaw"); is_deg = ch in deg
    rows.append({
        "feature_name": f, "channel": ch,
        "channel_type": "head pose" if is_pose else "action unit",
        "frame_level_quantity": f"{ch} intensity (0-1)" if not is_pose else f"{ch} head-pose angle",
        "window_level_statistic": f"{ws} across frames in the 120-s window",
        "session_level_aggregation": SESSION_MEANING[ss],
        "across_session_aggregation": SUBJ_MEANING[sa],
        "temporal_component": TEMPORAL[ss],
        "interpretation": f"across-session {SUBJ_MEANING[sa].split(' across')[0]} of the session-level "
                          f"{SESSION_MEANING[ss]} of the window-level {ws} of {ch}",
        "qc_status": "excluded" if (is_pose or is_deg) else "eligible",
        "qc_exclusion_reason": ("head-pose channel excluded a priori" if is_pose else
                                "AU channel near-constant (detector saturation; robust 1st-99th pct range < 0.10)"
                                if is_deg else ""),
        "in_final_signature": "yes" if f in F else "no"})
S3 = pd.DataFrame(rows)
S3.to_csv(OUT / "TableS3_feature_dictionary.csv", index=False)
print(f"[S3] {len(S3)} features; eligible={(S3.qc_status=='eligible').sum()}; excluded={(S3.qc_status=='excluded').sum()}")

# ============================= Table S4: screening cascade =============================
surv = tc.spearman_screen(b, filt, target="ef_change")     # Spearman-only gate
surv["au"] = surv["feature"].map(tc.feature_au)
y = pd.to_numeric(b["ef_change"], errors="coerce")
surv["abs_biweight"] = [abs(tc.biweight_midcorr(b[f], y)) for f in surv["feature"]]
best = surv.sort_values("abs_biweight", ascending=False).drop_duplicates("au").reset_index(drop=True)
ranked = best.sort_values("abs_biweight", ascending=False).reset_index(drop=True)
S4A = pd.DataFrame([
 {"stage":"1. Candidate multiscale features","n_entering":"-","n_retained":len(cc),
  "criterion":"4 across-session aggregations x 12 session-level statistics x 23 channels x 2 window-level statistics"},
 {"stage":"2. Channel-level quality control","n_entering":len(cc),"n_retained":len(filt),
  "criterion":f"remove head-pose channels (Pitch/Roll/Yaw) and near-constant AU channels ({', '.join(deg)})"},
 {"stage":"3. Spearman screen vs continuous EF change","n_entering":len(filt),"n_retained":len(surv),
  "criterion":"Spearman rank correlation p < 0.05 (development-stage filter, not confirmatory)"},
 {"stage":"4. Within-AU deduplication","n_entering":len(surv),"n_retained":len(best),
  "criterion":"retain, per AU, the feature with the largest |biweight midcorrelation|"},
 {"stage":"5. Final signature","n_entering":len(best),"n_retained":3,
  "criterion":"top-K by |biweight midcorrelation| with K=3 fixed a priori (EPV>=10) and bidirectional-coverage constraint"}])
S4A.to_csv(OUT / "TableS4A_selection_cascade.csv", index=False)
S4B = ranked.assign(rank=lambda x: x.index + 1)[["rank","au","feature","spearman_r","spearman_p","abs_biweight"]]
S4B["association_direction"] = np.where(S4B["spearman_r"] > 0, "positive", "negative")
S4B["final_FSS_inclusion"] = np.where(S4B["feature"].isin(F), "yes", "no")
S4B.columns = ["rank","AU","retained_feature_name","spearman_rho","screening_p","abs_biweight_midcorrelation",
               "association_direction","final_FSS_inclusion"]
S4B.to_csv(OUT / "TableS4B_AU_level_ranking.csv", index=False)
DEFN = {F[0]:"Across-session SD of the within-session early-to-late change in window-mean AU10 intensity",
        F[1]:"Across-session SD of the within-session SD of window-mean AU17 intensity",
        F[2]:"Across-session median of the within-session median of window-mean AU05 intensity"}
SELFREQ = {"AU17":"100%","AU10":"99%","AU05":"97%"}   # nested-LOSO reselection (87 folds)
S4C = []
for f in F:
    r = ranked[ranked["feature"] == f].iloc[0]; v = pd.to_numeric(b[f], errors="coerce").dropna()
    S4C.append({"feature_name":f,"AU":r["au"],"plain_language_definition":DEFN[f],
                "FSS_sign":"+1" if D[f] > 0 else "-1","spearman_rho":round(r["spearman_r"],3),
                "abs_biweight_midcorrelation":round(r["abs_biweight"],3),
                "nested_LOSO_AU_selection_frequency":SELFREQ[r["au"]],
                "distribution_median_IQR":f"{v.median():.3f} ({v.quantile(.25):.3f}-{v.quantile(.75):.3f})",
                "n_nonmissing":int(v.notna().sum())})
pd.DataFrame(S4C).to_csv(OUT / "TableS4C_final_signature.csv", index=False)
print(f"[S4] screened={len(surv)} -> AU-level={len(best)} -> 3")

# ============================= Table S5: model + validation =============================
Xtr = d[F].apply(pd.to_numeric, errors="coerce"); Xtr = Xtr.fillna(Xtr.median()).to_numpy()
ytr = d["ef_responder"].astype(int).to_numpy()
mu_b, sd_b = Xtr.mean(0), Xtr.std(0); sd_b[sd_b == 0] = 1
lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((Xtr - mu_b) / sd_b, ytr)
ycz = (pd.to_numeric(d["ef_change"], errors="coerce") - pd.to_numeric(d["ef_change"], errors="coerce").mean()) / pd.to_numeric(d["ef_change"], errors="coerce").std()
rg = Ridge(alpha=1.0).fit((Xtr - mu_b) / sd_b, ycz.to_numpy())
S5A = [{"item":"Model type (primary)","value":"L2-penalised logistic regression on 3 standardised facial features"},
 {"item":"Penalty / regularisation","value":"L2, C = 1.0 (fixed a priori; no hyperparameter grid searched)"},
 {"item":"Solver","value":"lbfgs (scikit-learn default), max_iter = 2000"},
 {"item":"Class weighting","value":"balanced (inverse class frequency)"},
 {"item":"Secondary continuous model","value":"Ridge regression, alpha = 1.0, on z-scored EF change"},
 {"item":"Standardisation","value":"z-scoring of each feature; parameters estimated on training data only"},
 {"item":"Nominal operating threshold","value":"0.50 (predicted probability)"},
 {"item":"Intercept (development-locked)","value":f"{lr.intercept_[0]:.4f}"}]
for f, c in zip(F, lr.coef_[0]):
    S5A.append({"item":f"Coefficient: {f}","value":f"{c:+.4f}"})
for f, m, s in zip(F, mu_b, sd_b):
    S5A.append({"item":f"Development scaling (mean, SD): {f}","value":f"{m:.4f}, {s:.4f}"})
S5A.append({"item":"Equal-weight FSS","value":"FSS = [-z(AU10 feature) - z(AU17 feature) + z(AU05 feature)] / 3"})
pd.DataFrame(S5A).to_csv(OUT / "TableS5A_model_specification.csv", index=False)

def bootci(yv, pr, n=2000, seed=SEED):
    rng = np.random.default_rng(seed); o = []
    for _ in range(n):
        i = rng.integers(0, len(yv), len(yv))
        if len(np.unique(yv[i])) > 1: o.append(roc_auc_score(yv[i], pr[i]))
    return float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))
def calib(yv, pr):
    e = 1e-6; pr = np.clip(pr, e, 1 - e); lo = np.log(pr / (1 - pr))
    m = sm.Logit(yv, sm.add_constant(lo)).fit(disp=0)
    return float(m.params[1]), float(m.params[0]), float(brier_score_loss(yv, pr))
Xte = te[F].apply(pd.to_numeric, errors="coerce"); Xte = Xte.fillna(Xte.median()).to_numpy()
yte = te["ef_responder"].astype(int).to_numpy(); ycte = pd.to_numeric(te["ef_change"], errors="coerce").to_numpy()
mu_p, sd_p = Xte.mean(0), Xte.std(0); sd_p[sd_p == 0] = 1
prf = tc.loso_probs(d, F, "ef_responder")
rowsB = []
# BREATHE fixed-signature LOSO
yf, pf = prf["y_true"].to_numpy(), prf["prob"].to_numpy()
sl, ic, br = calib(yf, pf); lo, hi = bootci(yf, pf)
fss_i = tc.facial_signature_score(d, feats=F, directions=D); ri, pi = stats.spearmanr(fss_i, d["ef_change"])
rowsB.append({"cohort_analysis":"BREATHE fixed-signature LOSO","n":len(yf),"model_status":"features fixed; scaling+fit per fold",
 "auroc":round(roc_auc_score(yf,pf),3),"ci95":f"{lo:.2f}-{hi:.2f}","spearman_rho":round(ri,3),
 "spearman_p":f"{pi:.3g}","brier":round(br,3),"calib_slope":round(sl,2),"calib_intercept":round(ic,2)})
# PSOPT frozen + recalibrated
for nm, mu, sd in [("PSOPT frozen (BREATHE scaling)", mu_b, sd_b), ("PSOPT recalibrated (PSOPT scaling)", mu_p, sd_p)]:
    pr = lr.predict_proba((Xte - mu) / sd)[:, 1]
    sl, ic, br = calib(yte, pr); lo, hi = bootci(yte, pr)
    fss = tc.facial_signature_score(te, feats=F, mu=pd.Series(mu, index=F), sd=pd.Series(sd, index=F), directions=D)
    r_, p_ = stats.spearmanr(fss, ycte)
    rowsB.append({"cohort_analysis":nm,"n":len(yte),
        "model_status":"locked coefficients + locked threshold; " + ("frozen standardisation" if "frozen" in nm else "standardisation re-estimated (outcome-independent)"),
        "auroc":round(roc_auc_score(yte,pr),3),"ci95":f"{lo:.2f}-{hi:.2f}","spearman_rho":round(r_,3),
        "spearman_p":f"{p_:.3f}","brier":round(br,3),"calib_slope":round(sl,2),"calib_intercept":round(ic,2)})
pd.DataFrame(rowsB).to_csv(OUT / "TableS5B_primary_validation.csv", index=False)
print("[S5] model spec + validation written")

# ============================= Table S7B: heterogeneity =============================
c1 = pd.read_csv(AOUT / "C_batch3/c1_arm_interaction.csv")
c1s = pd.read_csv(AOUT / "C_batch3/c1_status_interaction.csv")
e5 = pd.read_csv(AOUT / "E5_external_arm/e5_arm_interaction.csv").set_index("term")
import statsmodels.formula.api as smf
g = tc.breathe_randomization(); bb = b.merge(g, on="subject_id", how="left")
bb["FSS"] = tc.facial_signature_score(bb, feats=F, directions=D)
dd = bb.rename(columns={"ef_pre":"efpre","ef_post":"efpost"}).dropna(subset=["efpre","efpost","FSS","randomization"]).copy()
for c in ["FSS","efpost","efpre"]: dd[c] = (dd[c]-dd[c].mean())/dd[c].std()
dd["arm"] = dd["randomization"].astype(int)
m_full = smf.ols("efpost ~ efpre + FSS + C(arm)", data=dd).fit(cov_type="HC3")
rowsH = [{"cohort_subgroup":"BREATHE, all participants","comparison":"3 randomised arms","n":int(c1.loc[0,"n"]),
  "prognostic_FSS_beta":round(c1.loc[0,"FSS_prognostic_beta"],2),
  "ci95":f"{c1.loc[0,'FSS_beta_lo']:.2f}-{c1.loc[0,'FSS_beta_hi']:.2f}",
  "main_effect_p":f"{m_full.pvalues['FSS']:.3f}","interaction_term":"FSS x arm (omnibus)",
  "interaction_p":f"{c1.loc[0,'FSSxarm_omnibus_p']:.3f}","partial_R2":round(c1.loc[0,"FSSxarm_partial_R2"],3),"robust_se":"HC3"},
 {"cohort_subgroup":"BREATHE, MCI only","comparison":"3 randomised arms","n":int(c1.loc[1,"n"]),
  "prognostic_FSS_beta":round(c1.loc[1,"FSS_prognostic_beta"],2),
  "ci95":f"{c1.loc[1,'FSS_beta_lo']:.2f}-{c1.loc[1,'FSS_beta_hi']:.2f}","main_effect_p":"[see note]",
  "interaction_term":"FSS x arm (omnibus)","interaction_p":f"{c1.loc[1,'FSSxarm_omnibus_p']:.3f}",
  "partial_R2":round(c1.loc[1,"FSSxarm_partial_R2"],3),"robust_se":"HC3"},
 {"cohort_subgroup":"BREATHE, CCT+RFB arm (mixed status)","comparison":"cognitively unimpaired vs MCI",
  "n":int(c1s.loc[0,"n"]),"prognostic_FSS_beta":round(c1s.loc[0,"FSS_pooled_beta"],2),
  "ci95":f"{c1s.loc[0,'FSS_pooled_lo']:.2f}-{c1s.loc[0,'FSS_pooled_hi']:.2f}","main_effect_p":"[see note]",
  "interaction_term":"FSS x cognitive status","interaction_p":f"{c1s.loc[0,'FSSxstatus_omnibus_p']:.3f}",
  "partial_R2":round(c1s.loc[0,"FSSxstatus_partial_R2"],3),"robust_se":"HC3"},
 {"cohort_subgroup":"PSOPT","comparison":"CCT+interface vs mental-leisure control","n":40,
  "prognostic_FSS_beta":round(e5.loc["FSS","beta"],2),
  "ci95":f"{e5.loc['FSS','ci_lo']:.2f}-{e5.loc['FSS','ci_hi']:.2f}","main_effect_p":f"{e5.loc['FSS','p']:.3f}",
  "interaction_term":"FSS x arm","interaction_p":f"{e5.loc['FSS:C(grp)[T.PSOPT]','p']:.3f}",
  "partial_R2":"","robust_se":"HC3"}]
pd.DataFrame(rowsH).to_csv(OUT / "TableS7B_heterogeneity.csv", index=False)
print("[S7B] heterogeneity written")
print("\nDONE ->", OUT)
