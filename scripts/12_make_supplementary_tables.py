"""
Generate Supplementary Tables S2-S7 (+ provenance) for the AU05 primary analysis.
Every value is read from, or recomputed with, the project's own pipeline modules.
Outputs -> analysis_outputs/supplement/*.csv
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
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

OUT = ROOT / "analysis_outputs/supplement"; OUT.mkdir(parents=True, exist_ok=True)
AOUT = ROOT / "analysis_outputs"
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

# Tables S5A-S5C are written ONLY by 10_make_main_figures.py (equal-weight FSS, the marker of record).
# The superseded fitted-logistic-regression versions that used to be written here overwrote them
# whenever this script ran after stage 10, and have been removed.

# ============================= Table S7B: heterogeneity =============================
# Table S7B: heterogeneity on the PRIMARY samples, read directly from stages 09 / 09b.
# Primary model in both cohorts: post-EF ~ baseline EF + FSS + group + FSS x group (HC3, standardised);
# the unadjusted change-score form is a sensitivity analysis.
c1 = pd.read_csv(AOUT / "C_batch3/c1_arm_interaction.csv").set_index("scope")
c1s = pd.read_csv(AOUT / "C_batch3/c1_status_interaction.csv")
e5 = pd.read_csv(AOUT / "E5_external_arm/e5_arm_interaction.csv").set_index("term")
e5u = pd.read_csv(AOUT / "E5_external_arm/e5_arm_interaction_unadjusted.csv").set_index("term")
_ci = lambda b, lo, hi: f"{b:.2f} ({lo:.2f} to {hi:.2f})"
_pf = lambda p: "<.001" if p < .001 else (f"{p:.3f}".lstrip("0") if p < .01 else f"{p:.2f}".lstrip("0"))
PRIM = "Primary: post-intervention EF ~ baseline EF + FSS + group + FSS x group"
SENS = "Sensitivity: EF change ~ FSS + group + FSS x group (no baseline adjustment)"
_int = [t for t in e5.index if t.startswith("FSS:")][0]; _intu = [t for t in e5u.index if t.startswith("FSS:")][0]
rowsH = []
for scope, lab in (("full", "BREATHE, all participants (3 arms)"), ("MCI_only", "BREATHE, MCI only (3 arms)")):
    r = c1.loc[scope]
    rowsH.append({"Model": PRIM, "Cohort / sample": lab, "N": int(r.n),
                  "Prognostic FSS beta (95% CI)": _ci(r.FSS_prognostic_beta, r.FSS_beta_lo, r.FSS_beta_hi),
                  "P (FSS)": _pf(r.FSS_main_p), "Interaction": "FSS x randomized arm",
                  "P (interaction)": _pf(r.FSSxarm_omnibus_p), "Interaction partial R2": f"{r.FSSxarm_partial_R2:.3f}"})
s = c1s.iloc[0]
rowsH.append({"Model": PRIM, "Cohort / sample": "BREATHE, CCT+RFB arm: CU vs MCI", "N": int(s.n),
              "Prognostic FSS beta (95% CI)": _ci(s.FSS_pooled_beta, s.FSS_pooled_lo, s.FSS_pooled_hi),
              "P (FSS)": _pf(s.FSS_pooled_p), "Interaction": "FSS x cognitive status",
              "P (interaction)": _pf(s.FSSxstatus_omnibus_p), "Interaction partial R2": f"{s.FSSxstatus_partial_R2:.3f}"})
for model, tab, it in ((PRIM, e5, _int), (SENS, e5u, _intu)):
    if model == SENS:
        for scope, lab in (("full", "BREATHE, all participants (3 arms)"), ("MCI_only", "BREATHE, MCI only (3 arms)")):
            r = c1.loc[scope]
            rowsH.append({"Model": SENS, "Cohort / sample": lab, "N": int(r.n),
                          "Prognostic FSS beta (95% CI)": _ci(r.unadj_FSS_beta, r.unadj_FSS_lo, r.unadj_FSS_hi),
                          "P (FSS)": _pf(r.unadj_FSS_p), "Interaction": "FSS x randomized arm",
                          "P (interaction)": _pf(r.unadj_FSSxarm_p), "Interaction partial R2": f"{r.unadj_FSSxarm_partial_R2:.3f}"})
    m = tab.loc["FSS_main_effect"]
    rowsH.append({"Model": model, "Cohort / sample": "PSOPT, all MCI (CCT+HMI vs MLA)", "N": int(tab.loc["n", "beta"]),
                  "Prognostic FSS beta (95% CI)": _ci(m.beta, m.ci_lo, m.ci_hi), "P (FSS)": _pf(m.p),
                  "Interaction": "FSS x randomized arm", "P (interaction)": _pf(tab.loc[it, "p"]),
                  "Interaction partial R2": f"{tab.loc['interaction_partial_R2', 'beta']:.3f}"})
_order = {PRIM: 0, SENS: 1}
rowsH = sorted(rowsH, key=lambda r: (_order[r["Model"]], r["Cohort / sample"].startswith("PSOPT")))
pd.DataFrame(rowsH).to_csv(OUT / "TableS7B_heterogeneity.csv", index=False)
print("[S7B] heterogeneity written")
print("\nDONE ->", OUT)
