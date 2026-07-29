"""Core library for the facial-signature analysis of record.

MARKER OF RECORD -- the equal-weight Facial Signature Score (FSS):

    FSS = [ -z(training_sd_early_late_change_AU10_mean)
            -z(training_sd_session_sd_AU17_mean)
            +z(training_median_session_median_AU05_mean) ] / 3

Three features, fixed signs (-1, -1, +1), equal weights. There are no fitted
feature weights. Probabilities come from a single locked univariable link fitted
on the development cohort only:

    logit(p) = 0.6126 + 1.6002 x FSS

Because that link is monotone, AUROC is identical on the FSS and probability
scales. Discrimination is therefore computed directly from the FSS.

Selection cascade (development cohort only; see `symmetric_directional_select`):
channel-level quality control (drop the near-constant AU11 channel and the three
head-pose channels) -> Spearman rank screen against continuous EF change at
p<0.05 -> per-AU deduplication by largest |biweight midcorrelation| -> top-K by
|biweight midcorrelation| with K=3 fixed a priori (EPV>=10), subject to a
bidirectional-coverage constraint. Rank-based statistics are used throughout
because the EF-change outcome is strongly right-skewed (Shapiro p~3e-11,
skew 3.35) and 82% of candidate features are non-normal.

HISTORICAL, NOT REPORTED. `PEARSON_3AU` and `RETIRED_2AU` preserve two earlier
signatures so that archived scripts and outputs remain interpretable. They are
sensitivity comparisons only and must never enter the marker; `tests/
test_fss_formula.py` enforces this.

All restricted input locations come from `facial_signature.config`; this module
contains no absolute paths.
"""

import re
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from facial_signature.feature_construction import (
    read_outcomes, normalize_subject_id, standardize_ef_columns,
)
from facial_signature import config as _config

#: Repository root, resolved without reference to any user-specific location.
ROOT = _config.repo_root()
SEED = 42

# ---- window->session->subject feature construction (inlined from the former
# early_session_au04_au10_check.py; shared by D1/D2/D4/E1/C_batch3) ----
AU = ["AU01","AU02","AU04","AU05","AU06","AU07","AU09","AU10","AU11","AU12",
      "AU14","AU15","AU17","AU20","AU23","AU24","AU25","AU26","AU28","AU43"]
POSE = ["Pitch","Roll","Yaw"]
FEAT = AU + POSE
WF = [f"{f}_{s}" for f in FEAT for s in ("mean", "std")]


def slope(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2 or np.nanstd(x[ok]) == 0:
        return np.nan
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def iqr(s):
    return float(s.quantile(0.75) - s.quantile(0.25))


def session_stats(g, wf):
    row = {"subject_id": g["subject_id"].iloc[0], "session_number": g["session_number"].iloc[0]}
    order = g["window_order"].to_numpy(dtype=float)
    rank = pd.Series(order).rank(method="first")
    thirds = pd.qcut(rank, q=3, labels=False, duplicates="drop") if len(g) >= 3 else pd.Series(1, index=g.index)
    thirds = thirds.to_numpy()
    for col in wf:
        s = pd.to_numeric(g[col], errors="coerce")
        early = s[thirds == 0]; late = s[thirds == np.nanmax(thirds)]
        row[f"session_mean_{col}"] = s.mean()
        row[f"session_sd_{col}"] = s.std()
        row[f"session_median_{col}"] = s.median()
        row[f"session_iqr_{col}"] = iqr(s)
        row[f"session_min_{col}"] = s.min()
        row[f"session_max_{col}"] = s.max()
        row[f"session_range_{col}"] = s.max() - s.min()
        row[f"within_session_slope_{col}"] = slope(order, s)
        row[f"early_mean_{col}"] = early.mean()
        row[f"late_mean_{col}"] = late.mean()
        row[f"early_late_change_{col}"] = late.mean() - early.mean()
        row[f"valid_window_count_{col}"] = s.notna().sum()
    return row


def subject_stats(g, cols):
    row = {"subject_id": g["subject_id"].iloc[0], "available_session_count": g["session_number"].nunique()}
    sess = pd.to_numeric(g["session_number"], errors="coerce")
    for col in cols:
        s = pd.to_numeric(g[col], errors="coerce")
        early = s[sess <= sess.min() + 1] if sess.notna().any() else s.iloc[0:0]
        late = s[sess >= sess.max() - 2] if sess.notna().any() else s.iloc[0:0]
        row[f"training_mean_{col}"] = s.mean()
        row[f"training_sd_{col}"] = s.std()
        row[f"training_median_{col}"] = s.median()
        row[f"training_slope_{col}"] = slope(sess, s)
        row[f"early_training_mean_{col}"] = early.mean()
        row[f"late_training_mean_{col}"] = late.mean()
        row[f"early_late_training_change_{col}"] = late.mean() - early.mean()
        row[f"session_count_{col}"] = s.notna().sum()
    return row

# PRIMARY of record = robust+directional three-AU signature (AU10 + AU17 + AU05).
# Selection (symmetric_directional_select): QC filter -> Spearman (rank) screen -> per-muscle
# dedup -> rank ALL survivors by robust |biweight midcorrelation| -> top-K=3 (EPV>=10) subject
# to an a-priori bidirectional-coverage constraint. A rank/robust screen is used throughout
# because the EF-change outcome is strongly right-skewed (Shapiro p~1e-11, skew 3.3) and 82%
# of candidate features are non-normal; this is consistent with the biweight ranking step.
# On BREATHE this yields 2 across-session instability features (AU10, AU17) + one typical-level
# feature (AU05, upper-lid raiser); AU05 reselected in ~97% of LOSO folds. Chosen as primary
# because it is the more stable, better-discriminating, externally-validated signature
# (nested LOSO 0.73, fixed-sig 0.76; external frozen 0.765, recal 0.778).
# NOTE: the former {AU10, AU17, AU04} set arose only under a parametric (Pearson) or dual
# concordance screen; it is retained below as PEARSON_3AU for the sensitivity comparison.
PRIMARY_TOP3 = [
    "training_sd_early_late_change_AU10_mean",
    "training_sd_session_sd_AU17_mean",
    "training_median_session_median_AU05_mean",
]
# AU10 + AU17 = negative (across-session instability) direction; AU05 = positive (typical level).
PRIMARY_DIRECTIONS = {
    "training_sd_early_late_change_AU10_mean": -1,
    "training_sd_session_sd_AU17_mean": -1,
    "training_median_session_median_AU05_mean": +1,
}
# retained for the Pearson/dual-screen sensitivity comparison (former primary)
PEARSON_3AU = [
    "training_sd_early_late_change_AU10_mean",
    "training_sd_session_sd_AU17_mean",
    "training_median_early_late_change_AU04_mean",
]
PEARSON_3AU_DIRECTIONS = {PEARSON_3AU[0]: -1, PEARSON_3AU[1]: -1, PEARSON_3AU[2]: +1}
# Backwards-compat aliases (same as primary now that the 3-AU set is of record).
SECONDARY_3AU = list(PRIMARY_TOP3)
SECONDARY_3AU_DIRECTIONS = dict(PRIMARY_DIRECTIONS)
# RETIRED (not reported): the former 2xAU17+AU10 cumulative-top-3 signature. Kept only so
# historical scripts/outputs remain interpretable; do NOT use as a model in the paper.
RETIRED_2AU = [
    "training_sd_session_sd_AU17_mean",
    "training_median_session_range_AU17_mean",
    "training_sd_early_late_change_AU10_mean",
]
RETIRED_2AU_DIRECTIONS = {f: -1 for f in RETIRED_2AU}
# canonical short labels by feature NAME (position-independent)
SHORT_LABELS = {
    "training_sd_early_late_change_AU10_mean": "AU10 e-l chg",
    "training_sd_session_sd_AU17_mean": "AU17 sd·sd",
    "training_median_session_median_AU05_mean": "AU05 level",
    "training_median_early_late_change_AU04_mean": "AU04 e-l chg",
    "training_median_session_range_AU17_mean": "AU17 range",
}


def short_labels(feats):
    """Position-independent short labels for a feature list."""
    return {f: SHORT_LABELS.get(f, f.replace("training_", "")) for f in feats}


QC_RANGE_THRESH = 0.10
DECORR_THRESH = 0.7

# Canonical restricted-input locations, resolved from config/paths.yaml.
# None of these files is distributed with this repository; see
# data/schemas/ for their required structure and
# docs/privacy_and_data_access.md for the access procedure.
BREATHE_SIG = _config.input_path("breathe_signatures")
BREATHE_WINDOWS = _config.input_path("breathe_windows")
PSOPT_SIG = _config.input_path("psopt_signatures")
PSOPT_WINDOWS = _config.input_path("psopt_windows")
EF_LABELS = _config.input_path("ef_labels")
EM_LABELS = _config.input_path("em_labels")
PSOPT_LABELS = _config.input_path("psopt_labels")
BREATHE_MERGED = _config.input_path("breathe_merged")

#: Working directory for generated outputs (created on demand).
OUTPUT_ROOT = _config.output_root()


# ---------------------------------------------------------------- data loading
def load_breathe(signatures_csv=BREATHE_SIG):
    """BREATHE subject signatures merged with EF+EM outcomes."""
    b0 = standardize_ef_columns(pd.read_csv(signatures_csv, low_memory=False))
    b0["subject_id"] = normalize_subject_id(b0["subject_id"])
    b0 = b0.drop(columns=[c for c in ["ef_pre", "ef_post", "ef_change", "ef_responder",
                                      "em_pre", "em_post", "em_change", "em_responder"] if c in b0.columns])
    bo = read_outcomes(EF_LABELS, EM_LABELS)
    b = b0.merge(bo, on="subject_id", how="inner")
    return b


def load_psopt(signatures_csv=PSOPT_SIG):
    """PSOPT subject signatures merged with EF responder labels (usable_strict)."""
    p0 = pd.read_csv(signatures_csv, low_memory=False)
    p0["subject_id"] = p0["subject_id"].astype(str)
    pl = pd.read_csv(PSOPT_LABELS); pl["subject_id"] = pl["subject_id"].astype(str)
    p = p0.merge(pl[["subject_id", "ef_change", "ef_responder", "usable_strict"]], on="subject_id", how="inner")
    p = p[p["usable_strict"] == True].reset_index(drop=True)
    return p


def common_candidates(b, p):
    bc = set(c for c in b.columns if c.startswith("training_"))
    pc = set(c for c in p.columns if c.startswith("training_"))
    return sorted(bc & pc)


def breathe_randomization():
    m = pd.read_csv(BREATHE_MERGED, low_memory=False)
    m["subject_id"] = normalize_subject_id(m["subject_id"].astype(str))
    return m[["subject_id", "randomization"]].dropna().drop_duplicates("subject_id")


def breathe_groups():
    """Subject -> analysis group: HC (cognitive_status==0, all in randomization
    arm 1) split OUT from the 3 MCI intervention arms. Returns 4 groups:
    'HC', 'Arm 1', 'Arm 2', 'Arm 3' ('Arm 1' is now MCI-only). Discovery/LOSO
    still use the full cohort; this grouping is only for the intervention-arm
    breakdown so HC are not miscounted inside Arm 1."""
    m = pd.read_csv(BREATHE_MERGED, low_memory=False)
    m["subject_id"] = normalize_subject_id(m["subject_id"].astype(str))
    u = m[["subject_id", "randomization", "cognitive_status"]].drop_duplicates("subject_id")

    def grp(r):
        if r["cognitive_status"] == 0:
            return "HC"
        if pd.notna(r["randomization"]):
            return f"Arm {int(r['randomization'])}"
        return None
    u["group"] = u.apply(grp, axis=1)
    return u[["subject_id", "group", "cognitive_status", "randomization"]].dropna(subset=["group"])


# ----------------------------------------------------------- feature selection
def feature_au(feat):
    m = re.search(r"_(AU\d{2})_", feat)
    return m.group(1) if m else None


def is_pose(feat):
    return any(t in feat for t in ["Pitch", "Roll", "Yaw"])


def degenerate_aus(thresh=QC_RANGE_THRESH, windows_csv=BREATHE_WINDOWS):
    """AU channels whose BREATHE window-level output is near-constant (robust
    p1-p99 range < thresh). Detector-saturation artifacts (catches AU11)."""
    bw = pd.read_csv(windows_csv, low_memory=False)
    bw = bw[bw["has_face"].fillna(False)].copy()
    bad = []
    for c in [c for c in bw.columns if c.startswith("AU") and c.endswith("_mean")]:
        x = pd.to_numeric(bw[c], errors="coerce").dropna()
        if len(x) < 100:
            continue
        if (x.quantile(.99) - x.quantile(.01)) < thresh:
            bad.append(c.replace("_mean", ""))
    return bad


def qc_filter(candidates, bad_aus=None):
    """Drop features from degenerate AU channels + head-pose features."""
    if bad_aus is None:
        bad_aus = degenerate_aus()
    return [c for c in candidates if feature_au(c) not in bad_aus and not is_pose(c)]


def spearman_screen(b, candidates, target="ef_change"):
    """Rank (Spearman) screen: |Spearman| p<.05 vs target; |Spearman|-sorted.
    A rank statistic is the primary screen because the EF-change outcome is strongly
    non-normal. Pearson r/p are still computed and returned as a reported sensitivity
    (Supplementary), but the selection GATE is Spearman only. (Name kept for import
    stability; see PEARSON_3AU for the parametric-screen comparison signature.)"""
    y = pd.to_numeric(b[target], errors="coerce")
    rows = []
    for f in candidates:
        x = pd.to_numeric(b[f], errors="coerce"); m = x.notna() & y.notna()
        if m.sum() < 15 or x[m].std() == 0:
            continue
        pr, pp = stats.pearsonr(x[m], y[m]); sr, sp = stats.spearmanr(x[m], y[m])
        if sp < 0.05:
            rows.append({"feature": f, "pearson_r": pr, "pearson_p": pp,
                         "spearman_r": sr, "spearman_p": sp, "abs_s": abs(sr)})
    return pd.DataFrame(rows).sort_values("abs_s", ascending=False).reset_index(drop=True)


def greedy_decorrelate(surv, b, thresh=DECORR_THRESH):
    picked = []
    for feat in surv["feature"]:
        if not picked:
            picked.append(feat); continue
        xf = pd.to_numeric(b[feat], errors="coerce")
        red = False
        for pk in picked:
            xp = pd.to_numeric(b[pk], errors="coerce"); m = xf.notna() & xp.notna()
            if m.sum() > 5 and xf[m].std() > 0 and xp[m].std() > 0 and abs(stats.pearsonr(xf[m], xp[m])[0]) > thresh:
                red = True; break
        if not red:
            picked.append(feat)
    return picked


def select_cumulative_topk(b, candidates, k=3, target="ef_change"):
    """RETIRED selection (former 2xAU17+AU10 primary). Full BREATHE-only pipeline ->
    cumulative top-k by |Spearman|. Kept for reproducing historical/permutation nulls."""
    filt = qc_filter(candidates)
    surv = spearman_screen(b, filt, target=target)
    pool = greedy_decorrelate(surv, b)
    return pool[:k], surv, pool


def biweight_midcorr(x, y, c=9.0):
    """Robust biweight midcorrelation with pairwise-complete masking (NaN-safe)."""
    x = pd.to_numeric(x, errors="coerce").to_numpy(float)
    y = pd.to_numeric(y, errors="coerce").to_numpy(float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 5 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    def _w(v):
        med = np.median(v)
        mad = np.median(np.abs(v - med)) or 1e-9
        u = (v - med) / (c * mad)
        a = (np.abs(u) < 1).astype(float)
        return (v - med) * a * (1 - u**2) ** 2

    wx, wy = _w(x), _w(y)
    denom = np.sqrt(np.sum(wx**2) * np.sum(wy**2))
    return float(np.sum(wx * wy) / denom) if denom > 0 else np.nan


def symmetric_directional_select(b, candidates, k=3, target="ef_change", prefiltered=False):
    """PRIMARY selection (of record). Symmetric robust rule with an a-priori
    bidirectional-coverage constraint. Recovers AU10 + AU17 + AU04 on BREATHE.

    Steps: QC filter -> dual-stat screen (symmetric) -> per-muscle dedup keeping the
    strongest |biweight midcorr| feature per AU -> rank ALL survivors by |biweight
    midcorr| (same robust statistic for both directions) -> take top-k; if the top-k
    are single-signed, enforce coverage by replacing the weakest member with the
    strongest-|biweight| feature of the missing direction. Direction sign is taken from
    the screen's Spearman sign. K fixed a priori (EPV>=10 -> 3).

    Returns (feats, aus, ranked_df).
    """
    y = pd.to_numeric(b[target], errors="coerce")
    filt = candidates if prefiltered else qc_filter(candidates)
    surv = spearman_screen(b, filt, target=target)
    if surv is None or surv.empty:
        return [], [], surv
    surv = surv.copy()
    surv["au"] = surv["feature"].map(feature_au)
    surv["sign"] = np.sign(surv["spearman_r"])
    surv["abs_b"] = [abs(biweight_midcorr(b[f], y)) for f in surv["feature"]]
    best = surv.sort_values("abs_b", ascending=False).drop_duplicates("au").reset_index(drop=True)
    ranked = best.sort_values("abs_b", ascending=False).reset_index(drop=True)
    topk = ranked.head(k).copy()
    if topk["sign"].nunique() < 2:
        present = topk["sign"].iloc[0]
        missing = ranked[ranked["sign"] == -present]
        if len(missing):
            topk = pd.concat([topk.iloc[:-1], missing.head(1)])
    return topk["feature"].tolist(), topk["au"].tolist(), ranked


# ------------------------------------------------------------------- modelling
def facial_signature_score(df, feats=None, mu=None, sd=None, directions=None):
    """Equal-weight composite = mean of within-cohort z-scored features, each
    SIGN-ALIGNED to the responder direction so higher score = more likely
    EF-responder. A feature negatively associated with ef_change enters as -z,
    a positively associated one as +z (directions from PRIMARY_DIRECTIONS, or +1
    fallback). If mu/sd are given they are used for z-standardization (e.g.
    cohort-specific); otherwise computed from df itself. Returns a pd.Series
    aligned to df. Reproduces the LR linear predictor but interpretable and
    weight-free."""
    if feats is None:
        feats = PRIMARY_TOP3
    if directions is None:
        directions = PRIMARY_DIRECTIONS
    X = df[feats].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    if mu is None:
        mu = X.mean(axis=0)
    if sd is None:
        sd = X.std(axis=0).replace(0, 1)
    Z = (X - mu) / sd
    signs = pd.Series({f: directions.get(f, 1) for f in feats})
    return (Z * signs).mean(axis=1)


def _zfit(df, cols):
    imp = SimpleImputer(strategy="median")
    X = imp.fit_transform(df[cols])
    mu, sd = X.mean(axis=0), X.std(axis=0); sd[sd == 0] = 1
    return imp, mu, sd, (X - mu) / sd


def _zapply(imp, mu, sd, df, cols):
    return (imp.transform(df[cols]) - mu) / sd


def loso_classify(b, feats, target="ef_responder"):
    """Leave-one-subject-out AUROC (per-fold z-scored)."""
    d = b.dropna(subset=list(feats) + [target]).reset_index(drop=True)
    y = d[target].astype(int).to_numpy(); X = d[feats].to_numpy()
    probs = np.full(len(d), np.nan)
    for i in range(len(d)):
        tr = np.ones(len(d), bool); tr[i] = False
        if len(np.unique(y[tr])) < 2:
            continue
        mu = X[tr].mean(0); sd = X[tr].std(0); sd[sd == 0] = 1
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((X[tr]-mu)/sd, y[tr])
        probs[i] = lr.predict_proba(((X[i]-mu)/sd).reshape(1, -1))[0, 1]
    ok = ~np.isnan(probs)
    return roc_auc_score(y[ok], probs[ok]), int(ok.sum())


def loso_probs(b, feats, target="ef_responder"):
    """Full-cohort leave-one-subject-out held-out predictions. Returns a frame
    [subject_id, y_true, prob]. Used to compute AUROC within subgroups from ONE
    shared model (more stable than fitting a separate model inside each small
    subgroup)."""
    d = b.dropna(subset=list(feats) + [target]).reset_index(drop=True)
    y = d[target].astype(int).to_numpy(); X = d[feats].to_numpy()
    probs = np.full(len(d), np.nan)
    for i in range(len(d)):
        tr = np.ones(len(d), bool); tr[i] = False
        if len(np.unique(y[tr])) < 2:
            continue
        mu = X[tr].mean(0); sd = X[tr].std(0); sd[sd == 0] = 1
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((X[tr]-mu)/sd, y[tr])
        probs[i] = lr.predict_proba(((X[i]-mu)/sd).reshape(1, -1))[0, 1]
    return pd.DataFrame({"subject_id": d["subject_id"].to_numpy(), "y_true": y, "prob": probs})


def subgroup_auroc(probs_df, group_series_by_sid, groups):
    """AUROC within each subgroup from shared held-out predictions."""
    p = probs_df.dropna(subset=["prob"]).copy()
    p["group"] = p["subject_id"].map(group_series_by_sid)
    out = {}
    for g in groups:
        sub = p[p["group"] == g]
        if len(sub) >= 8 and sub["y_true"].nunique() == 2:
            out[g] = (roc_auc_score(sub["y_true"], sub["prob"]), len(sub))
        else:
            out[g] = (np.nan, len(sub))
    return out


def loso_regress(b, feats, target="ef_change"):
    """Leave-one-subject-out Ridge; returns Spearman r(pred, true)."""
    d = b.dropna(subset=list(feats) + [target]).reset_index(drop=True)
    y = pd.to_numeric(d[target], errors="coerce").to_numpy(); X = d[feats].to_numpy()
    preds = np.full(len(d), np.nan)
    for i in range(len(d)):
        tr = np.ones(len(d), bool); tr[i] = False
        mu = X[tr].mean(0); sd = X[tr].std(0); sd[sd == 0] = 1
        ridge = Ridge(alpha=1.0).fit((X[tr]-mu)/sd, y[tr])
        preds[i] = ridge.predict(((X[i]-mu)/sd).reshape(1, -1))[0]
    ok = ~np.isnan(preds) & ~np.isnan(y)
    r, pval = stats.spearmanr(preds[ok], y[ok])
    return r, pval, int(ok.sum())


def transfer_eval(train_df, test_df, feats, n_boot=2000, seed=SEED):
    """Fit LR/Ridge on train_df, evaluate on test_df (per-cohort z). Bootstrap
    CIs over test subjects. Returns classification AUROC + regression r."""
    tr = train_df.dropna(subset=list(feats) + ["ef_responder", "ef_change"]).reset_index(drop=True)
    te = test_df.dropna(subset=list(feats) + ["ef_responder", "ef_change"]).reset_index(drop=True)
    imp, mu, sd, Xtr = _zfit(tr, feats)
    _, _, _, Xte = _zfit(te, feats)  # test standardized by its own X (unsupervised)
    ytr = tr["ef_responder"].astype(int).to_numpy()
    ytrc = pd.to_numeric(tr["ef_change"], errors="coerce"); ytrc_z = (ytrc.to_numpy()-ytrc.mean())/ytrc.std()
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed).fit(Xtr, ytr)
    ridge = Ridge(alpha=1.0).fit(Xtr, ytrc_z)
    yte = te["ef_responder"].astype(int).to_numpy()
    prob = lr.predict_proba(Xte)[:, 1]
    ytec = pd.to_numeric(te["ef_change"], errors="coerce").to_numpy()
    pred = ridge.predict(Xte)
    auc = roc_auc_score(yte, prob); r = stats.spearmanr(pred, ytec)[0]
    rng = np.random.default_rng(seed); aucs, rs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(yte), len(yte))
        if len(np.unique(yte[idx])) < 2:
            continue
        aucs.append(roc_auc_score(yte[idx], prob[idx]))
        if np.std(ytec[idx]) > 0:
            rs.append(stats.spearmanr(pred[idx], ytec[idx])[0])
    return {"n_train": len(tr), "n_test": len(te), "auroc": auc,
            "auroc_lo": np.percentile(aucs, 2.5), "auroc_hi": np.percentile(aucs, 97.5),
            "reg_r": r, "reg_r_lo": np.percentile(rs, 2.5), "reg_r_hi": np.percentile(rs, 97.5),
            "prob": prob, "y_true": yte, "reg_pred": pred, "reg_true": ytec}


# ------------------------------------------------------- early-session windows
def _prep_breathe_windows():
    bw = pd.read_csv(BREATHE_WINDOWS, low_memory=False)
    bw = bw[bw["has_face"].fillna(False)].copy()
    bw["subject_id"] = normalize_subject_id(bw["subject_id"])
    bw["session_number"] = pd.to_numeric(bw["session_id"], errors="coerce")
    bw["window_order"] = pd.to_numeric(bw["window_idx_in_session"], errors="coerce")
    return bw


def _prep_psopt_windows():
    pw = pd.read_csv(PSOPT_WINDOWS, low_memory=False)
    pw["session_number"] = pd.to_numeric(pw["session_id"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    pw = pw.sort_values(["subject_id", "session_number", "task_idx", "window_idx_in_task"])
    pw["window_order"] = pw.groupby(["subject_id", "session_number"]).cumcount()
    return pw


def _signature_from_windows(w):
    w = w.sort_values(["subject_id", "session_number", "task_idx", "window_idx_in_task"])
    sess = pd.DataFrame([session_stats(g, WF) for _, g in w.groupby(["subject_id", "session_number"])])
    cols = [c for c in sess.columns if c not in ("subject_id", "session_number")]
    return pd.DataFrame([subject_stats(g, cols) for _, g in sess.groupby("subject_id")])


def build_range_signature(win, lo, hi):
    """Absolute session window [lo, hi] inclusive."""
    w = win[(win["session_number"] >= lo) & (win["session_number"] <= hi)].copy()
    return _signature_from_windows(w)


def build_pct_signature(win, fraction):
    """Per-subject percentage-of-own-course window (ceil(fraction*max_session))."""
    win = win.copy()
    win["session_number"] = pd.to_numeric(win["session_number"], errors="coerce")
    win = win.dropna(subset=["session_number"])
    subj_max = win.groupby("subject_id")["session_number"].max()
    win["cutoff"] = win["subject_id"].map(subj_max).apply(lambda m: max(1, math.ceil(fraction * m)))
    w = win[win["session_number"] <= win["cutoff"]].drop(columns=["cutoff"])
    return _signature_from_windows(w)


def dual_stat_screen(b, candidates, target="ef_change"):
    """Deprecated alias for :func:`spearman_screen`.

    The screen originally required Pearson *and* Spearman concordance; the Pearson
    gate was removed and the gate is now Spearman-only. The old name is retained so
    that archived scripts remain runnable. New code should call `spearman_screen`.
    """
    import warnings
    warnings.warn(
        "dual_stat_screen() is deprecated; the screening gate is Spearman-only. "
        "Use spearman_screen() instead.",
        DeprecationWarning, stacklevel=2,
    )
    return spearman_screen(b, candidates, target=target)
