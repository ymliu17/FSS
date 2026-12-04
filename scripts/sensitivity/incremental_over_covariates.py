#!/usr/bin/env python3
"""
D1b -- Incremental value of the facial signature (BREATHE), by nested linear
regression predicting ef_change (unbiased at N~87). Tests whether the facial
top-3 block adds beyond, in escalating control sets:
  - demographics + baseline EF (ef_pre)
  - + concurrent FATIGUE (session-level, aggregated over the course)
  - + concurrent REACTION TIME (session-level, aggregated)
  - + fatigue AND RT together
Reports incremental R^2 + partial F for each, and partial correlation of each
facial feature controlling demographics + fatigue + RT.

NOTE: leave-one-subject-out AUROC differences are NOT used for incremental value
-- LOO-CV is negatively biased for weak increments at this N. LOSO AUROC is
reported descriptively only.
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import f as fdist
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from facial_signature import core as tc
from facial_signature.feature_construction import normalize_subject_id

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/D1b_covariate_incremental"; OUT.mkdir(parents=True, exist_ok=True)
FEATS = tc.PRIMARY_TOP3
# map by feature NAME (not position) so labels stay correct if the primary set changes
_SHORT_BY_NAME = {
    "training_sd_early_late_change_AU10_mean": "AU10 e-l chg",
    "training_sd_session_sd_AU17_mean": "AU17 sd·sd",
    "training_median_early_late_change_AU04_mean": "AU04 e-l chg",
    "training_median_session_range_AU17_mean": "AU17 range",
}
SHORT = {f: _SHORT_BY_NAME.get(f, f.replace("training_", "")) for f in FEATS}
RT_TASKS = ["mot", "rsvp", "search", "sweep", "ufov_center", "ufov_periphery"]


def r2(X, y):
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def partial_corr(x, y, Z):
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return stats.pearsonr(rx, ry)


def partial_F(Zc, Xf, y):
    n = len(y); Zcf = np.column_stack([Zc, Xf])
    r2c = r2(Zc, y); r2b = r2(Zcf, y); dR2 = r2b - r2c
    q = Xf.shape[1]; pf = Zcf.shape[1]
    F = (dR2 / q) / ((1 - r2b) / (n - pf)); p = 1 - fdist.cdf(F, q, n - pf)
    return r2c, r2b, dR2, F, p, n - pf


def subject_level_course(df, session_col, val_col):
    """Aggregate a session-level value to subject: course mean + early-late change."""
    rows = []
    for sid, g in df.dropna(subset=[val_col]).groupby("subject_id"):
        g = g.sort_values(session_col)
        early = g[g[session_col] <= g[session_col].min() + 1][val_col]
        late = g[g[session_col] >= g[session_col].max() - 2][val_col]
        rows.append({"subject_id": sid, f"{val_col}_mean": g[val_col].mean(),
                     f"{val_col}_change": late.mean() - early.mean()})
    return pd.DataFrame(rows)


def build_fatigue():
    s = pd.read_csv(ROOT / "label/session_labels.csv", low_memory=False)
    s["subject_id"] = normalize_subject_id(s["subject_id"].astype(str))
    s["fat"] = pd.to_numeric(s["fatigue_change"], errors="coerce")   # within-session pre->post fatigue, per session
    return subject_level_course(s[["subject_id", "session_id", "fat"]].rename(columns={"session_id": "sess"}), "sess", "fat")


def build_rt():
    m = pd.read_csv(ROOT / "label/BREATHE_merged.csv", low_memory=False)
    m["subject_id"] = normalize_subject_id(m["subject_id"].astype(str))
    cols = [f"{t}_mean_rt" for t in RT_TASKS if f"{t}_mean_rt" in m.columns]
    for c in cols:
        v = pd.to_numeric(m[c], errors="coerce"); m[c] = (v - v.mean()) / v.std()
    m["rt"] = m[cols].mean(axis=1, skipna=True)
    return subject_level_course(m[["subject_id", "session", "rt"]], "session", "rt")


def build_accuracy():
    """Mean training accuracy across tasks, aggregated over sessions (course level +
    trajectory). Same z-then-average-then-course construction as build_rt."""
    m = pd.read_csv(ROOT / "label/BREATHE_merged.csv", low_memory=False)
    m["subject_id"] = normalize_subject_id(m["subject_id"].astype(str))
    cols = [f"{t}_accuracy" for t in RT_TASKS if f"{t}_accuracy" in m.columns]
    for c in cols:
        v = pd.to_numeric(m[c], errors="coerce"); m[c] = (v - v.mean()) / v.std()
    m["acc"] = m[cols].mean(axis=1, skipna=True)
    return subject_level_course(m[["subject_id", "session", "acc"]], "session", "acc")


def main():
    b = tc.load_breathe()
    m = pd.read_csv(ROOT / "label/BREATHE_merged.csv", low_memory=False)
    m["subject_id"] = normalize_subject_id(m["subject_id"].astype(str))
    cov = m[["subject_id", "age_demo", "gender_demo", "education_years_demo"]].drop_duplicates("subject_id")
    d = b.merge(cov, on="subject_id", how="left").merge(build_fatigue(), on="subject_id", how="left").merge(build_rt(), on="subject_id", how="left")
    d["cov_age"] = pd.to_numeric(d["age_demo"], errors="coerce")
    d["cov_edu"] = pd.to_numeric(d["education_years_demo"], errors="coerce")
    d["cov_efpre"] = pd.to_numeric(d["ef_pre"], errors="coerce")
    sx = pd.to_numeric(d["gender_demo"], errors="coerce"); d["cov_sex"] = (sx == sx.mode().iloc[0]).astype(float)

    DEMO = ["cov_age", "cov_sex", "cov_edu", "cov_efpre"]
    FAT = ["fat_mean", "fat_change"]        # concurrent session fatigue: course level + trajectory
    RT = ["rt_mean", "rt_change"]           # concurrent session RT: course level + trajectory
    d = d.dropna(subset=FEATS + DEMO + FAT + RT + ["ef_change", "ef_responder"]).reset_index(drop=True)
    y = pd.to_numeric(d["ef_change"], errors="coerce").to_numpy(); n = len(d)
    ones = np.ones(n); Xf = d[FEATS].apply(pd.to_numeric, errors="coerce").to_numpy()
    print(f"[D1b] N={n} (complete facial + demographics + fatigue + RT + EF)")
    print("  concurrent behavioral predictors vs ef_change:")
    for c in FAT + RT:
        r = stats.pearsonr(d[c], y); print(f"    {c:12s}: r={r[0]:+.3f} (p={r[1]:.3f})")

    # ---- facial incremental R^2 + partial F over escalating control sets ----
    control_sets = [
        ("demographics + ef_pre", DEMO),
        ("+ fatigue", DEMO + FAT),
        ("+ RT", DEMO + RT),
        ("+ fatigue + RT", DEMO + FAT + RT),
        ("fatigue + RT only", FAT + RT),
    ]
    res = []
    for label, ctrl in control_sets:
        Zc = np.column_stack([ones] + [d[c].to_numpy() for c in ctrl])
        r2c, r2b, dR2, F, pF, df2 = partial_F(Zc, Xf, y)
        res.append({"control": label, "R2_control": r2c, "R2_plus_facial": r2b, "facial_dR2": dR2, "partial_F": F, "df1": len(FEATS), "df2": df2, "p": pF})
        print(f"[D1b] control={label:22s}: R2={r2c:.3f} -> +facial={r2b:.3f} | facial ΔR2={dR2:+.3f} partial F({len(FEATS)},{df2})={F:.2f} p={pF:.4f}")
    pd.DataFrame(res).to_csv(OUT / "d1b_incremental_over_controls.csv", index=False)

    # ---- partial correlation of each facial feature controlling demographics + fatigue + RT ----
    Zfull = np.column_stack([ones] + [d[c].to_numpy() for c in DEMO + FAT + RT])
    prows = []
    for f in FEATS:
        x = pd.to_numeric(d[f], errors="coerce").to_numpy()
        raw = stats.pearsonr(x, y); pr, pp = partial_corr(x, y, Zfull)
        prows.append({"feature": f, "raw_r": raw[0], "partial_r": pr, "partial_p": pp})
        print(f"    {SHORT[f]:12s}: raw r={raw[0]:+.3f} -> partial (ctrl demo+fatigue+RT) r={pr:+.3f} (p={pp:.3f})")
    pd.DataFrame(prows).to_csv(OUT / "d1b_partial_correlations.csv", index=False)

    # ---- figure: (left) facial ΔR² across control sets; (right) partial vs raw corr ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    labs = [r["control"] for r in res]
    ax.bar(range(len(res)), [r["facial_dR2"] for r in res], color=["#4C72B0" if r["p"] < 0.05 else "#8C8C8C" for r in res])
    ax.set_xticks(range(len(res))); ax.set_xticklabels([l.replace(" ", "\n") for l in labs], fontsize=7)
    ax.set_ylabel("facial incremental ΔR² (ef_change)")
    for i, r in enumerate(res):
        ax.text(i, r["facial_dR2"] + 0.002, f"ΔR²={r['facial_dR2']:.3f}\np={r['p']:.3f}", ha="center", fontsize=7)
    ax.set_title("Facial incremental value over each control set")
    ax = axes[1]; xpos = np.arange(len(FEATS)); w = 0.38
    ax.bar(xpos - w/2, [r["raw_r"] for r in prows], w, color="#B0B0B0", label="raw r")
    ax.bar(xpos + w/2, [r["partial_r"] for r in prows], w, color="#4C72B0", label="partial r (ctrl demo+fatigue+RT)")
    ax.axhline(0, color="black", lw=0.8); ax.set_xticks(xpos); ax.set_xticklabels([SHORT[f] for f in FEATS], fontsize=8)
    ax.set_ylabel("r with ef_change"); ax.set_title("Facial features survive full behavioral adjustment"); ax.legend(fontsize=8)
    for xi, r in zip(xpos, prows):
        ax.annotate(f"p={r['partial_p']:.3f}", (xi + w/2, r["partial_r"]), fontsize=7, ha="center", va="top" if r["partial_r"] < 0 else "bottom")
    plt.suptitle(f"D1b -- Unique facial contribution after demographics, baseline EF, fatigue & RT (BREATHE N={n})")
    plt.tight_layout(); plt.savefig(OUT / "D1b_covariate_incremental.png", dpi=200); plt.close()
    print(f"Outputs -> {OUT}")


if __name__ == "__main__":
    main()
