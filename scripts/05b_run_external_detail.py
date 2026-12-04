#!/usr/bin/env python3
"""
E1 -- Strict external validation. The cumulative top-3 primary model is
developed entirely on BREATHE (feature selection + fit) and applied to PSOPT,
which is NEVER touched during selection or fitting. Reports classification
AUROC + regression Pearson r with bootstrap 95% CIs and an external ROC curve,
for the full-course signature (headline) plus early windows (pct50%, sess1-3).
(PSOPT randomization arm `group`, 1=PSOPT/2=MLA, is available in the
2026-07-14 export; the external signature x arm interaction is analysed
separately in E5_external_arm_interaction.py. Both arms are active training,
so the pooled external validation here is not affected.)
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from facial_signature import core as tc
from facial_signature.core import session_stats, subject_stats

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/E1_external_psopt"; OUT.mkdir(parents=True, exist_ok=True)
FEATS = tc.PRIMARY_TOP3
WF = ["AU17_mean", "AU10_mean", "AU05_mean"]


def frozen_fss_spearman(b, p):
    """Deployment-frozen FSS: z-scaling parameters (mu/sd) estimated on the
    matching BREATHE window and applied to PSOPT; Spearman of the equal-weight
    sign-aligned FSS vs continuous EF change. Same construction as the §2
    external FSS (E5), computed here per early window."""
    Xb = b[FEATS].apply(pd.to_numeric, errors="coerce")
    mu, sd = Xb.mean(axis=0), Xb.std(axis=0).replace(0, 1)
    fss = tc.facial_signature_score(p, feats=FEATS, mu=mu, sd=sd,
                                    directions=tc.PRIMARY_DIRECTIONS)
    ef = pd.to_numeric(p["ef_change"], errors="coerce")
    m = fss.notna() & ef.notna()
    if m.sum() < 5:
        return np.nan, np.nan, int(m.sum())
    r, pv = stats.spearmanr(fss[m], ef[m])
    return r, pv, int(m.sum())


def sig_from(win):
    win = win.sort_values(["subject_id", "session_number", "task_idx", "window_idx_in_task"])
    sess = pd.DataFrame([session_stats(g, WF) for _, g in win.groupby(["subject_id", "session_number"])])
    cols = [c for c in sess.columns if c not in ("subject_id", "session_number")]
    return pd.DataFrame([subject_stats(g, cols) for _, g in sess.groupby("subject_id")])


def cut(win, kind, param):
    if kind == "range":
        lo, hi = param
        return win[(win["session_number"] >= lo) & (win["session_number"] <= hi)].copy()
    win = win.copy()
    sm = win.groupby("subject_id")["session_number"].max()
    win["c"] = win["subject_id"].map(sm).apply(lambda m: max(1, math.ceil(param * m)))
    return win[win["session_number"] <= win["c"]].drop(columns=["c"])


def merge_breathe(sig):
    from facial_signature.feature_construction import read_outcomes, normalize_subject_id
    bo = read_outcomes(tc.EF_LABELS, tc.EM_LABELS)
    sig = sig.copy(); sig["subject_id"] = normalize_subject_id(sig["subject_id"])
    return sig.merge(bo, on="subject_id", how="inner")


def merge_psopt(sig):
    pl = pd.read_csv(tc.PSOPT_LABELS); pl["subject_id"] = pl["subject_id"].astype(str)
    sig = sig.copy(); sig["subject_id"] = sig["subject_id"].astype(str)
    p = sig.merge(pl[["subject_id", "ef_change", "ef_responder", "usable_strict"]], on="subject_id", how="inner")
    return p[p["usable_strict"] == True].reset_index(drop=True)


def main():
    # ---- headline: full-course signatures ----
    b_full = tc.load_breathe(); p_full = tc.load_psopt()
    res = tc.transfer_eval(b_full, p_full, FEATS)
    print(f"[E1 full] BREATHE-dev N={res['n_train']} -> PSOPT-ext N={res['n_test']}")
    print(f"          classification AUROC={res['auroc']:.3f} [{res['auroc_lo']:.3f},{res['auroc_hi']:.3f}]")
    print(f"          regression r={res['reg_r']:+.3f} [{res['reg_r_lo']:+.3f},{res['reg_r_hi']:+.3f}]")

    # ---- early windows: fixed sessions (1-2,1-3,1-4) and proportions (25%,50%) ----
    # For each window we report external classification AUROC (+CI) and the
    # deployment-frozen FSS Spearman vs continuous EF change (r + p).  reg_r is
    # the ridge predicted-vs-actual Pearson r (kept for continuity); the headline
    # continuous metric is the frozen FSS Spearman, matching §2.
    bw, pw = tc._prep_breathe_windows(), tc._prep_psopt_windows()
    fr, fp, fn = frozen_fss_spearman(b_full, p_full)
    rows = [{"window": "full", "n_test": res["n_test"], "auroc": res["auroc"],
             "auroc_lo": res["auroc_lo"], "auroc_hi": res["auroc_hi"], "reg_r": res["reg_r"],
             "fss_spearman_r": fr, "fss_spearman_p": fp, "fss_n": fn,
             "med_sessions": pw.groupby("subject_id")["session_number"].nunique().median()}]
    for wname, kind, param in [("sess1-2", "range", (1, 2)), ("sess1-3", "range", (1, 3)),
                               ("sess1-4", "range", (1, 4)), ("pct25%", "pct", 0.25),
                               ("pct50%", "pct", 0.50)]:
        pcut = cut(pw, kind, param)
        b = merge_breathe(sig_from(cut(bw, kind, param)))
        p = merge_psopt(sig_from(pcut))
        r = tc.transfer_eval(b, p, FEATS)
        sr, sp, sn = frozen_fss_spearman(b, p)
        ms = pcut[pcut["subject_id"].astype(str).isin(p["subject_id"].astype(str))] \
            .groupby("subject_id")["session_number"].nunique().median()
        rows.append({"window": wname, "n_test": r["n_test"], "auroc": r["auroc"],
                     "auroc_lo": r["auroc_lo"], "auroc_hi": r["auroc_hi"], "reg_r": r["reg_r"],
                     "fss_spearman_r": sr, "fss_spearman_p": sp, "fss_n": sn, "med_sessions": ms})
        print(f"[E1 {wname}] AUROC={r['auroc']:.3f} [{r['auroc_lo']:.3f},{r['auroc_hi']:.3f}] "
              f"| frozen FSS Spearman r={sr:+.3f} p={sp:.4f} | med.sess={ms:.0f}")
    pd.DataFrame(rows).to_csv(OUT / "e1_external_by_window.csv", index=False)

    # ---- ROC (full-course) with bootstrap band ----
    prob, yp = res["prob"], res["y_true"]
    fpr, tpr, _ = roc_curve(yp, prob); grid = np.linspace(0, 1, 101)
    rng = np.random.default_rng(tc.SEED); band = []
    for _ in range(2000):
        idx = rng.integers(0, len(yp), len(yp))
        if len(np.unique(yp[idx])) < 2:
            continue
        f2, t2, _ = roc_curve(yp[idx], prob[idx]); band.append(np.interp(grid, f2, t2))
    band = np.array(band); lo, hi = np.percentile(band, 2.5, 0), np.percentile(band, 97.5, 0)
    plt.figure(figsize=(6, 6))
    plt.fill_between(grid, lo, hi, color="#4C72B0", alpha=0.2, label="95% bootstrap band")
    plt.plot(fpr, tpr, color="#4C72B0", lw=2.5,
             label=f"top-3 primary (AUROC={res['auroc']:.3f} [{res['auroc_lo']:.3f},{res['auroc_hi']:.3f}])")
    plt.plot([0, 1], [0, 1], color="gray", ls="--", lw=1)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("E1 -- Strict external validation on PSOPT\nBREATHE-developed cumulative top-3, full course")
    plt.legend(loc="lower right", fontsize=9); plt.tight_layout()
    plt.savefig(OUT / "E1_external_roc.png", dpi=200); plt.close()

    pd.DataFrame([{"features": ";".join(FEATS), "breathe_dev_n": res["n_train"], "psopt_ext_n": res["n_test"],
                   "auroc": res["auroc"], "auroc_lo": res["auroc_lo"], "auroc_hi": res["auroc_hi"],
                   "reg_r": res["reg_r"], "reg_r_lo": res["reg_r_lo"], "reg_r_hi": res["reg_r_hi"],
                   "fss_spearman_r": fr, "fss_spearman_p": fp, "fss_n": fn}]).to_csv(
        OUT / "e1_external_summary.csv", index=False)
    print(f"Outputs -> {OUT}")


if __name__ == "__main__":
    main()
