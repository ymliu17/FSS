"""Bootstrap 95% AUROC CIs for the task-robustness analyses (Table S7A).
Reproduces D1's task-restricted feature rebuild (build_sig on task-filtered windows) and
D2's leave-one-task-out-by-interval rebuild, then bootstraps the fixed-signature LOSO AUROC
with 2,000 participant-level resamples (seed 42), matching the CI method used elsewhere.
Output: analysis_outputs/supplement/task_robustness_CIs.csv
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import roc_auc_score
from facial_signature import core as tc
from facial_signature.feature_construction import normalize_subject_id as norm

OUT = ROOT / "analysis_outputs/supplement"
F = tc.PRIMARY_TOP3
WF = ["AU17_mean", "AU10_mean", "AU05_mean"]
TASKS = ["MOT", "RSVP", "Search", "Sweeps", "UFOV"]
SEED = 42
b = tc.load_breathe(); lb = b.copy(); lb["subject_id"] = norm(lb["subject_id"].astype(str))
bw = tc._prep_breathe_windows()

def build_sig(win):
    win = win.sort_values(["subject_id", "session_number", "task_idx", "window_idx_in_task"])
    sess = pd.DataFrame([tc.session_stats(g, WF) for _, g in win.groupby(["subject_id", "session_number"])])
    if sess.empty: return pd.DataFrame()
    cols = [c for c in sess.columns if c not in ("subject_id", "session_number")]
    return pd.DataFrame([tc.subject_stats(g, cols) for _, g in sess.groupby("subject_id")])

def cut_pct(win, frac):
    import math
    win = win.copy()
    sm = win.groupby("subject_id")["session_number"].max()
    win["c"] = win["subject_id"].map(sm).apply(lambda m: max(1, math.ceil(frac * m)))
    return win[win["session_number"] <= win["c"]].drop(columns=["c"])

def bootci(yv, pr, nb=2000, seed=SEED):
    rng = np.random.default_rng(seed); o = []
    for _ in range(nb):
        i = rng.integers(0, len(yv), len(yv))
        if len(np.unique(yv[i])) > 1: o.append(roc_auc_score(yv[i], pr[i]))
    return float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))

def evaluate(sig, label, interval):
    if sig.empty or not all(f in sig.columns for f in F): return None
    s = sig.copy(); s["subject_id"] = norm(s["subject_id"].astype(str))
    d = s[["subject_id"] + F].merge(lb[["subject_id", "ef_responder", "ef_change"]],
        on="subject_id", how="inner").dropna(subset=F + ["ef_responder", "ef_change"]).reset_index(drop=True)
    if len(d) < 20: return None
    Xi = d[F].apply(pd.to_numeric, errors="coerce"); Xi = Xi.fillna(Xi.median())
    pp = tc.facial_signature_score(d, feats=F, mu=Xi.mean(), sd=Xi.std().replace(0, 1),
                                   directions=tc.PRIMARY_DIRECTIONS).to_numpy()
    yv = d["ef_responder"].astype(int).to_numpy()
    a = roc_auc_score(yv, pp); lo, hi = bootci(yv, pp)
    from scipy import stats as _st
    rr, rp = _st.spearmanr(pp, pd.to_numeric(d["ef_change"], errors="coerce"))
    return {"analysis_type": ("Complete task set" if label == "FULL" else
                             "Single task only" if label.startswith("only=") else "Leave-one-task-out"),
            "task_included_or_excluded": ("all included" if label == "FULL" else
                f"only {label.split('=')[1]}" if label.startswith("only=") else f"excluding {label.split('=')[1]}"),
            "interval": interval, "n": len(d), "auroc": round(a, 3),
            "auroc_ci95": f"{lo:.2f} to {hi:.2f}",
            "continuous_association_spearman": round(rr, 3),
            "p": ("<0.001" if rp < 0.001 else f"{rp:.3f}")}

rows = []
# ---- full course: complete set, single-task-only, leave-one-task-out ----
for label, win in ([("FULL", bw)] +
                   [(f"only={t}", bw[bw["task_name"] == t]) for t in TASKS] +
                   [(f"exclude={t}", bw[bw["task_name"] != t]) for t in TASKS]):
    r = evaluate(build_sig(win), label, "full course")
    if r: rows.append(r); print(f"  {label:16s} full        AUROC={r['auroc']:.3f} CI={r['auroc_ci95']} n={r['n']}", flush=True)
# ---- intervals: complete set + leave-one-task-out ----
for frac, nm in [(0.25, "first 25%"), (0.50, "first 50%")]:
    wcut = cut_pct(bw, frac)
    r = evaluate(build_sig(wcut), "FULL", nm)
    if r: rows.append(r); print(f"  {'FULL':16s} {nm:11s} AUROC={r['auroc']:.3f} CI={r['auroc_ci95']} n={r['n']}", flush=True)
    for t in TASKS:
        r = evaluate(build_sig(wcut[wcut["task_name"] != t]), f"exclude={t}", nm)
        if r: rows.append(r); print(f"  exclude={t:8s} {nm:11s} AUROC={r['auroc']:.3f} CI={r['auroc_ci95']} n={r['n']}", flush=True)
df = pd.DataFrame(rows)
df.to_csv(OUT / "task_robustness_CIs.csv", index=False)
df.to_csv(OUT / "TableS7A_task_robustness.csv", index=False)
print(f"\nSaved {len(df)} rows -> TableS7A_task_robustness.csv (with bootstrap CIs)")
