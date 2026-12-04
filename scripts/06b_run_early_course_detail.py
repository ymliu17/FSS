#!/usr/bin/env python3
"""
D2 -- Early-session prediction (BREATHE-internal) for cumulative top-3.
Windows: absolute sess1-2 / sess1-3 / sess1-4 / sess2-3 (control) and
percentage 25% / 50% / full. For every window:
  - LOSO binary classification (AUROC) + regression (r)
  - intervention-arm difference (responder rate + per-arm LOSO)
  - task difference (leave-one-task-out dual-sig, BREATHE has task_name)
Uses reduced window-features (AU17/AU10/AU04 channels only) so all breakdowns run fast.
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from facial_signature import core as tc
from facial_signature.feature_construction import read_outcomes
from facial_signature.core import session_stats, subject_stats

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/D2_early_session"; OUT.mkdir(parents=True, exist_ok=True)
FEATS = tc.PRIMARY_TOP3
WF = ["AU17_mean", "AU10_mean", "AU05_mean"]
TASKS = ["MOT", "RSVP", "Search", "Sweeps", "UFOV"]
ARM = {1: "Arm 1", 2: "Arm 2", 3: "Arm 3"}
# window spec: name -> (kind, param); kind in {"range","pct"}
WINDOWS = [("sess1-2", "range", (1, 2)), ("sess1-3", "range", (1, 3)),
           ("sess1-4", "range", (1, 4)), ("sess2-3", "range", (2, 3)),
           ("pct25%", "pct", 0.25), ("pct50%", "pct", 0.50), ("full", "pct", 1.0)]


def sig_from(win):
    win = win.sort_values(["subject_id", "session_number", "task_idx", "window_idx_in_task"])
    sess = pd.DataFrame([session_stats(g, WF) for _, g in win.groupby(["subject_id", "session_number"])])
    if sess.empty:
        return pd.DataFrame()
    cols = [c for c in sess.columns if c not in ("subject_id", "session_number")]
    return pd.DataFrame([subject_stats(g, cols) for _, g in sess.groupby("subject_id")])


def cut(win, kind, param):
    if kind == "range":
        lo, hi = param
        return win[(win["session_number"] >= lo) & (win["session_number"] <= hi)].copy()
    win = win.copy()
    subj_max = win.groupby("subject_id")["session_number"].max()
    win["cutoff"] = win["subject_id"].map(subj_max).apply(lambda m: max(1, math.ceil(param * m)))
    return win[win["session_number"] <= win["cutoff"]].drop(columns=["cutoff"])


def main():
    bo = read_outcomes(tc.EF_LABELS, tc.EM_LABELS)
    rg = tc.breathe_groups()
    sid2grp = rg.set_index("subject_id")["group"]
    bw = tc._prep_breathe_windows()

    main_rows, task_rows = [], []
    for wname, kind, param in WINDOWS:
        wsub = cut(bw, kind, param)
        sig = sig_from(wsub)
        if sig.empty:
            continue
        b = sig[["subject_id"] + FEATS].merge(bo, on="subject_id", how="inner").dropna(subset=["ef_responder", "ef_change"]).reset_index(drop=True)
        auc, n_auc = tc.loso_classify(b, FEATS)
        r, rp, n_r = tc.loso_regress(b, FEATS)
        # FSS composite Spearman vs continuous EF change. FSS is equal-weight /
        # weight-free, so in-sample and per-fold feature scaling give ~identical
        # results; this is the interpretable continuous metric reported in text.
        _fss = tc.facial_signature_score(b, feats=FEATS, directions=tc.PRIMARY_DIRECTIONS)
        _ef = pd.to_numeric(b["ef_change"], errors="coerce")
        _m = _fss.notna() & _ef.notna()
        fss_sr, fss_sp = stats.spearmanr(_fss[_m], _ef[_m]) if _m.sum() >= 5 else (np.nan, np.nan)
        # per-group subgroup AUROC from ONE shared full-window LOSO model (stable at small N)
        probs = tc.loso_probs(b, FEATS, "ef_responder")
        sg = tc.subgroup_auroc(probs, sid2grp, ["HC", "Arm 1", "Arm 2", "Arm 3"])
        arm_auc = {k: (round(v[0], 3) if pd.notna(v[0]) else np.nan) for k, v in sg.items()}
        main_rows.append({"window": wname, "n": len(b), "loso_auroc": auc, "reg_r": r, "reg_p": rp,
                          "fss_spearman_r": fss_sr, "fss_spearman_p": fss_sp,
                          **{f"{k.replace(' ', '')}_auroc": v for k, v in arm_auc.items()}})
        print(f"[D2] {wname:8s} N={len(b):2d} LOSO AUROC={auc:.3f} reg r={r:+.3f}(p={rp:.3f}) "
              f"| FSS Spearman r={fss_sr:+.3f}(p={fss_sp:.3f}) | subgroup AUROC={arm_auc}")
        # across-task: leave-one-task-out LOSO AUROC (fixed top-3, rebuilt on task-excluded windows)
        for t in TASKS:
            s2 = sig_from(wsub[wsub["task_name"] != t])
            if s2.empty:
                continue
            d = s2[["subject_id"] + FEATS].merge(bo[["subject_id", "ef_responder", "ef_change"]], on="subject_id", how="inner").dropna(subset=FEATS + ["ef_responder"]).reset_index(drop=True)
            if len(d) < 20 or d["ef_responder"].nunique() < 2:
                continue
            a, _ = tc.loso_classify(d, FEATS)
            task_rows.append({"window": wname, "exclude_task": t, "n": len(d), "loto_auroc": a})

    md = pd.DataFrame(main_rows); md.to_csv(OUT / "d2_loso_by_window.csv", index=False)
    td = pd.DataFrame(task_rows); td.to_csv(OUT / "d2_task_leaveoneout_auroc.csv", index=False)
    tsum = td.groupby("window")["loto_auroc"].agg(["mean", "min"]).reindex([w[0] for w in WINDOWS]).dropna()
    print("\n[D2 task] leave-one-task-out AUROC per window (mean / min across 5 excluded tasks):")
    print(tsum.round(3).to_string())

    # figure: (left) overall LOSO+reg across windows; (right) per-group LOSO
    # across windows -> shows 3a (HC vs Arm1-MCI) and 3b (across MCI arms)
    order = [w[0] for w in WINDOWS if w[0] in set(md["window"])]
    d = md.set_index("window").reindex(order)
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharex=True)
    ax = axes[0]
    ax.plot(x, d["loso_auroc"], "o-", color="#4C72B0", label="overall LOSO AUROC")
    # leave-one-task-out AUROC band (mean ± min across excluded tasks)
    ts = tsum.reindex(order)
    ax.fill_between(x, ts["min"], d["loso_auroc"], color="#55A868", alpha=0.15, label="leave-one-task-out range")
    ax.plot(x, ts["mean"], "^--", color="#55A868", ms=5, label="leave-one-task-out mean AUROC")
    ax.plot(x, d["reg_r"], "s-", color="#DD8452", label="LOSO Pearson r (regress)")
    ax.axhline(0.5, color="#4C72B0", ls=":", lw=1); ax.axhline(0, color="#DD8452", ls=":", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=30, ha="right")
    ax.set_ylabel("performance"); ax.set_ylim(-0.1, 1.0)
    ax.set_title("D2 overall + across-task AUROC (fixed top-3)"); ax.legend(fontsize=8)
    for xi, (_, rr) in zip(x, d.iterrows()):
        ax.annotate(f"{rr['loso_auroc']:.2f}", (xi, rr["loso_auroc"]), fontsize=7, ha="center", va="bottom")

    ax = axes[1]
    gstyle = [("HC_auroc", "HC", "#8C8C8C"), ("Arm1_auroc", "Arm 1 (MCI)", "#4C72B0"),
              ("Arm2_auroc", "Arm 2", "#DD8452"), ("Arm3_auroc", "Arm 3", "#55A868")]
    for col, lab, c in gstyle:
        if col in d.columns:
            ax.plot(x, d[col], "o-", color=c, label=lab)
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=30, ha="right")
    ax.set_ylabel("subgroup AUROC (shared model)"); ax.set_ylim(0, 1.0)
    ax.set_title("D2 subgroup AUROC -- HC vs MCI(Arm1) [3a] + across MCI arms [3b]\n(Arm2/3 small-N)"); ax.legend(fontsize=8)
    plt.suptitle("D2 -- Early-session prediction (cumulative top-3)")
    plt.tight_layout(); plt.savefig(OUT / "D2_early_session.png", dpi=200); plt.close()
    print(f"\nOutputs -> {OUT}")


if __name__ == "__main__":
    main()
