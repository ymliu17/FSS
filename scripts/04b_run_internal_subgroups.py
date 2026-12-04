#!/usr/bin/env python3
"""
D1 -- Main discovery prediction (BREATHE-internal) for the cumulative top-3
primary model:
  - LOSO binary classification (ef_responder -> AUROC) + regression (ef_change -> r)
  - task difference: per-task-only and leave-one-task-out feature rebuild
  - intervention-arm difference: responder rate, feature ANOVA, per-arm LOSO
Outputs CSVs + a figure to analysis_outputs/D1_main_prediction/.
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from facial_signature import core as tc
from facial_signature.feature_construction import normalize_subject_id, read_outcomes
from facial_signature.core import session_stats, subject_stats

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/D1_main_prediction"; OUT.mkdir(parents=True, exist_ok=True)
FEATS = tc.PRIMARY_TOP3
WF = ["AU17_mean", "AU10_mean", "AU05_mean"]   # channels used by the top-3 features
TASKS = ["MOT", "RSVP", "Search", "Sweeps", "UFOV"]
ARM = {1: "Arm 1", 2: "Arm 2", 3: "Arm 3"}


def build_sig(win):
    win = win.sort_values(["subject_id", "session_number", "task_idx", "window_idx_in_task"])
    sess = pd.DataFrame([session_stats(g, WF) for _, g in win.groupby(["subject_id", "session_number"])])
    if sess.empty:
        return pd.DataFrame()
    cols = [c for c in sess.columns if c not in ("subject_id", "session_number")]
    return pd.DataFrame([subject_stats(g, cols) for _, g in sess.groupby("subject_id")])


def main():
    b = tc.load_breathe()
    bo = read_outcomes(tc.EF_LABELS, tc.EM_LABELS)

    # ---- 1. primary LOSO clf + reg ----
    auc, n_auc = tc.loso_classify(b, FEATS)
    r, rp, n_r = tc.loso_regress(b, FEATS)
    print(f"[D1.1] LOSO classification AUROC={auc:.3f} (N={n_auc}) | regression r={r:+.3f} p={rp:.4f} (N={n_r})")
    pd.DataFrame([{"analysis": "primary_loso", "auroc": auc, "n_clf": n_auc,
                   "reg_r": r, "reg_p": rp, "n_reg": n_r}]).to_csv(OUT / "d1_primary_loso.csv", index=False)

    # ---- 2. task difference ----
    bw = tc._prep_breathe_windows()
    task_rows = []

    def screen_set(sig, label):
        if sig.empty:
            return
        d = sig[["subject_id"] + FEATS].merge(bo[["subject_id", "ef_change"]], on="subject_id", how="inner")
        for f in FEATS:
            x = pd.to_numeric(d[f], errors="coerce"); y = pd.to_numeric(d["ef_change"], errors="coerce")
            m = x.notna() & y.notna()
            if m.sum() < 15:
                continue
            pr = stats.pearsonr(x[m], y[m]); sr = stats.spearmanr(x[m], y[m])
            task_rows.append({"condition": label, "feature": f, "n": int(m.sum()),
                              "pearson_r": pr[0], "pearson_p": pr[1], "spearman_r": sr[0], "spearman_p": sr[1],
                              "dual_sig": bool(pr[1] < 0.05 and sr[1] < 0.05)})

    # per-condition LOSO AUROC/reg (3-feature model rebuilt on the task-restricted signature)
    task_auc_rows = []

    def loso_set(sig, label):
        if sig.empty:
            return
        d = sig[["subject_id"] + FEATS].merge(bo[["subject_id", "ef_responder", "ef_change"]], on="subject_id", how="inner")
        d = d.dropna(subset=FEATS + ["ef_responder", "ef_change"]).reset_index(drop=True)
        if len(d) < 20 or d["ef_responder"].nunique() < 2:
            return
        auc, na = tc.loso_classify(d, FEATS)
        r, rp, nr = tc.loso_regress(d, FEATS)
        task_auc_rows.append({"condition": label, "n": len(d), "loso_auroc": auc, "reg_r": r, "reg_p": rp})

    for cond, sig in [("FULL", build_sig(bw))] + \
                     [(f"only={t}", build_sig(bw[bw["task_name"] == t])) for t in TASKS] + \
                     [(f"exclude={t}", build_sig(bw[bw["task_name"] != t])) for t in TASKS]:
        screen_set(sig, cond)
        loso_set(sig, cond)
    task_df = pd.DataFrame(task_rows)
    task_df.to_csv(OUT / "d1_task_sensitivity.csv", index=False)
    task_auc_df = pd.DataFrame(task_auc_rows)
    task_auc_df.to_csv(OUT / "d1_task_loso_auroc.csv", index=False)
    print(f"[D1.2] task sensitivity: {task_df['dual_sig'].sum()}/{len(task_df)} feature-conditions dual-sig")
    print(f"[D1.2] task LOSO AUROC by condition:")
    for _, r in task_auc_df.iterrows():
        print(f"        {r['condition']:14s} N={int(r['n']):2d}  AUROC={r['loso_auroc']:.3f}  reg r={r['reg_r']:+.3f}")

    # ---- 3. group difference (AUROC-based): one shared full-cohort LOSO model,
    #        AUROC computed WITHIN each subgroup (stable at small N) ----
    grp = tc.breathe_groups()
    sid2grp = grp.set_index("subject_id")["group"]
    probs = tc.loso_probs(b, FEATS, "ef_responder")           # held-out preds, full cohort
    rr = b.merge(grp[["subject_id", "group"]], on="subject_id", how="inner")  # responder rates

    # 3a HC vs MCI within Arm 1
    auc_3a = tc.subgroup_auroc(probs, sid2grp, ["HC", "Arm 1"])   # 'Arm 1' = MCI(Arm1)
    resp_3a = rr[rr["group"].isin(["HC", "Arm 1"])].groupby("group")["ef_responder"].agg(["mean", "count"])
    d3a = pd.DataFrame([{"subgroup": ("HC" if g == "HC" else "MCI(Arm1)"), "n": auc_3a[g][1],
                         "loso_auroc": auc_3a[g][0], "responder_rate": resp_3a.loc[g, "mean"]} for g in ["HC", "Arm 1"]])
    d3a.to_csv(OUT / "d1_3a_hc_vs_mci_arm1_auroc.csv", index=False)
    print(f"[D1.3a] HC vs MCI(Arm1) subgroup AUROC: " + " | ".join(f"{r.subgroup} AUROC={r.loso_auroc:.3f} (N={int(r.n)}, resp={r.responder_rate:.2f})" for r in d3a.itertuples()))

    # 3b across the 3 MCI arms
    auc_3b = tc.subgroup_auroc(probs, sid2grp, ["Arm 1", "Arm 2", "Arm 3"])
    resp_3b = rr[rr["group"] != "HC"].groupby("group")["ef_responder"].agg(["mean", "count"])
    d3b = pd.DataFrame([{"arm": g, "n": auc_3b[g][1], "loso_auroc": auc_3b[g][0],
                         "responder_rate": resp_3b.loc[g, "mean"] if g in resp_3b.index else np.nan} for g in ["Arm 1", "Arm 2", "Arm 3"]])
    d3b.to_csv(OUT / "d1_3b_across_mci_arms_auroc.csv", index=False)
    print(f"[D1.3b] across MCI arms subgroup AUROC: " + " | ".join(f"{r.arm} AUROC={r.loso_auroc:.3f} (N={int(r.n)})" for r in d3b.itertuples()))

    # ---- figure: (1) task LOSO AUROC  (2) 3a subgroup AUROC  (3) 3b subgroup AUROC ----
    short = tc.short_labels(FEATS)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))

    ax = axes[0]
    order = ["FULL"] + [f"only={t}" for t in TASKS] + [f"exclude={t}" for t in TASKS]
    da = task_auc_df.set_index("condition").reindex(order)
    colors = ["#4C72B0" if c == "FULL" else ("#DD8452" if c.startswith("only") else "#55A868") for c in order]
    ax.bar(range(len(order)), da["loso_auroc"], color=colors)
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.axhline(auc, color="#4C72B0", ls=":", lw=1, label=f"full-model {auc:.2f}")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=60, ha="right", fontsize=8)
    ax.set_ylim(0.3, 1.0); ax.set_ylabel("LOSO AUROC (fixed top-3)")
    ax.set_title("D1.2 Across-task LOSO AUROC\n(one-task / leave-one-task-out)", fontsize=9); ax.legend(fontsize=8)
    for xi, v in enumerate(da["loso_auroc"]):
        if pd.notna(v):
            ax.annotate(f"{v:.2f}", (xi, v), fontsize=6.5, ha="center", va="bottom")

    ax = axes[1]
    bars = ax.bar(d3a["subgroup"], d3a["loso_auroc"], color=["#8C8C8C", "#4C72B0"])
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    for bar, r in zip(bars, d3a.itertuples()):
        ax.text(bar.get_x()+bar.get_width()/2, (r.loso_auroc or 0)+0.02, f"AUROC {r.loso_auroc:.2f}\nN={int(r.n)}", ha="center", fontsize=9)
    ax.set_ylim(0, 1); ax.set_ylabel("subgroup LOSO AUROC")
    ax.set_title("D1.3a HC vs MCI within Arm 1\n(shared model, AUROC within each)", fontsize=9)

    ax = axes[2]
    bars = ax.bar(d3b["arm"].astype(str), d3b["loso_auroc"], color=["#4C72B0", "#DD8452", "#55A868"])
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    for bar, r in zip(bars, d3b.itertuples()):
        lbl = f"AUROC {r.loso_auroc:.2f}\nN={int(r.n)}" if pd.notna(r.loso_auroc) else f"n/a\nN={int(r.n)}"
        ax.text(bar.get_x()+bar.get_width()/2, (r.loso_auroc or 0)+0.02, lbl, ha="center", fontsize=9)
    ax.set_ylim(0, 1); ax.set_ylabel("subgroup LOSO AUROC")
    ax.set_title("D1.3b Across MCI arms (Arm1=MCI only)\n(shared model; Arm2/3 small-N)", fontsize=9)

    plt.suptitle("D1 -- Main prediction (cumulative top-3), BREATHE discovery")
    plt.tight_layout(); plt.savefig(OUT / "D1_main_prediction.png", dpi=200); plt.close()
    print(f"Outputs -> {OUT}")


if __name__ == "__main__":
    main()
