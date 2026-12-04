"""
Figure 3 (AU05 signature) — incremental value and task robustness, BREATHE-internal.
  A  forest plot of incremental discrimination: ΔAUROC (point + 95% CI) for each
     "<base + FSS> vs <base>" comparison, annotated with the continuous ΔR² + partial-F p
  B  early-course incremental ΔR² trajectory (behavioral vs baseline-characteristics base)
  C  leave-one-task-out AUROC across intervention-course intervals
(The former ROC panel and the single-task dot plot are dropped.)
Output: analysis_outputs/figures/figure3.png/.pdf
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import numpy as np, pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from facial_signature import plotting as _figstyle  # shared font + theme

OUT = ROOT / "analysis_outputs/figures"; OUT.mkdir(parents=True, exist_ok=True)
AOUT = ROOT / "analysis_outputs"
BREATHE, TINT, GRAY, INK = "#007C92", "#6FB3BF", "#bdbdbd", "#333333"

def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color="#e8e8e8", lw=0.7, zorder=0); ax.set_axisbelow(True)

def letter(ax, s, dx=-0.18):
    ax.text(dx, 1.06, s, transform=ax.transAxes, fontsize=21, fontweight="bold", va="bottom", ha="left")

def ptxt(pv, pre="p "):
    return f"{pre}< 0.001" if pv < 0.001 else f"{pre}= {pv:.3f}"

e = pd.read_csv(AOUT / "D1c_incremental_two_base/d1c_early_incremental.csv")
BEH = "session-process (fatigue+accuracy+IIV-RT)"
BAS = "baseline-characteristics (age+sex+edu+adsct)"
BEF = "baseline-characteristics + baseline EF"

fig = plt.figure(figsize=(21, 6.2))
gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.45, 1, 1], wspace=0.42)

# ---------------------------------------------------------------- A: forest (ΔAUROC)
# Primary analysis, full course. Filled = fully nested (selection re-run in every LOSO fold);
# hollow = fixed signature. Annotation: nested ΔAUROC, and the in-sample ΔR² (partial F).
axA = fig.add_subplot(gs[0])
fx = pd.read_csv(AOUT / "D1c_incremental_two_base/d1c_two_base.csv").set_index("base_model")
nx = pd.read_csv(AOUT / "D1c_incremental_two_base/d1c_nested_incremental.csv").set_index("base_model")
rows = [("Behavioral + FSS\nvs. Behavioral", BEH), ("Baseline + FSS\nvs. Baseline", BAS),
        ("Baseline + EF + FSS\nvs. Baseline + EF", BEF)]
y = np.arange(len(rows))[::-1]
for yi, (lab, key) in zip(y, rows):
    f_, n_ = fx.loc[key], nx.loc[key]
    axA.errorbar(f_["dAUROC"], yi + 0.17, xerr=[[f_["dAUROC"] - f_["dAUROC_lo"]], [f_["dAUROC_hi"] - f_["dAUROC"]]],
                 fmt="o", mfc="white", mec=GRAY, color=GRAY, ms=9, capsize=4, lw=1.8, zorder=2)
    d_, lo_, hi_ = n_["dAUROC_nested"], n_["dAUROC_nested_lo"], n_["dAUROC_nested_hi"]
    axA.errorbar(d_, yi - 0.17, xerr=[[d_ - lo_], [hi_ - d_]], fmt="o", color=BREATHE, ms=11, capsize=5, lw=2.4, zorder=3)
    axA.annotate(f"ΔAUROC = {d_:.2f} ({lo_:.2f} to {hi_:.2f})\nΔR² = {f_['incr_R2']:.3f}, {ptxt(f_['partial_F_p'])}",
                 (max(hi_, f_["dAUROC_hi"]), yi), textcoords="offset points", xytext=(14, 0), va="center", fontsize=12.5, color=INK)
axA.axvline(0, color=GRAY, lw=1.4, ls="--", zorder=1)
axA.set_yticks(y); axA.set_yticklabels([r[0] for r in rows], fontsize=13.5)
axA.set_ylim(-0.7, 2.7); axA.set_xlim(-0.12, 0.78)
axA.set_xlabel("ΔAUROC after adding FSS (95% CI)")
from matplotlib.lines import Line2D
axA.legend(handles=[Line2D([], [], marker="o", color=BREATHE, ls="", ms=10, label="Fully nested"),
                    Line2D([], [], marker="o", mfc="white", mec=GRAY, color=GRAY, ls="", ms=9, label="Fixed signature")],
           loc="lower right", fontsize=11.5, frameon=False)
style(axA); letter(axA, "A", dx=-0.34)

# ---------------------------------------------------------------- B: early ΔR² trajectory
axB = fig.add_subplot(gs[1])
order = ["pct25%", "pct50%", "full"]; x = np.arange(3); labs = ["First\n25%", "First\n50%", "Full\ncourse"]
for prefix, c, lab in [(BEH, BREATHE, "Conventional behavioral based model"),
                       (BAS, TINT, "Baseline characteristics based model")]:
    rs = [e[(e["window"] == w) & (e["base_model"].str.startswith(prefix))].iloc[0] for w in order]
    vals = [r["incr_R2"] for r in rs]; ps = [r["partial_F_p"] for r in rs]
    axB.plot(x, vals, "-o", color=c, lw=2.4, ms=9, zorder=3, label=lab)
    for xi, v, pv in zip(x, vals, ps):
        star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))
        axB.annotate(f"{v:.3f}{star}", (xi, v), textcoords="offset points", xytext=(0, 11),
                     ha="center", fontsize=12, color=c)
axB.set_xticks(x); axB.set_xticklabels(labs); axB.set_ylabel("Incremental ΔR² after adding FSS")
axB.set_title("Interval reconstruction (fixed signature)", fontsize=13, color=INK, loc="left")
axB.set_ylim(0, 0.235); axB.set_xlim(-0.4, 2.4)
axB.legend(loc="upper left", fontsize=12, frameon=False)
axB.text(0.98, 0.02, "*p<0.05  **p<0.01  ***p<0.001", transform=axB.transAxes, ha="right",
         va="bottom", fontsize=10.5, color=INK)
style(axB); letter(axB, "B", dx=-0.22)

# ---------------------------------------------------------------- C: leave-one-task-out
axC = fig.add_subplot(gs[2])
# FSS-based task robustness (Table S7A); complete-set reference and LOTO from the same table
_t7 = pd.read_csv(ROOT / "analysis_outputs/supplement/TableS7A_task_robustness.csv")
_IV = {"first 25%": "pct25%", "first 50%": "pct50%", "full course": "full"}
_lo = _t7[_t7.analysis_type == "Leave-one-task-out"].copy()
_lo["window"] = _lo["interval"].map(_IV)
_lo["exclude_task"] = _lo["task_included_or_excluded"].str.replace("excluding ", "", regex=False)
lt = _lo.rename(columns={"auroc": "loto_auroc"})[["window", "exclude_task", "n", "loto_auroc"]]
_cs = _t7[_t7.analysis_type == "Complete task set"].copy()
_cs["window"] = _cs["interval"].map(_IV)
d2 = _cs.set_index("window").rename(columns={"auroc": "loso_auroc"})
axC.axhline(0.5, color=GRAY, lw=1, ls=":", zorder=1)
ends = {}
for task in sorted(lt["exclude_task"].unique()):
    vals = [lt[(lt["window"] == w) & (lt["exclude_task"] == task)]["loto_auroc"].iloc[0] for w in order]
    axC.plot(x, vals, "-", color=TINT, lw=1.6, marker="o", ms=5, zorder=2)
    ends[task] = vals[-1]
ref = [d2.loc[w, "loso_auroc"] for w in order]      # complete task set, same (rebuilt) construction
axC.plot(x, ref, "-", color=BREATHE, lw=3.0, marker="s", ms=9, zorder=4)
items = sorted(ends.items(), key=lambda kv: kv[1])
targets = np.linspace(0.655, 0.815, len(items))
for (task, val), ty in zip(items, targets):
    axC.plot([2.02, 2.16], [val, ty], color=TINT, lw=0.9, zorder=2, clip_on=False)
    axC.annotate(f"w/o {task}", (2.18, ty), fontsize=11.5, va="center", ha="left", color=INK, clip_on=False)
axC.plot([], [], color=BREATHE, lw=3.0, label="Complete task set")
axC.plot([], [], color=TINT, lw=1.6, label="Leave-one-task-out")
axC.set_xticks(x); axC.set_xticklabels(labs); axC.set_ylabel("AUROC")
axC.set_ylim(0.45, 0.85); axC.set_xlim(-0.3, 2.8)
axC.legend(loc="lower right", fontsize=12, frameon=False)
style(axC); letter(axC, "C", dx=-0.22)

fig.savefig(OUT / "figure3.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "figure3.pdf", bbox_inches="tight")
print("Saved -> figure3.png / .pdf")
