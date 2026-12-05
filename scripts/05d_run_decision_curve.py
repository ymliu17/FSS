#!/usr/bin/env python3
"""Stage 5d -- decision-curve analysis of the locked FSS (Table S14, Figure S4).

Net benefit = TP/n - FP/n x pt/(1 - pt) across threshold probabilities 0.05-0.95, compared
with treat-all and treat-none. Probabilities come from the locked two-parameter link
logit(p) = a + b x FSS, re-derived here from the development cohort exactly as in stage 03.

  BREATHE  nested out-of-fold FSS (selection, signs and scaling re-derived in every fold),
           so the curve carries no selection optimism.
  PSOPT    frozen FSS (development scaling, locked link); no PSOPT outcome is used.

Evaluated for predicting response and for flagging non-response (p = 1 - p_response), the
intended use: identifying participants who may need additional support.

Usage
-----
    python scripts/05d_run_decision_curve.py --config config/paths.yaml
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from facial_signature.runtime import start_run
from facial_signature import pipeline as pl
from facial_signature import plotting as pt
from facial_signature.config import output_root

_RUN = start_run(__file__)
OUT = output_root() / "supplement"
FIG = output_root() / "figures"
for d in (OUT, FIG):
    d.mkdir(parents=True, exist_ok=True)

COLOUR = {"BREATHE (nested FSS)": pt.TEAL, "PSOPT (frozen FSS)": pt.SAGE_DK}
TARGET_TITLE = {"non-response": "Flagging non-response", "response": "Predicting response"}


def plot(dca) -> None:
    cohorts = list(dict.fromkeys(dca.cohort))
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), sharex=True)
    for j, target in enumerate(("non-response", "response")):
        for i, cohort in enumerate(cohorts):
            ax = axes[j, i]
            s = dca[(dca.cohort == cohort) & (dca.target == target)]
            ax.plot(s.threshold, s.model, lw=2.6, color=COLOUR[cohort], label="FSS (locked link)")
            ax.plot(s.threshold, s.treat_all, lw=1.6, ls="--", color=pt.GRAY, label="Treat all")
            ax.axhline(0, lw=1.2, color=pt.INK, label="Treat none")
            # Conventional DCA display: treat-all falls steeply below zero, so clip the floor.
            ax.set_ylim(-0.10, float(s.prevalence.iloc[0]) + 0.05)
            ax.set_title(f"{cohort.split(' ')[0]} (n={int(s.n.iloc[0])}): {TARGET_TITLE[target].lower()}")
            ax.set_ylabel("Net benefit")
            if j == 1:
                ax.set_xlabel("Threshold probability")
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0 and j == 0:
                ax.legend(frameon=False, loc="upper right")
    for k, ax in enumerate(axes.flat):
        ax.text(-0.14, 1.06, "ABCD"[k], transform=ax.transAxes, fontsize=20, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = FIG / f"figureS4_decision_curve.{ext}"
        fig.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight")
        _RUN.note_output(path)
        print(f"  -> {path}")
    plt.close(fig)


def main() -> None:
    c = pl.load_cohorts()
    _row, nested = pl.nested_loso_fss(c)
    _row, _fss, link = pl.develop_fixed_signature(c)
    dca = pl.decision_curve(c, nested, link)
    summary = pl.decision_curve_summary(dca)
    print(summary.round(3).to_string(index=False))

    grid = OUT / "decision_curve_net_benefit.csv"
    dca.round(6).to_csv(grid, index=False)
    table = summary.rename(columns={
        "cohort": "Cohort", "target": "Target", "n": "N", "prevalence": "Prevalence of target",
        "thresholds_beating_both": "Threshold range where FSS exceeds both references",
        "n_thresholds_beating_both": "Thresholds (of 19) where FSS exceeds both references",
        "max_gain_over_best_reference": "Largest net-benefit gain over the better reference",
    }).round(3)
    out = OUT / "TableS14_decision_curve.csv"
    table.to_csv(out, index=False)
    for p in (grid, out):
        _RUN.note_output(p)
    print(f"  -> {out}")
    plot(dca)


if __name__ == "__main__":
    main()
