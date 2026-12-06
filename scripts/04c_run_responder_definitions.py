#!/usr/bin/env python3
"""Stage 4c -- robustness to the responder definition (Table S8).

The signature is selected on continuous EF change, so changing the binary threshold changes only
the evaluation labels, not the signature. Thresholds are defined within cohort:

  EF change > 0 (primary), > 0.2 SD and > 0.5 SD of baseline EF, and the Jacobson-Truax reliable
  change index (RCI) > 1.0 and > 1.645, with SDdiff = sqrt(2) * SD(baseline EF) * sqrt(1 - r) and
  r the pre-post correlation (alternate test versions were used at the two timepoints).

BREATHE is evaluated by the nested out-of-fold FSS and the fixed-signature FSS; PSOPT by the locked
FSS under frozen and recalibrated standardisation. AUROCs from fewer than 10 responders are flagged.
Runs the nested LOSO once (about 2 minutes).

Usage
-----
    python scripts/04c_run_responder_definitions.py --config config/paths.yaml
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from facial_signature.runtime import start_run
from facial_signature import pipeline as pl
from facial_signature import participants as pt
from facial_signature.config import output_root

_RUN = start_run(__file__)
OUT = output_root() / "supplement"
OUT.mkdir(parents=True, exist_ok=True)


def responder_table(t, scores, cohort):
    sd = t["ef_pre"].std()
    r = stats.pearsonr(t["ef_pre"], t["ef_post"])[0]
    se = np.sqrt(2) * sd * np.sqrt(1 - r)
    print(f"  {cohort}: SD(baseline EF) = {sd:.3f}, pre-post r = {r:.2f}, SDdiff = {se:.3f}")
    defs = [("EF change > 0 (primary)", t["ef_change"] > 0),
            ("EF change > 0.2 SD of baseline EF", t["ef_change"] > .2 * sd),
            ("EF change > 0.5 SD of baseline EF", t["ef_change"] > .5 * sd),
            ("Reliable change index > 1.0", t["ef_change"] / se > 1.0),
            ("Reliable change index > 1.645", t["ef_change"] / se > 1.645)]
    rows = []
    for name, lab in defs:
        y = lab.astype(int).to_numpy()
        row = {"Cohort": cohort, "Responder definition": name,
               "Responders, n/N (%)": f"{y.sum()}/{len(y)} ({y.mean():.0%})"}
        for label, col in scores:
            if 0 < y.sum() < len(y):
                s = t[col].to_numpy()
                a = roc_auc_score(y, s)
                lo, hi = pl.bootstrap_auroc_ci(y, s)
                row[f"AUROC, {label} (95% CI)"] = pt.ci(a, lo, hi) + (" †" if y.sum() < 10 else "")
        rows.append(row)
    return rows


def main() -> None:
    c = pl.load_cohorts()
    _row, nested = pl.nested_loso_fss(c)
    bt = pt.breathe(c, nested)
    ps = pt.psopt(c)
    rows = responder_table(bt, [("Nested LOSO", "FSS_nested"), ("Fixed signature", "FSS_fixed")], "BREATHE")
    rows += responder_table(ps, [("Frozen", "FSS_frozen"), ("Recalibrated", "FSS_recal")], "PSOPT")
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "TableS8_responder_definitions.csv", index=False)
    _RUN.note_output(OUT / "TableS8_responder_definitions.csv")


if __name__ == "__main__":
    main()
