#!/usr/bin/env python3
"""Stage 5 -- external validation of the locked FSS on PSOPT.

Applies the locked signature and the locked probability link to the external cohort
in two standardisation modes:

  frozen        development standardisation applied unchanged (PRIMARY)
  recalibrated  standardisation re-estimated from the external PREDICTOR
                distribution alone (outcome-independent sensitivity analysis)

PSOPT outcomes are never used for feature selection, weighting, threshold choice or
link fitting. Reports the two PSOPT rows of Table S5B.

Usage
-----
    python scripts/05_run_external_validation.py --config config/paths.yaml
"""

import json
from pathlib import Path

import pandas as pd

from facial_signature.runtime import start_run
from facial_signature import pipeline as pl
from facial_signature.config import output_root

_RUN = start_run(__file__)
OUT = output_root() / "supplement"
OUT.mkdir(parents=True, exist_ok=True)
STAGE = OUT / "_stages"
STAGE.mkdir(parents=True, exist_ok=True)


def _save(stage: str, rows: list[dict]) -> None:
    """Persist one stage's rows so later scripts can assemble the results table."""
    path = STAGE / f"{stage}.json"
    path.write_text(json.dumps(rows, indent=2))
    _RUN.note_output(path)
    print(f"  -> {path}")


def main() -> None:
    c = pl.load_cohorts()
    print(f"External cohort: n={len(c.y_ext)}  responders={int(c.y_ext.sum())}")

    # The link is re-derived from the development cohort only; it never sees PSOPT.
    _dev_row, _fss, link = pl.develop_fixed_signature(c)
    rows = pl.external_validation(c, link)
    for r in rows:
        print(f"  {r['analysis']:28s} AUROC = {r['auroc']} [{r['ci']}]  "
              f"rho = {r['rho']} (p = {r['rho_p']})  Brier = {r['brier']}  "
              f"slope = {r['slope']}  intercept = {r['intercept']}")
    _save("05_external", rows)


if __name__ == "__main__":
    main()
