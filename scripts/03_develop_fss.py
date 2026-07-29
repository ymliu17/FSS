#!/usr/bin/env python3
"""Stage 3 -- develop the Facial Signature Score on BREATHE.

Evaluates the fixed three-feature signature on the development cohort and fits the
locked two-parameter probability link. No PSOPT data are read.

Reports the fixed-signature BREATHE row of Table S5B and the link reported in
Table S5A.

Usage
-----
    python scripts/03_develop_fss.py --config config/paths.yaml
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
    print(f"Development cohort: n={c.n_dev}  responders={int(c.y_dev.sum())}")
    print(f"Signature: {', '.join(c.features)}")
    print(f"Directions: {[c.directions[f] for f in c.features]}")

    row, fss, link = pl.develop_fixed_signature(c)
    print(f"  fixed-signature AUROC = {row['auroc']}  [{row['ci']}]  rho = {row['rho']}")
    print(f"  LOCKED LINK: logit(p) = {link.params[0]:+.4f} {link.params[1]:+.4f} x FSS")

    _save("03_fixed_signature", [row])
    link_path = OUT / "locked_probability_link.json"
    link_path.write_text(json.dumps(
        {"intercept": float(link.params[0]), "slope": float(link.params[1]),
         "n_fitted_parameters": 2,
         "note": ("Fitted on the development cohort only. Monotone, so AUROC is "
                  "identical on the FSS and probability scales.")}, indent=2))
    _RUN.note_output(link_path)
    print(f"  -> {link_path}")


if __name__ == "__main__":
    main()
