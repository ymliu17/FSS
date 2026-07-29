#!/usr/bin/env python3
"""Stage 6 -- early-course analyses (first 25%, first 50%, full course).

Rebuilds the signature features from WINDOW-LEVEL data for each fraction of the
training course, then re-evaluates the locked signature.

IMPORTANT: this is a different feature construction from the precomputed
participant-level table used by stages 3-5, and it yields a different sample size
(BREATHE full course n=88 versus n=87 for the primary fixed-signature analysis).
The two are distinct estimates of the same quantity, not a discrepancy. Keep them
labelled separately when reporting.

Reports Table S5C and Figure 2D/2E.

Usage
-----
    python scripts/06_run_early_course.py --config config/paths.yaml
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
    from facial_signature.intervals import (
        cut_sessions, merge_psopt_labels, signature_from_windows,
    )

    c = pl.load_cohorts()
    rows = pl.early_course(
        c,
        cut_breathe=cut_sessions, sig_breathe=signature_from_windows,
        cut_psopt=cut_sessions, sig_psopt=signature_from_windows,
        merge_psopt=merge_psopt_labels,
    )
    for r in rows:
        print(f"  {r['analysis']:38s} AUROC = {r['auroc']} [{r['ci']}]  "
              f"rho = {r['rho']}  n = {r['n']}")
    _save("06_early_course", rows)


if __name__ == "__main__":
    main()
