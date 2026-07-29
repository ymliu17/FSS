#!/usr/bin/env python3
"""Stage 4 -- internal validation of the FSS on BREATHE.

Runs nested leave-one-subject-out cross-validation, re-deriving the feature
selection, direction alignment and standardisation inside every training fold, and
the internal full-pipeline permutation test (the outcome is permuted and the whole
pipeline including selection is re-run).

Reports the nested-LOSO row of Table S5B and the internal null of Figure S2.

Usage
-----
    python scripts/04_run_internal_validation.py --config config/paths.yaml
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
    print(f"Nested LOSO over {c.n_dev} folds ...")
    row, _fss = pl.nested_loso_fss(c)
    print(f"  nested AUROC = {row['auroc']}  [{row['ci']}]  rho = {row['rho']}  n = {row['n']}")
    _save("04_nested_loso", [row])

    print(f"Permutation tests ({pl.N_PERM} iterations, one-sided) ...")
    summary, null_int, null_ext = pl.permutation_tests(c)
    perm_dir = output_root() / "permutation"
    perm_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in (("fss_null_internal.csv", null_int),
                      ("fss_null_external.csv", null_ext)):
        pd.DataFrame({"perm_auroc": arr}).to_csv(perm_dir / name, index=False)
        _RUN.note_output(perm_dir / name)
    pd.DataFrame(summary).to_csv(perm_dir / "fss_permutation.csv", index=False)
    _RUN.note_output(perm_dir / "fss_permutation.csv")
    for s in summary:
        print(f"  {s['test']:30s} observed={s['observed']:.4f} "
              f"null_mean={s['null_mean']:.4f} p={s['p']:.4f}")
    print(f"  -> {perm_dir}")


if __name__ == "__main__":
    main()
