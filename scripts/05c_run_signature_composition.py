#!/usr/bin/env python3
"""Stage 5c -- signature-composition sensitivity (Table S13).

The positive slot of the signature is filled by the bidirectional-coverage rule. Under
nested LOSO it alternates between the AU05 feature and an AU24 feature, and bootstrap
reselection of every individual AU is below 40% (docs/reproducibility.md). This stage asks
whether the result depends on which feature fills that slot, by scoring three fixed
compositions with the published equal-weight formula:

  published     AU10-, AU17-, AU05+
  alternative   AU10-, AU17-, AU24+
  negative-only AU10-, AU17-

BREATHE: fixed-signature AUROC on the primary analysis sample (N=87). PSOPT: frozen
(BREATHE scaling) and recalibrated (PSOPT predictor distribution only). No PSOPT outcome is
used. The alternatives were chosen after the published signature was locked, so they are a
sensitivity analysis, not competing models.

Usage
-----
    python scripts/05c_run_signature_composition.py --config config/paths.yaml
"""

import pandas as pd
from scipy import stats

from facial_signature.runtime import start_run
from facial_signature import pipeline as pl
from facial_signature.config import output_root

_RUN = start_run(__file__)
OUT = output_root() / "supplement"
OUT.mkdir(parents=True, exist_ok=True)


def _ci(a, lo, hi) -> str:
    return f"{a:.3f} ({lo:.2f}-{hi:.2f})"


def main() -> None:
    c = pl.load_cohorts()
    raw = pd.DataFrame(pl.signature_composition(c))
    for _, r in raw.iterrows():
        print(f"  {r.signature:40s} BREATHE n={r.breathe_n} {_ci(r.breathe_auroc, r.breathe_lo, r.breathe_hi)} | "
              f"PSOPT n={r.psopt_n} frozen {_ci(r.psopt_frozen_auroc, r.psopt_frozen_lo, r.psopt_frozen_hi)} "
              f"recal {_ci(r.psopt_recalibrated_auroc, r.psopt_recalibrated_lo, r.psopt_recalibrated_hi)}")
    d = c.dev.dropna(subset=[c.features[2], pl.AU24_ALTERNATIVE])
    rho = stats.spearmanr(d[c.features[2]], d[pl.AU24_ALTERNATIVE])[0]
    print(f"  Spearman(AU05 feature, AU24 feature), BREATHE n={len(d)}: {rho:+.2f}")

    raw.to_csv(OUT / "signature_composition_raw.csv", index=False)
    table = pd.DataFrame({
        "Signature": raw.signature,
        "Features": raw.n_features,
        "BREATHE N": raw.breathe_n,
        "BREATHE AUROC (95% CI)": [_ci(*v) for v in raw[["breathe_auroc", "breathe_lo", "breathe_hi"]].values],
        "BREATHE rho": raw.breathe_rho.map("{:.2f}".format),
        "PSOPT N": raw.psopt_n,
        "PSOPT frozen AUROC (95% CI)": [_ci(*v) for v in raw[["psopt_frozen_auroc", "psopt_frozen_lo", "psopt_frozen_hi"]].values],
        "PSOPT frozen rho": raw.psopt_frozen_rho.map("{:.2f}".format),
        "PSOPT recalibrated AUROC (95% CI)": [_ci(*v) for v in raw[["psopt_recalibrated_auroc", "psopt_recalibrated_lo", "psopt_recalibrated_hi"]].values],
        "PSOPT recalibrated rho": raw.psopt_recalibrated_rho.map("{:.2f}".format),
    })
    out = OUT / "TableS13_signature_composition.csv"
    table.to_csv(out, index=False)
    for p in (out, OUT / "signature_composition_raw.csv"):
        _RUN.note_output(p)
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
