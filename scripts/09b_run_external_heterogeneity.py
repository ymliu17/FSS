"""
E5 — External replication of the prognostic-vs-predictive question in PSOPT.

BREATHE (C1) established the Facial Signature Score (FSS) as PROGNOSTIC for EF
improvement with NO score-by-arm interaction (not a treatment-selection marker).
The updated PSOPT export (PSOPTRCT_DATA_2026-07-14) carries the randomization
variable `group` (1=PSOPT training, 2=MLA training; both are active training
arms), recorded once per subject at the first intervention session. This lets us
ask the SAME question in the independent cohort:

    does the frozen facial signature predict EF change DIFFERENTLY depending on
    which training arm the participant received?  (signature x group interaction)

Rules kept identical to the audit:
  * frozen BREATHE signature (PRIMARY_TOP3 / PRIMARY_DIRECTIONS); PSOPT is never
    used for feature selection, tuning, or thresholding.
  * group is used ONLY for stratification / the interaction term.
  * N is small (arms ~21/19) -> reported as EXPLORATORY external replication;
    the confirmatory arm test remains the randomized BREATHE analysis.

Outputs: analysis_outputs/E5_external_arm/
  - psopt_group_map.csv         (subject_id, group_code, group_name)
  - e5_arm_interaction.csv      (OLS ef_change ~ FSS * group, HC3)
  - e5_stratified.csv           (per-arm FSS->ef_change association)
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from pathlib import Path

from facial_signature.core import (ROOT, SEED, load_breathe, load_psopt,
                         facial_signature_score, PRIMARY_TOP3, PRIMARY_DIRECTIONS)

OUT = ROOT / "analysis_outputs/E5_external_arm"
OUT.mkdir(parents=True, exist_ok=True)
NEW_PSOPT = ROOT / "label/PSOPTRCT_DATA_2026-07-14_1049.csv"


def build_group_map():
    d = pd.read_csv(NEW_PSOPT, low_memory=False, dtype=str)
    idc = "record_id" if "record_id" in d.columns else d.columns[0]
    g = d[d["group"].notna()][[idc, "group"]].copy()
    g["subject_id"] = "P" + g[idc].astype(str)
    g["group_code"] = g["group"].astype(int)
    g["group_name"] = g["group_code"].map({1: "PSOPT", 2: "MLA"})
    g = g[["subject_id", "group_code", "group_name"]].drop_duplicates("subject_id")
    g.to_csv(OUT / "psopt_group_map.csv", index=False)
    return g


def main():
    gmap = build_group_map()

    # frozen BREATHE signature scaling (deployment): mu/sd from BREATHE
    b = load_breathe()
    Xb = b[PRIMARY_TOP3].apply(pd.to_numeric, errors="coerce")
    mu, sd = Xb.mean(axis=0), Xb.std(axis=0).replace(0, 1)

    p = load_psopt()
    p = p.merge(gmap, on="subject_id", how="left")
    p["FSS"] = facial_signature_score(p, feats=PRIMARY_TOP3, mu=mu, sd=sd,
                                      directions=PRIMARY_DIRECTIONS)
    p["ef_change"] = pd.to_numeric(p["ef_change"], errors="coerce")
    d = p.dropna(subset=["FSS", "ef_change", "group_name"]).reset_index(drop=True)

    n_by = d["group_name"].value_counts().to_dict()
    print(f"[E5] usable_strict PSOPT with group + ef_change: N={len(d)}  {n_by}")

    # ---- interaction model: ef_change ~ FSS * group (HC3 robust SE)
    d["grp"] = pd.Categorical(d["group_name"], categories=["MLA", "PSOPT"])
    m = smf.ols("ef_change ~ FSS * C(grp)", data=d).fit(cov_type="HC3")
    inter = [t for t in m.params.index if "FSS:" in t][0]
    rows = []
    for term in m.params.index:
        rows.append({"term": term, "beta": m.params[term], "se": m.bse[term],
                     "p": m.pvalues[term],
                     "ci_lo": m.conf_int().loc[term, 0],
                     "ci_hi": m.conf_int().loc[term, 1]})
    pd.DataFrame(rows).to_csv(OUT / "e5_arm_interaction.csv", index=False)
    print(f"[E5] interaction term '{inter}': beta={m.params[inter]:+.3f} "
          f"p={m.pvalues[inter]:.3f}  (HC3)")

    # main effect of FSS pooled (prognostic, controlling group)
    mp = smf.ols("ef_change ~ FSS + C(grp)", data=d).fit(cov_type="HC3")
    print(f"[E5] pooled FSS main effect (adj group): beta={mp.params['FSS']:+.3f} "
          f"p={mp.pvalues['FSS']:.3f}")

    # ---- per-arm stratified association
    srows = []
    for name, sub in d.groupby("group_name"):
        pr, pp = stats.pearsonr(sub["FSS"], sub["ef_change"])
        sr, sp = stats.spearmanr(sub["FSS"], sub["ef_change"])
        srows.append({"group": name, "n": len(sub),
                      "pearson_r": pr, "pearson_p": pp,
                      "spearman_r": sr, "spearman_p": sp,
                      "responder_rate": pd.to_numeric(
                          sub["ef_change"], errors="coerce").gt(0).mean()})
        print(f"[E5] {name} (n={len(sub)}): FSS->ef_change Pearson r={pr:+.3f} "
              f"p={pp:.3f}, Spearman={sr:+.3f} p={sp:.3f}")
    pd.DataFrame(srows).to_csv(OUT / "e5_stratified.csv", index=False)

    # ---- verdict line
    verdict = ("no significant signature x arm interaction"
               if m.pvalues[inter] >= 0.05 else
               "significant signature x arm interaction")
    print(f"\n[E5] VERDICT: {verdict} (p={m.pvalues[inter]:.3f}); "
          f"pooled FSS prognostic beta={mp.params['FSS']:+.3f} "
          f"(p={mp.pvalues['FSS']:.3f}). "
          f"Consistent with BREATHE: prognostic, not treatment-selective."
          if m.pvalues[inter] >= 0.05 else
          f"\n[E5] VERDICT: {verdict} (p={m.pvalues[inter]:.3f}) — diverges from BREATHE; inspect.")


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
