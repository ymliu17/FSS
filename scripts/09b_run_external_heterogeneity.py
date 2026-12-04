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
from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from pathlib import Path

from facial_signature.core import (SEED, PSOPT_LABELS, load_breathe, load_psopt,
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

    # Frozen BREATHE signature scaling: mu/sd from the BREATHE PRIMARY development sample (N=87),
    # exactly as in the primary external validation.
    b = load_breathe().dropna(subset=list(PRIMARY_TOP3) + ["ef_change", "ef_responder"])
    Xb = b[PRIMARY_TOP3].apply(pd.to_numeric, errors="coerce")
    mu, sd = Xb.mean(axis=0), Xb.std(axis=0).replace(0, 1)

    p = load_psopt()
    p = p.merge(gmap, on="subject_id", how="left")
    lab = pd.read_csv(PSOPT_LABELS)[["subject_id", "ef_pre", "ef_post"]]
    lab["subject_id"] = lab["subject_id"].astype(str)
    p = p.drop(columns=[c for c in ("ef_pre", "ef_post") if c in p.columns]).merge(lab, on="subject_id", how="left")
    # PSOPT primary analysis sample: complete signature + EF outcome (N=39)
    p = p.dropna(subset=list(PRIMARY_TOP3) + ["ef_change", "ef_responder"]).reset_index(drop=True)
    p["FSS"] = facial_signature_score(p, feats=PRIMARY_TOP3, mu=mu, sd=sd,
                                      directions=PRIMARY_DIRECTIONS)
    for c in ("ef_change", "ef_pre", "ef_post"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    d = p.dropna(subset=["FSS", "ef_change", "ef_pre", "ef_post", "group_name"]).reset_index(drop=True)
    n_by = d["group_name"].value_counts().to_dict()
    print(f"[E5] PSOPT primary sample with group: N={len(d)}  {n_by}")

    # standardised betas, as in BREATHE (stage 09)
    z = d.copy()
    for c in ("FSS", "ef_change", "ef_pre", "ef_post"):
        z[c] = (z[c] - z[c].mean()) / z[c].std()
    z["grp"] = pd.Categorical(z["group_name"], categories=["MLA", "PSOPT"])

    def fit_and_write(formula_full, formula_base, fname, label):
        m = smf.ols(formula_full, data=z).fit(cov_type="HC3")
        mb = smf.ols(formula_base, data=z).fit(cov_type="HC3")
        inter = [t for t in m.params.index if "FSS:" in t][0]
        rows = [{"term": term, "beta": m.params[term], "se": m.bse[term], "p": m.pvalues[term],
                 "ci_lo": m.conf_int().loc[term, 0], "ci_hi": m.conf_int().loc[term, 1]} for term in m.params.index]
        rows.append({"term": "FSS_main_effect", "beta": mb.params["FSS"], "se": mb.bse["FSS"], "p": mb.pvalues["FSS"],
                     "ci_lo": mb.conf_int().loc["FSS", 0], "ci_hi": mb.conf_int().loc["FSS", 1]})
        rows.append({"term": "interaction_partial_R2", "beta": m.rsquared - mb.rsquared})
        rows.append({"term": "n", "beta": len(z)})
        pd.DataFrame(rows).to_csv(OUT / fname, index=False)
        print(f"[E5 {label}] FSS main effect beta={mb.params['FSS']:+.3f} p={mb.pvalues['FSS']:.3f} | "
              f"interaction p={m.pvalues[inter]:.3f} (HC3)")
        return m, mb, inter

    # PRIMARY: same baseline-adjusted model as BREATHE
    m, mp, inter = fit_and_write("ef_post ~ ef_pre + FSS * C(grp)", "ef_post ~ ef_pre + FSS + C(grp)",
                                 "e5_arm_interaction.csv", "baseline-adjusted (primary)")
    # SENSITIVITY: unadjusted change-score model (the originally published form)
    fit_and_write("ef_change ~ FSS * C(grp)", "ef_change ~ FSS + C(grp)",
                  "e5_arm_interaction_unadjusted.csv", "unadjusted change score (sensitivity)")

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
