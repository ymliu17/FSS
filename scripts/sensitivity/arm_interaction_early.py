"""
E5-early -- Early-session robustness of the intervention-arm heterogeneity /
prognostic-vs-predictive analysis, in BOTH cohorts, at the first 25% / 50% of
sessions and full course.

BREATHE: ANCOVA z(ef_post) ~ z(ef_pre) + z(FSS) + C(arm) [+ FSS:C(arm)], HC3;
  FSS main effect (prognostic, SD EF per 1-SD FSS) from the no-interaction model;
  omnibus FSS-by-arm interaction F-test; MCI-only interaction.
PSOPT: frozen early FSS x group (PS/A vs MLA); HC3 interaction + per-arm Spearman.

All per-arm early analyses are severely underpowered; reported as sensitivity.
Output: analysis_outputs/E5_external_arm/e5_early_arm_{breathe,psopt}.csv
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
import statsmodels.formula.api as smf
from facial_signature import core as tc
from facial_signature.paths import legacy
E5 = legacy("E5_external_arm_interaction")
from facial_signature.paths import legacy
_legacy_E1_external_psopt = legacy("E1_external_psopt")
sig_from = _legacy_E1_external_psopt.sig_from
cut = _legacy_E1_external_psopt.cut
merge_breathe = _legacy_E1_external_psopt.merge_breathe
from facial_signature.paths import legacy
_legacy_E4_early_incremental = legacy("E4_early_incremental")
window_frozen_fss = _legacy_E4_early_incremental.window_frozen_fss
from facial_signature.feature_construction import normalize_subject_id

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/E5_external_arm"; OUT.mkdir(parents=True, exist_ok=True)
F = tc.PRIMARY_TOP3
WINDOWS = [("pct25%", "pct", 0.25), ("pct50%", "pct", 0.50), ("full", None, None)]


def breathe_early_fss(bw, kind, param):
    b = tc.load_breathe() if kind is None else merge_breathe(sig_from(cut(bw, kind, param)))
    b = b.drop(columns=[c for c in ["cognitive_status", "randomization"] if c in b.columns])
    b["subject_id"] = normalize_subject_id(b["subject_id"].astype(str))
    b["FSS"] = tc.facial_signature_score(b, feats=F, directions=tc.PRIMARY_DIRECTIONS)
    return b


def main():
    bw, pw = tc._prep_breathe_windows(), tc._prep_psopt_windows()
    g = tc.breathe_groups(); g["subject_id"] = normalize_subject_id(g["subject_id"].astype(str))
    gmap = E5.build_group_map()

    # ---------- BREATHE ----------
    brows = []
    for wname, kind, param in WINDOWS:
        b = breathe_early_fss(bw, kind, param)
        d = b.merge(g[["subject_id", "randomization", "cognitive_status"]], on="subject_id", how="inner")
        d["efpre"] = pd.to_numeric(d["ef_pre"], errors="coerce"); d["efpost"] = pd.to_numeric(d["ef_post"], errors="coerce")
        d = d.dropna(subset=["efpre", "efpost", "randomization", "FSS"]).copy()
        d["arm"] = d["randomization"].astype(int).astype(str); d["cog"] = d["cognitive_status"].astype(int)
        for c in ["FSS", "efpost", "efpre"]:
            d[c + "_z"] = (d[c] - d[c].mean()) / d[c].std()

        def intxn_p(dd):
            full = smf.ols("efpost_z ~ efpre_z + FSS_z + C(arm) + FSS_z:C(arm)", data=dd).fit(cov_type="HC3")
            it = [t for t in full.params.index if "FSS_z:C(arm)" in t]
            return float(full.f_test(" , ".join([f"{t}=0" for t in it])).pvalue) if it else np.nan

        base = smf.ols("efpost_z ~ efpre_z + FSS_z + C(arm)", data=d).fit(cov_type="HC3")
        ci = base.conf_int().loc["FSS_z"].tolist()
        dm = d[d["cog"] != 0]
        brows.append({"window": wname, "n": len(d), "fss_beta_sd": base.params["FSS_z"],
                      "fss_ci_lo": ci[0], "fss_ci_hi": ci[1], "fss_p": base.pvalues["FSS_z"],
                      "omnibus_interaction_p": intxn_p(d), "n_mci": len(dm),
                      "mci_only_interaction_p": intxn_p(dm)})
        print(f"[E5-early BREATHE {wname:6s}] N={len(d)} FSS beta={base.params['FSS_z']:+.2f} "
              f"[{ci[0]:+.2f},{ci[1]:+.2f}] p={base.pvalues['FSS_z']:.4f} | intxn p={brows[-1]['omnibus_interaction_p']:.3f}")
    pd.DataFrame(brows).to_csv(OUT / "e5_early_arm_breathe.csv", index=False)

    # ---------- PSOPT (PS/A vs MLA) ----------
    prows = []
    for wname, kind, param in WINDOWS:
        p = window_frozen_fss(bw, pw, kind, param).merge(gmap, on="subject_id", how="left")
        d = p.dropna(subset=["FSS", "ef_change", "group_name"]).reset_index(drop=True)
        d["grp"] = pd.Categorical(d["group_name"], categories=["MLA", "PSOPT"])
        m = smf.ols("ef_change ~ FSS * grp", data=d).fit(cov_type="HC3")
        ip = float(m.pvalues.get("FSS:grp[T.PSOPT]", np.nan))
        row = {"window": wname, "n": len(d), "interaction_p": ip}
        for gname, sub in d.groupby("group_name"):
            r, pp = stats.spearmanr(sub["FSS"], sub["ef_change"])
            row[f"{gname}_n"] = len(sub); row[f"{gname}_spearman_r"] = r; row[f"{gname}_spearman_p"] = pp
        prows.append(row)
        print(f"[E5-early PSOPT  {wname:6s}] N={len(d)} intxn p={ip:.3f} | "
              f"PSOPT rho={row.get('PSOPT_spearman_r',np.nan):+.2f} MLA rho={row.get('MLA_spearman_r',np.nan):+.2f}")
    pd.DataFrame(prows).to_csv(OUT / "e5_early_arm_psopt.csv", index=False)
    print(f"Outputs -> {OUT}/e5_early_arm_{{breathe,psopt}}.csv")


if __name__ == "__main__":
    main()
