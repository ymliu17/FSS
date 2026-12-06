#!/usr/bin/env python3
"""Stage 9c -- subgroup performance, cognitive status, and participant characteristics.

  Table S11A  FSS discrimination and association within subgroups (sex; age < 75 vs >= 75 y;
              education <= 16 vs > 16 y; cognitive status in BREATHE), with an FSS-by-subgroup
              interaction from OLS of EF change on FSS * subgroup (HC3 standard errors).
              BREATHE: nested and fixed FSS; PSOPT: frozen FSS.
  Table S11B  the FSS and its three features in cognitively unimpaired versus MCI participants
              (BREATHE; all arms and the CCT+RFB arm, the only arm enrolling both groups;
              Mann-Whitney U).
  Table 1     participant characteristics by cohort and cognitive status (Welch t test for
              continuous, Fisher exact for binary, Mann-Whitney U for sessions). EF change is
              standardised within cohort and is not compared across cohorts.

Race is reported in Table 1 only: non-White subgroups are too small for estimates. Runs the nested
LOSO once (about 2 minutes).

Usage
-----
    python scripts/09c_run_subgroups.py --config config/paths.yaml
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import roc_auc_score

from facial_signature.runtime import start_run
from facial_signature import pipeline as pl
from facial_signature import participants as pt
from facial_signature.config import output_root

_RUN = start_run(__file__)
OUT = output_root() / "supplement"
OUT.mkdir(parents=True, exist_ok=True)


def groupings(t, cohort):
    g = {"Sex": np.where(t["female"] == 1, "Female", "Male"),
         "Age": np.where(t["age"] >= 75, ">=75 y", "<75 y"),
         "Education": np.where(t["education"].isna(), None, np.where(t["education"] > 16, ">16 y", "<=16 y"))}
    if cohort == "BREATHE":
        g["Cognitive status"] = np.where(t["mci"] == 1, "MCI", "Cognitively unimpaired")
    return g


def subgroup_rows(t, cohort, scores, main):
    rows = []
    for gname, lab in groupings(t, cohort).items():
        t2 = t.assign(g=lab).dropna(subset=["g"])
        fit = smf.ols(f"ef_change ~ {main} * C(g)", data=t2).fit(cov_type="HC3")
        ip = [p for k, p in fit.pvalues.items() if ":" in k]
        for lev, s in t2.groupby("g"):
            y = s["responder"].to_numpy()
            row = {"Cohort": cohort, "Subgroup": gname, "Level": lev, "N (responders)": f"{len(s)} ({int(y.sum())})"}
            for label, col in scores:
                if 0 < y.sum() < len(y):
                    a = roc_auc_score(y, s[col])
                    lo, hi = pl.bootstrap_auroc_ci(y, s[col].to_numpy())
                    row[f"AUROC, {label} (95% CI)"] = pt.ci(a, lo, hi)
            row["Spearman ρ"] = f"{stats.spearmanr(s[main], s['ef_change'])[0]:+.2f}"
            row["FSS × subgroup P"] = pt.pf(ip[0] if ip else np.nan)
            rows.append(row)
    return rows


def cu_vs_mci(t, features):
    cols = {"FSS (fixed)": "FSS_fixed"} | {f.replace("training_", ""): f for f in features}
    q = lambda x: f"{x.median():.3f} ({x.quantile(.25):.3f}-{x.quantile(.75):.3f})"
    rows = []
    for scope, s in [("All arms", t), ("CCT+RFB arm only (both groups enrolled)", t[t["arm"] == "CCT+RFB"])]:
        for name, col in cols.items():
            a, b = s.loc[s["mci"] == 0, col], s.loc[s["mci"] == 1, col]
            rows.append({"Scope": scope, "Measure": name, "n_CU": len(a), "CU, median (IQR)": q(a),
                         "n_MCI": len(b), "MCI, median (IQR)": q(b), "P": pt.pf(stats.mannwhitneyu(a, b).pvalue)})
    return pd.DataFrame(rows)


def table1(bt, ps):
    groups = {"BREATHE all": bt, "BREATHE CU": bt[bt["mci"] == 0], "BREATHE MCI": bt[bt["mci"] == 1],
              "PSOPT (all MCI)": ps}
    for t in groups.values():
        t["white"] = (t["race_code"] == 1).astype(float)
    cont = lambda x: f"{x.mean():.1f} ± {x.std():.1f}"
    cat = lambda x: f"{int(x.sum())} ({x.mean():.0%})"
    p_cont = lambda a, b: stats.ttest_ind(a.dropna(), b.dropna(), equal_var=False).pvalue
    p_cat = lambda a, b: stats.fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]
    spec = [("N", None, None), ("Age, y, mean ± SD", "age", "c"), ("Female, n (%)", "female", "b"),
            ("Education, y, mean ± SD", "education", "c"), ("MoCA, mean ± SD", "moca", "c"),
            ("White, n (%)", "white", "b"), ("Sessions with usable facial video, median (IQR)", "sessions", "m"),
            ("EF responders (EF change > 0), n (%)", "responder", "b"), ("EF change, mean ± SD", "ef_change", "c")]
    rows = []
    for lab, col, kind in spec:
        row = {"Characteristic": lab}
        for g, t in groups.items():
            if col is None:
                row[g] = str(len(t))
                continue
            x = t[col]
            row[g] = (cont(x) if kind == "c" else cat(x) if kind == "b"
                      else f"{x.median():.0f} ({x.quantile(.25):.0f}-{x.quantile(.75):.0f})")
        if col is not None:
            a, b, cc = groups["BREATHE CU"][col], groups["BREATHE MCI"][col], groups["PSOPT (all MCI)"][col]
            if kind == "b":
                p1, p2 = p_cat(a, b), p_cat(b, cc)
            elif kind == "m":
                p1, p2 = stats.mannwhitneyu(a, b).pvalue, stats.mannwhitneyu(b, cc).pvalue
            else:
                p1 = p_cont(a, b)
                p2 = np.nan if col == "ef_change" else p_cont(b, cc)   # EF is cohort-standardised
            row["P (CU vs MCI, BREATHE)"], row["P (BREATHE MCI vs PSOPT)"] = pt.pf(p1), pt.pf(p2)
        rows.append(row)
    arm = {"Characteristic": "Randomized arm, n"}
    for g, t in groups.items():
        arm[g] = "; ".join(f"{k}: {v}" for k, v in t["arm"].value_counts().items())
    rows.append(arm)
    return pd.DataFrame(rows)


def main() -> None:
    c = pl.load_cohorts()
    _row, nested = pl.nested_loso_fss(c)
    bt = pt.breathe(c, nested)
    ps = pt.psopt(c)
    s11a = pd.DataFrame(subgroup_rows(bt, "BREATHE", [("nested", "FSS_nested"), ("fixed", "FSS_fixed")], "FSS_fixed")
                        + subgroup_rows(ps, "PSOPT", [("frozen", "FSS_frozen")], "FSS_frozen"))
    s11a.to_csv(OUT / "TableS11A_subgroups.csv", index=False)
    cu_vs_mci(bt, c.features).to_csv(OUT / "TableS11B_CU_vs_MCI.csv", index=False)
    t1 = table1(bt, ps)
    t1.to_csv(OUT / "Table1_participant_characteristics.csv", index=False)
    print(t1.to_string(index=False))
    for name in ("TableS11A_subgroups", "TableS11B_CU_vs_MCI", "Table1_participant_characteristics"):
        _RUN.note_output(OUT / f"{name}.csv")
        print(f"  -> {OUT / name}.csv")


if __name__ == "__main__":
    main()
