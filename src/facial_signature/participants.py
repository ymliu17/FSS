"""Participant-level analysis tables for the two primary analysis samples.

Each table carries the FSS variants used by the sensitivity analyses (fixed and, optionally,
nested out-of-fold in BREATHE; frozen and recalibrated in PSOPT) together with the demographic
and clinical variables needed for Table 1, the responder-definition analysis and the subgroup
analyses. The frames are participant-level and are kept in memory only: no script writes them
to ``results/``.

Variable coding
---------------
* PSOPT education coded 999 means "unknown" and is set to missing.
* All PSOPT participants have mild cognitive impairment (screening MoCA 18-27, or a clinical
  MCI diagnosis); the trial export carries no per-participant MCI flag, so ``mci`` is set to 1.
* ``race_code`` follows the trial data dictionaries (1 = White).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import core as tc
from .feature_construction import normalize_subject_id as norm
from .paths import ROOT

BREATHE_MASTER = "analysis_outputs/breathe_master_table/breathe_master_table.csv"
PSOPT_EXPORT = "label/PSOPTRCT_DATA_2026-07-14_1049.csv"
PSOPT_GROUPS = "analysis_outputs/E5_external_arm/psopt_group_map.csv"   # written by stage 09b
BREATHE_ARMS = {1: "CCT+RFB", 2: "CCT+IR", 3: "IR"}


def _first(df: pd.DataFrame, key: str, cols: list[str]) -> pd.DataFrame:
    """First non-empty value of each column per participant (exports repeat rows per visit)."""
    return df.groupby(key)[cols].agg(
        lambda s: next((v for v in s if pd.notna(v) and str(v).strip() != ""), np.nan))


def breathe(c, nested: np.ndarray | None = None) -> pd.DataFrame:
    """BREATHE primary analysis sample (N = 87). ``c`` is a :class:`pipeline.Cohorts`."""
    d = c.dev.copy()
    d["sid"] = norm(d["subject_id"].astype(str))
    d["FSS_fixed"] = c.fss(c.dev, *c.dev_scaling())
    mt = pd.read_csv(ROOT / BREATHE_MASTER)
    mt["sid"] = norm(mt["subject_id"].astype(str))
    d = d.merge(mt[["sid", "education_years", "cognitive_status_0HC_1MCI", "randomization_arm"]],
                on="sid", how="left")
    m = pd.read_csv(tc.BREATHE_MERGED, low_memory=False, dtype=str)
    m["sid"] = norm(m["subject_id"].astype(str))
    x = _first(m, "sid", ["moca_total_score", "race_demo", "gender_demo", "age_demo"]).reset_index()
    d = d.merge(x, on="sid", how="left")
    num = lambda s: pd.to_numeric(s, errors="coerce")
    out = pd.DataFrame({
        "sid": d["sid"], "cohort": "BREATHE",
        "age": num(d["age_demo"]).fillna(num(d.get("age"))),
        "female": (num(d["gender_demo"]) == 2).astype(float),
        "education": num(d["education_years"]),
        "moca": num(d["moca_total_score"]),
        "race_code": num(d["race_demo"]),
        "mci": num(d["cognitive_status_0HC_1MCI"]),
        "arm": d["randomization_arm"].map(BREATHE_ARMS),
        "control": d["randomization_arm"] == 3,
        "sessions": num(d["available_session_count"]),
        "ef_pre": num(d["ef_pre"]), "ef_post": num(d["ef_post"]),
        "ef_change": num(d["ef_change"]), "responder": d["ef_responder"].astype(int),
        "FSS_fixed": d["FSS_fixed"],
    })
    for f in c.features:                      # the three signature features, for Table S11B
        out[f] = num(d[f])
    if nested is not None:
        out["FSS_nested"] = nested
    return out


def psopt(c) -> pd.DataFrame:
    """PSOPT primary analysis sample (N = 39), with frozen and recalibrated FSS."""
    te = c.ext.copy()
    te["FSS_frozen"] = c.fss(c.ext, *c.dev_scaling())
    te["FSS_recal"] = c.fss(c.ext, *c.ext_scaling())
    r = pd.read_csv(ROOT / PSOPT_EXPORT, low_memory=False, dtype=str)
    r["subject_id"] = "P" + r["record_id"].astype(str)
    x = _first(r, "subject_id", ["age_demos", "gender", "stnedu_years_demos", "moca_score", "race_demos",
                                 "ethnicity_demos"]).reset_index()
    te = te.merge(x, on="subject_id", how="left")
    lab = pd.read_csv(tc.PSOPT_LABELS)[["subject_id", "ef_pre", "ef_post"]]
    te = te.drop(columns=[k for k in ("ef_pre", "ef_post") if k in te.columns]).merge(lab, on="subject_id", how="left")
    g = pd.read_csv(ROOT / PSOPT_GROUPS)
    te = te.merge(g[["subject_id", "group_name"]], on="subject_id", how="left")
    num = lambda s: pd.to_numeric(s, errors="coerce")
    return pd.DataFrame({
        "sid": te["subject_id"], "cohort": "PSOPT",
        "age": num(te["age_demos"]),
        "female": (num(te["gender"]) == 2).astype(float),
        "education": num(te["stnedu_years_demos"]).replace(999, np.nan),
        "moca": num(te["moca_score"]),
        "race_code": num(te["race_demos"]),
        "hispanic": (num(te["ethnicity_demos"]) == 2).astype(float),
        "mci": 1.0,
        "arm": te["group_name"].map({"PSOPT": "CCT+HMI", "MLA": "MLA"}),
        "control": te["group_name"] == "MLA",
        "sessions": num(te["available_session_count"]),
        "ef_pre": num(te["ef_pre"]), "ef_post": num(te["ef_post"]),
        "ef_change": num(te["ef_change"]), "responder": te["ef_responder"].astype(int),
        "FSS_frozen": te["FSS_frozen"], "FSS_recal": te["FSS_recal"],
    })


# ------------------------------------------------------------------ table formatting
def ci(a, lo, hi, d: int = 2) -> str:
    return "" if pd.isna(a) else f"{a:.{d}f} ({lo:.{d}f} to {hi:.{d}f})"


def pf(p) -> str:
    """P value in journal style: <.001, .004, .04, .37."""
    if pd.isna(p):
        return ""
    return "<.001" if p < .001 else f"{p:.3f}".lstrip("0") if p < .01 else f"{p:.2f}".lstrip("0")
