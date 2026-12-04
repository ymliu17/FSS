#!/usr/bin/env python3
"""
PSOPT COMPLETE signature build — replicates BREATHE's exact recipe:
  session-level (12 stats per window-feature wf, via session_feature_row logic):
    session_mean, session_median, session_sd, session_min, session_max,
    session_range, session_iqr, within_session_slope,
    early_mean, late_mean, early_late_change, valid_window_count
  subject-level (8 stats per session-level column, via aggregate_subject logic):
    training_mean, training_median, training_sd, training_slope,
    early_training_mean, late_training_mean, early_late_training_change, session_count

Total: 46 window-features (20 AU x mean/std + 3 pose x mean/std) x 12 x 8 = 4416 cols.

Window ordering ("window_order" in BREATHE = window_idx_in_session) is
reconstructed as a rank surrogate: sort by (task_idx, window_idx_in_task)
within (subject,session) and assign 0..n-1. This preserves the ORDER BREATHE
uses for thirds/slope without needing the raw video re-processed.

Usage: python build_psopt_signatures_v3_full.py v1   (or v2)
Reuses cached data/processed/PSOPT/psopt_windows_v1.csv if present (v1 only);
builds window-level from raw frames otherwise.
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------


import sys
from pathlib import Path
import numpy as np
import pandas as pd

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
DET = sys.argv[1] if len(sys.argv) > 1 else "v1"
RAW = ROOT / ("data/processed/PSOPT/face_frames_120s.csv" if DET == "v1"
              else "data/processed/PSOPT/face_frames_120s_v2.csv")
WIN_CACHE = ROOT / f"data/processed/PSOPT/psopt_windows_{DET}.csv"
OUT = ROOT / f"data/processed/PSOPT/psopt_subject_signatures_{DET}_v3full.csv"
AU = ["AU01","AU02","AU04","AU05","AU06","AU07","AU09","AU10","AU11","AU12",
      "AU14","AU15","AU17","AU20","AU23","AU24","AU25","AU26","AU28","AU43"]
POSE = ["Pitch","Roll","Yaw"]
FEAT = AU + POSE
KEYS = ["subject_id","session_id","task_idx","window_idx_in_task"]
CHUNK = 3_000_000


def slope(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2 or np.nanstd(x[ok]) == 0:
        return np.nan
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def iqr(s):
    return float(s.quantile(0.75) - s.quantile(0.25))


def build_windows() -> pd.DataFrame:
    if WIN_CACHE.exists():
        print(f"Reusing cached window-level file: {WIN_CACHE}")
        return pd.read_csv(WIN_CACHE, low_memory=False)
    agg = None
    n = 0
    for chunk in pd.read_csv(RAW, usecols=KEYS + FEAT, chunksize=CHUNK, low_memory=False):
        n += len(chunk)
        chunk = chunk.dropna(subset=["AU01"])
        sq = chunk[FEAT].pow(2).add_suffix("_sq")
        chunk = pd.concat([chunk[KEYS + FEAT], sq], axis=1)
        g = chunk.groupby(KEYS)
        part = pd.concat([g[FEAT].sum(min_count=1),
                          g[[f"{f}_sq" for f in FEAT]].sum(min_count=1),
                          g[FEAT].count().add_suffix("_cnt")], axis=1)
        agg = part if agg is None else agg.add(part, fill_value=0.0)
        print(f"  ...{n:,} rows, {len(agg):,} windows", flush=True)
    win = pd.DataFrame(index=agg.index)
    for f in FEAT:
        c = agg[f"{f}_cnt"]; s = agg[f]; sq = agg[f"{f}_sq"]
        win[f"{f}_mean"] = s / c
        win[f"{f}_std"] = np.sqrt(((sq - s.pow(2) / c) / (c - 1)).clip(lower=0))
    win = win.reset_index()
    win.to_csv(WIN_CACHE, index=False)
    return win


def session_stats(g: pd.DataFrame, wf: list[str]) -> dict:
    row = {"subject_id": g["subject_id"].iloc[0], "session_number": g["session_number"].iloc[0]}
    order = g["window_order"].to_numpy(dtype=float)
    rank = pd.Series(order).rank(method="first")
    thirds = pd.qcut(rank, q=3, labels=False, duplicates="drop") if len(g) >= 3 else pd.Series(1, index=g.index)
    thirds = thirds.to_numpy()
    for col in wf:
        s = pd.to_numeric(g[col], errors="coerce")
        early = s[thirds == 0]; late = s[thirds == np.nanmax(thirds)]
        row[f"session_mean_{col}"] = s.mean()
        row[f"session_sd_{col}"] = s.std()
        row[f"session_median_{col}"] = s.median()
        row[f"session_iqr_{col}"] = iqr(s)
        row[f"session_min_{col}"] = s.min()
        row[f"session_max_{col}"] = s.max()
        row[f"session_range_{col}"] = s.max() - s.min()
        row[f"within_session_slope_{col}"] = slope(order, s)
        row[f"early_mean_{col}"] = early.mean()
        row[f"late_mean_{col}"] = late.mean()
        row[f"early_late_change_{col}"] = late.mean() - early.mean()
        row[f"valid_window_count_{col}"] = s.notna().sum()
    return row


def subject_stats(g: pd.DataFrame, cols: list[str]) -> dict:
    row = {"subject_id": g["subject_id"].iloc[0], "available_session_count": g["session_number"].nunique()}
    sess = pd.to_numeric(g["session_number"], errors="coerce")
    for col in cols:
        s = pd.to_numeric(g[col], errors="coerce")
        early = s[sess <= sess.min() + 1] if sess.notna().any() else s.iloc[0:0]
        late = s[sess >= sess.max() - 2] if sess.notna().any() else s.iloc[0:0]
        row[f"training_mean_{col}"] = s.mean()
        row[f"training_sd_{col}"] = s.std()
        row[f"training_median_{col}"] = s.median()
        row[f"training_slope_{col}"] = slope(sess, s)
        row[f"early_training_mean_{col}"] = early.mean()
        row[f"late_training_mean_{col}"] = late.mean()
        row[f"early_late_training_change_{col}"] = late.mean() - early.mean()
        row[f"session_count_{col}"] = s.notna().sum()
    return row


def main() -> None:
    win = build_windows()
    wf = [f"{f}_{s}" for f in FEAT for s in ("mean", "std")]
    win["session_number"] = pd.to_numeric(win["session_id"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    win = win.sort_values(["subject_id", "session_number", "task_idx", "window_idx_in_task"]).reset_index(drop=True)
    # rank surrogate for window_order (BREATHE's window_idx_in_session)
    win["window_order"] = win.groupby(["subject_id", "session_number"]).cumcount()
    print(f"windows: {len(win):,}  subjects: {win['subject_id'].nunique()}  wf(window-features): {len(wf)}")

    print("Building session-level (12 stats x wf) ...")
    sess_rows = [session_stats(g, wf) for _, g in win.groupby(["subject_id", "session_number"])]
    sess = pd.DataFrame(sess_rows)
    session_cols = [c for c in sess.columns if c not in ("subject_id", "session_number")]
    print(f"  session-level table: {len(sess)} rows, {len(session_cols)} feature cols")

    print("Building subject-level (8 stats x session-col) ...")
    subj_rows = [subject_stats(g, session_cols) for _, g in sess.groupby("subject_id")]
    subj = pd.DataFrame(subj_rows)
    subj.to_csv(OUT, index=False)
    print(f"FULL signatures -> {OUT}  ({len(subj)} subjects, {subj.shape[1]-1} cols)")


if __name__ == "__main__":
    main()
