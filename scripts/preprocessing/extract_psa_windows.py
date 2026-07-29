#!/usr/bin/env python3
"""
Extract window-level PSA (behavioral) features from BREATHE .mat files.

Each trial's "Trial Start Time" is in seconds relative to task start.
Trials are assigned to 60s non-overlapping windows:
  window_idx_in_task = int(trial_start_time // WINDOW_SEC)

Output CSV columns join directly onto windows_aligned.csv via:
  ["subject_id", "session_id", "task_name", "window_idx_in_task"]

Usage:
  python extract_psa_windows.py
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------


import csv
import glob
import math
import os
import re

import numpy as np
from src_ECG_process_OLD.extract_breathe import load_mat_cell_table
from scipy.stats import exponnorm

PSA_ROOT   = "data/BREATHE_PSA"
OUTPUT_CSV = "data/processed/BREATHE/psa_rt_windows.csv"
WINDOW_SEC = 60.0
MIN_TRIALS = 3   # discard windows with fewer trials

TASK_ORDER = {
    "mot":    ("MOT",    1),
    "rsvp":   ("RSVP",   2),
    "search": ("Search", 3),
    "sweep":  ("Sweeps", 4),
    "sweeps": ("Sweeps", 4),
    "ufov":   ("UFOV",   5),
}

# Detect task type from column names — used to reroute misplaced files
def detect_task_from_cols(cols):
    joined = " ".join(str(c).lower() for c in cols)
    if "number of targets" in joined or "probed" in joined:
        return "mot"
    if "periphery" in joined or "center" in joined:
        return "ufov"
    if "number of items" in joined or "target present" in joined:
        return "search"
    if "target direction" in joined or "direction" in joined:
        return "sweeps"
    if "target index" in joined:
        return "rsvp"
    return None

FIELDNAMES = [
    "subject_id", "session_id", "task_name", "task_idx",
    "window_idx_in_task",
    # MOT / RSVP / Search / Sweeps
    "mean_rt", "std_rt", "iivrt_cv", "iivrt_mu", "iivrt_sigma", "iivrt_tau",
    "accuracy", "n_trials",
    # UFOV center
    "ufov_center_mean_rt", "ufov_center_accuracy", "ufov_center_n_trials",
    # UFOV periphery
    "ufov_periphery_mean_rt", "ufov_periphery_accuracy", "ufov_periphery_n_trials",
]


def normalize_subject(path):
    subject_dir = os.path.basename(os.path.dirname(os.path.dirname(path)))
    base = subject_dir.split("(")[0].strip().lower()
    return base if base.startswith("s") else "s" + base.lstrip("s")


def get_session(path):
    fname = os.path.basename(path)
    parts = fname.split("_")
    session = parts[1].replace("Session", "")
    return "6" if session == "65" else session


def find_col(names, candidates):
    lower = [str(n).lower() for n in names]
    for cand in candidates:
        needle = cand.lower()
        for i, n in enumerate(lower):
            if needle in n:
                return i
    return None


def coerce_float(v):
    if isinstance(v, list):
        return float(v[0]) if v else float("nan")
    return float(v)


def coerce_bool(v):
    if isinstance(v, str):
        return v.strip().lower() in {"1", "true", "t", "yes", "y"}
    return bool(v)


def mean(vals):
    return sum(vals) / len(vals) if vals else float("nan")


def std_pop(vals):
    if len(vals) <= 1:
        return float("nan")
    mu = mean(vals)
    return math.sqrt(sum((x - mu) ** 2 for x in vals) / len(vals))


def rt_clean(rts, corrects):
    """Correct trials, drop <200ms, trim ±3SD."""
    cleaned = [rt for rt, ok in zip(rts, corrects) if ok and rt >= 0.2]
    if len(cleaned) < 2:
        return cleaned
    mu, s = mean(cleaned), std_pop(cleaned)
    if s > 0:
        cleaned = [rt for rt in cleaned if abs(rt - mu) <= 3 * s]
    return cleaned


def fit_exgaussian(rts):
    """Fit ex-Gaussian via MLE; return (mu, sigma, tau) or NaNs on failure."""
    arr = np.array(rts, dtype=float)
    if len(arr) < 10:
        return float("nan"), float("nan"), float("nan")
    try:
        K, loc, scale = exponnorm.fit(arr)
        tau = K * scale
        mu  = loc
        sigma = scale
        if tau > 0 and sigma > 0:
            return mu, sigma, tau
    except Exception:
        pass
    return float("nan"), float("nan"), float("nan")


def aggregate_windows(trials_by_window):
    """
    trials_by_window: {window_idx: {"correct": [...], "rt": [...]}}
    Returns list of dicts with mean_rt, std_rt, iivrt_cv/mu/sigma/tau,
    accuracy, n_trials per window.
    """
    rows = []
    for widx in sorted(trials_by_window):
        d = trials_by_window[widx]
        corrects = [coerce_bool(c) for c in d["correct"]]
        rts_raw  = [coerce_float(r) for r in d["rt"]]
        n_total  = len(corrects)
        accuracy = sum(corrects) / n_total if n_total else float("nan")
        cleaned  = rt_clean(rts_raw, corrects)
        i_mean   = mean(cleaned)
        i_sd     = std_pop(cleaned)
        cv       = i_sd / i_mean if (cleaned and not math.isnan(i_mean) and i_mean > 0) \
                   else float("nan")
        mu, sigma, tau = fit_exgaussian(cleaned)
        rows.append({
            "window_idx_in_task": widx,
            "mean_rt":     i_mean,
            "std_rt":      i_sd,
            "iivrt_cv":    cv,
            "iivrt_mu":    mu,
            "iivrt_sigma": sigma,
            "iivrt_tau":   tau,
            "accuracy":    accuracy,
            "n_trials":    n_total,
        })
    return rows


def process_standard_task(table, task_name, task_idx, subject_id, session_id):
    cols = table[0]
    rows = table[1:]
    rt_idx     = find_col(cols, ["Reaction Time", "RT"])
    corr_idx   = find_col(cols, ["Correct (y/n)", "correct  (y/n)", "Correct"])
    onset_idx  = find_col(cols, ["Trial Start Time"])

    if any(i is None for i in [rt_idx, corr_idx, onset_idx]):
        print(f"  Warning: missing columns in {subject_id} ses{session_id} {task_name}: cols={cols}")
        return []

    by_window = {}
    for row in rows:
        onset = coerce_float(row[onset_idx])
        if not math.isfinite(onset):
            continue
        widx = int(onset // WINDOW_SEC)
        by_window.setdefault(widx, {"correct": [], "rt": []})
        by_window[widx]["correct"].append(row[corr_idx])
        by_window[widx]["rt"].append(row[rt_idx])

    results = []
    for wrow in aggregate_windows(by_window):
        if wrow["n_trials"] < MIN_TRIALS:
            continue
        results.append({
            "subject_id": subject_id, "session_id": session_id,
            "task_name": task_name, "task_idx": task_idx,
            **wrow,
            "ufov_center_mean_rt":      float("nan"),
            "ufov_center_accuracy":     float("nan"),
            "ufov_center_n_trials":     float("nan"),
            "ufov_periphery_mean_rt":   float("nan"),
            "ufov_periphery_accuracy":  float("nan"),
            "ufov_periphery_n_trials":  float("nan"),
        })
    return results


def process_ufov(table, subject_id, session_id):
    cols = table[0]
    rows = table[1:]
    onset_idx = find_col(cols, ["Trial Start Time"])

    sub_tasks = {
        "center":    (find_col(cols, ["correct center"]), find_col(cols, ["RT center"])),
        "periphery": (find_col(cols, ["correct periphery"]), find_col(cols, ["RT periphery"])),
    }

    if onset_idx is None:
        print(f"  Warning: no onset column for UFOV {subject_id} ses{session_id}")
        return []

    by_window = {"center": {}, "periphery": {}}
    for row in rows:
        onset = coerce_float(row[onset_idx])
        if not math.isfinite(onset):
            continue
        widx = int(onset // WINDOW_SEC)
        for sub, (cidx, ridx) in sub_tasks.items():
            if cidx is None or ridx is None:
                continue
            by_window[sub].setdefault(widx, {"correct": [], "rt": []})
            by_window[sub][widx]["correct"].append(row[cidx])
            by_window[sub][widx]["rt"].append(row[ridx])

    # Merge center + periphery into one row per window
    all_widxs = set(by_window["center"]) | set(by_window["periphery"])
    results = []
    for widx in sorted(all_widxs):
        row_out = {
            "subject_id": subject_id, "session_id": session_id,
            "task_name": "UFOV", "task_idx": 5,
            "window_idx_in_task": widx,
            # placeholders filled below from center+periphery
            "mean_rt": float("nan"), "std_rt": float("nan"),
            "accuracy": float("nan"), "n_trials": float("nan"),
        }
        sub_rts, sub_ns = [], []
        for sub in ["center", "periphery"]:
            d = by_window[sub].get(widx, {"correct": [], "rt": []})
            corrects = [coerce_bool(c) for c in d["correct"]]
            rts_raw  = [coerce_float(r) for r in d["rt"]]
            n = len(corrects)
            acc = sum(corrects) / n if n else float("nan")
            cleaned = rt_clean(rts_raw, corrects)
            m_rt = mean(cleaned)
            row_out[f"ufov_{sub}_mean_rt"]  = m_rt
            row_out[f"ufov_{sub}_accuracy"] = acc
            row_out[f"ufov_{sub}_n_trials"] = n
            if not math.isnan(m_rt):
                sub_rts.append(m_rt)
            sub_ns.append(n)

        # Composite mean_rt = average of center and periphery mean RT
        row_out["mean_rt"]  = mean(sub_rts) if sub_rts else float("nan")
        row_out["accuracy"] = float("nan")   # not meaningful to average
        row_out["n_trials"] = sum(sub_ns)

        # Require min trials in at least one sub-task
        nc = row_out["ufov_center_n_trials"]
        np_ = row_out["ufov_periphery_n_trials"]
        if (not math.isnan(nc) and nc >= MIN_TRIALS) or (not math.isnan(np_) and np_ >= MIN_TRIALS):
            results.append(row_out)

    return results


def main():
    # Collect ALL .mat files, including any in the participant folder root
    mat_files = glob.glob(os.path.join(PSA_ROOT, "**/*.mat"), recursive=True)
    print(f"Found {len(mat_files)} .mat files")

    # Group by (subject_id, session_id, detected_task) using column-based detection
    # — this correctly reroutes misplaced files (e.g. RSVP file in MOT folder)
    groups = {}
    skipped = []
    for path in mat_files:
        try:
            subject_id = normalize_subject(path)
            session_id = get_session(path)
            task_folder = os.path.basename(os.path.dirname(path)).lower()

            # Load just the header to detect task type
            table = load_mat_cell_table(path)
            detected = detect_task_from_cols(table[0])
            if detected is None:
                skipped.append((path, "unknown columns", table[0]))
                continue

            # Flag if folder name disagrees with column-detected task
            folder_task = task_folder if task_folder in TASK_ORDER else None
            if folder_task and folder_task not in (detected, detected.rstrip("s")):
                print(f"  Rerouted: {os.path.relpath(path, PSA_ROOT)}"
                      f"  folder={task_folder} → detected={detected}")

            groups.setdefault((subject_id, session_id, detected), []).append((path, table))
        except Exception as e:
            print(f"  Load error {path}: {e}")

    print(f"Groups (subject×session×task): {len(groups)}")
    if skipped:
        print(f"Skipped (unknown columns): {len(skipped)}")
        for p, reason, cols in skipped:
            print(f"  {os.path.relpath(p, PSA_ROOT)}: {cols}")

    all_rows = []
    for (subject_id, session_id, task_key), file_tables in sorted(groups.items()):
        task_name, task_idx = TASK_ORDER[task_key]

        # Pool tables of the SAME detected task (safe — identical column structure)
        pooled_table = None
        for path, table in sorted(file_tables, key=lambda x: x[0]):
            try:
                if pooled_table is None:
                    pooled_table = [table[0], *table[1:]]
                else:
                    pooled_table.extend(table[1:])
            except Exception as e:
                print(f"  Pool error {path}: {e}")

        if pooled_table is None or len(pooled_table) < 2:
            continue

        try:
            if task_key == "ufov":
                rows = process_ufov(pooled_table, subject_id, session_id)
            else:
                rows = process_standard_task(
                    pooled_table, task_name, task_idx, subject_id, session_id
                )
            all_rows.extend(rows)
        except Exception as e:
            print(f"  Process error {subject_id} ses{session_id} {task_name}: {e}")

    # Sort
    all_rows.sort(key=lambda r: (
        r["subject_id"], int(r["session_id"]),
        r["task_idx"], r["window_idx_in_task"]
    ))

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nSaved {len(all_rows)} window rows → {OUTPUT_CSV}")

    # Summary
    import collections
    task_counts = collections.Counter(r["task_name"] for r in all_rows)
    print("Windows per task:")
    for t, n in sorted(task_counts.items()):
        print(f"  {t}: {n}")

    # Join check with windows_aligned
    try:
        import pandas as pd
        win = pd.read_csv("data/processed/BREATHE/windows_aligned.csv",
                          usecols=["subject_id", "session_id", "task_name", "window_idx_in_task",
                                   "has_face", "has_ecg"])
        win["session_id"] = win["session_id"].astype(str)
        psa = pd.read_csv(OUTPUT_CSV, dtype={"session_id": str})
        merged = win.merge(psa, on=["subject_id", "session_id", "task_name", "window_idx_in_task"],
                           how="inner")
        both = merged[merged["has_face"] & merged["has_ecg"]]
        print(f"\nJoin with windows_aligned: {len(merged)} matches")
        print(f"  With face+ECG: {len(both)} windows")
        print(f"  Subjects: {both['subject_id'].nunique()}")
    except Exception as e:
        print(f"Join check failed: {e}")


if __name__ == "__main__":
    main()
