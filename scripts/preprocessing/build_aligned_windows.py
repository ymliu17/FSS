#!/usr/bin/env python3
"""
Step 6 — AID-v2: Window alignment + usable flag (120s windows).

Inputs:
  face_frames_120s.csv   — per-frame face data (one row per frame)
  ecg_hrv_windows_120s.csv — per-120s-window HRV features

Outputs:
  data/processed/BREATHE/windows_aligned_120s.csv
      One row per 120s window (outer join: face-only, ECG-only, or both).
      Contains ECG features + window metadata + has_face/has_ecg flags.
      Face AU/pose features are NOT stored here — load from face_frames_120s.csv
      indexed by (subject_id, session_id, task_idx, window_idx_in_task).

  label/session_labels.csv  (updated in-place)
      Adds: n_windows_face, n_windows_ecg, n_windows_both, usable.
      usable = ≥1 face+ECG window AND fatigue_change AND mot_mean_rt.

Usage:
  python build_aligned_windows.py
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------


import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
ECG_CSV   = ROOT / "data/processed/BREATHE/ecg_hrv_windows_120s.csv"
LABEL_CSV = ROOT / "label/session_labels.csv"

# Per-detector face inputs / outputs. v2 adds affect, gaze, and MediaPipe
# blendshape features on top of the v1 AU + pose set.
FACE_CSV  = {
    "v1": ROOT / "data/processed/BREATHE/face_frames_120s.csv",
    "v2": ROOT / "data/processed/BREATHE/face_frames_120s_v2.csv",
}
OUT_CSV   = {
    "v1": ROOT / "data/processed/BREATHE/windows_aligned_120s.csv",
    "v2": ROOT / "data/processed/BREATHE/windows_aligned_120s_v2.csv",
}

JOIN_KEYS = ["subject_id", "session_id", "task_idx", "window_idx_in_task"]

AU_COLS   = ["AU01","AU02","AU04","AU05","AU06","AU07","AU09","AU10",
             "AU11","AU12","AU14","AU15","AU17","AU20","AU23","AU24",
             "AU25","AU26","AU28","AU43"]
POSE_COLS = ["Pitch","Roll","Yaw"]

# v2-only feature groups (absent from the v1 detector output)
AFFECT_COLS     = ["valence", "arousal"]
GAZE_COLS       = ["gaze_pitch", "gaze_yaw", "gaze_angle"]
BLENDSHAPE_COLS = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft",
    "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft",
    "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
    "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
    "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft",
    "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
    "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]

ECG_FEAT_COLS = [
    "rmssd", "sdnn", "mean_hr", "mean_ibi", "pnn50",
    "hf_power", "lf_power", "lf_hf_ratio",
    "n_rr", "signal_quality",
]


def main(detector: str = "v1") -> None:
    face_csv = FACE_CSV[detector]
    out_csv  = OUT_CSV[detector]

    # Feature columns aggregated to window level (mean + std). v2 layers
    # affect / gaze / blendshape features on top of the shared AU + pose set.
    feat_cols = AU_COLS + POSE_COLS
    if detector == "v2":
        feat_cols = feat_cols + AFFECT_COLS + GAZE_COLS + BLENDSHAPE_COLS

    # ------------------------------------------------------------------
    # Load face frames → aggregate to window-level summary
    # ------------------------------------------------------------------
    print(f"Loading face frames ({detector}) ...")
    face_frames = pd.read_csv(face_csv, low_memory=False)
    face_frames["subject_id"] = face_frames["subject_id"].astype(str)
    face_frames["session_id"] = face_frames["session_id"].astype(str)
    print(f"  {len(face_frames):,} frame rows, {face_frames['subject_id'].nunique()} subjects")

    # AU01 as proxy for detection success (NaN = py-feat failed on that frame;
    # AU/affect/gaze/blendshape columns all co-fail per frame).
    face_frames["au_detected"] = face_frames["AU01"].notna()

    au_agg = {f"{c}_mean": (c, "mean") for c in feat_cols}
    au_agg.update({f"{c}_std":  (c, "std")  for c in feat_cols})

    face_win = (
        face_frames
        .groupby(JOIN_KEYS + ["task_name", "window_idx_in_session",
                               "window_start_sec", "window_end_sec"],
                 sort=False)
        .agg(
            n_frames_in_window=("frame_idx_in_window", "max"),   # 0-indexed max
            n_au_detected=("au_detected", "sum"),
            mask_frame_rate=("mask_detected", "mean"),
            **au_agg,
        )
        .reset_index()
    )
    face_win["n_frames_in_window"] += 1   # convert max-index to count
    face_win["has_face"] = face_win["n_au_detected"] >= 1
    face_win["lower_face_au_unreliable"] = face_win["mask_frame_rate"] > 0.5

    print(f"  {len(face_win):,} face windows  "
          f"(has_face: {face_win['has_face'].sum():,})")

    # ------------------------------------------------------------------
    # Load ECG HRV windows
    # ------------------------------------------------------------------
    print("Loading ECG HRV windows (120s) ...")
    ecg = pd.read_csv(ECG_CSV)
    ecg["subject_id"] = ecg["subject_id"].astype(str)
    ecg["session_id"] = ecg["session_id"].astype(str)
    ecg_valid = ecg[ecg["n_rr"] >= 10].copy()
    print(f"  {len(ecg):,} total ECG windows → {len(ecg_valid):,} valid (n_rr≥10)")

    # ------------------------------------------------------------------
    # Load session labels
    # ------------------------------------------------------------------
    print("Loading session labels ...")
    labels = pd.read_csv(LABEL_CSV)
    labels["subject_id"] = labels["subject_id"].astype(str)
    labels["session_id"] = labels["session_id"].astype(str)
    print(f"  {len(labels):,} sessions")

    # ------------------------------------------------------------------
    # Outer join face windows + ECG windows
    # ------------------------------------------------------------------
    print("\nJoining face + ECG windows ...")

    ecg_join = ecg_valid[JOIN_KEYS + ["task_name", "window_idx_in_session",
                                       "window_start_sec", "window_end_sec"]
                         + ECG_FEAT_COLS].copy()

    merged = face_win.merge(ecg_join, on=JOIN_KEYS, how="outer", suffixes=("_face", "_ecg"))

    # Coalesce metadata columns (prefer face side, fall back to ECG side)
    for col in ["task_name", "window_idx_in_session", "window_start_sec", "window_end_sec"]:
        col_f, col_e = f"{col}_face", f"{col}_ecg"
        if col_f in merged.columns and col_e in merged.columns:
            merged[col] = merged[col_f].combine_first(merged[col_e])
            merged.drop(columns=[col_f, col_e], inplace=True)

    # Build has_face / has_ecg from original sets (robust to join artefacts)
    face_set = set(
        zip(face_win["subject_id"], face_win["session_id"],
            face_win["task_idx"],   face_win["window_idx_in_task"])
    )
    ecg_set = set(
        zip(ecg_valid["subject_id"], ecg_valid["session_id"],
            ecg_valid["task_idx"],   ecg_valid["window_idx_in_task"])
    )
    keys = list(zip(merged["subject_id"], merged["session_id"],
                    merged["task_idx"],   merged["window_idx_in_task"]))
    merged["has_face"] = [k in face_set for k in keys]
    merged["has_ecg"]  = [k in ecg_set  for k in keys]

    # Fill face summary cols with defaults for ECG-only windows
    for col in ["n_frames_in_window", "n_au_detected", "mask_frame_rate"]:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0 if col != "mask_frame_rate" else np.nan)
    if "lower_face_au_unreliable" in merged.columns:
        merged["lower_face_au_unreliable"] = merged["lower_face_au_unreliable"].fillna(False)

    print(f"  Total windows (outer join): {len(merged):,}")
    print(f"  has_face=True : {merged['has_face'].sum():,}")
    print(f"  has_ecg=True  : {merged['has_ecg'].sum():,}")
    print(f"  both          : {(merged['has_face'] & merged['has_ecg']).sum():,}")

    # ------------------------------------------------------------------
    # Attach session labels
    # ------------------------------------------------------------------
    merged = merged.merge(labels, on=["subject_id", "session_id"], how="left")

    # ------------------------------------------------------------------
    # Per-session window counts → update session_labels.csv
    # ------------------------------------------------------------------
    both_mask = merged["has_face"] & merged["has_ecg"]
    sess_counts = merged.groupby(["subject_id", "session_id"]).apply(
        lambda g: pd.Series({
            "n_windows_face": int(g["has_face"].sum()),
            "n_windows_ecg":  int(g["has_ecg"].sum()),
            "n_windows_both": int((g["has_face"] & g["has_ecg"]).sum()),
        }),
        include_groups=False,
    ).reset_index()

    stale = [c for c in ["n_windows_face", "n_windows_ecg", "n_windows_both", "usable"]
             if c in labels.columns]
    labels = labels.drop(columns=stale)
    labels = labels.merge(sess_counts, on=["subject_id", "session_id"], how="left")
    for col in ["n_windows_face", "n_windows_ecg", "n_windows_both"]:
        labels[col] = labels[col].fillna(0).astype(int)

    labels["usable"] = (
        (labels["n_windows_both"] >= 1) &
        labels["fatigue_change"].notna() &
        labels["mot_mean_rt"].notna()
    ).astype(int)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)
    print(f"\nAligned windows → {out_csv}  ({len(merged):,} rows, {len(merged.columns)} cols)")

    # Only the v1 build owns session_labels.csv; v2 reuses the same windows so
    # the usable flag is identical — don't clobber the canonical labels file.
    if detector == "v1":
        labels.to_csv(LABEL_CSV, index=False)
        print(f"Session labels  → {LABEL_CSV}  (updated with usable flag)")
    else:
        print(f"Session labels  → unchanged (v2 reuses v1 usable flag)")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    usable = labels[labels["usable"] == 1]
    print(f"\n=== Usable sessions (face+ECG+fatigue+PSA) ===")
    print(f"  Total sessions  : {len(labels):,}")
    print(f"  Usable sessions : {len(usable):,}  ({len(usable)/len(labels):.1%})")
    print(f"  Unique subjects : {usable['subject_id'].nunique()}")

    fc  = usable["fatigue_change"].dropna()
    fi  = usable["fatigue_increase"].dropna()
    pos = (fi == 1).sum()
    neg = (fi == 0).sum()
    print(f"\n  fatigue_change  : mean={fc.mean():.3f}  std={fc.std():.3f}")
    print(f"  fatigue_increase: pos={int(pos)} ({pos/len(fi):.1%})  "
          f"neg={int(neg)} ({neg/len(fi):.1%})")
    print(f"\n  Avg windows/session (both modalities): "
          f"{usable['n_windows_both'].mean():.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 6 — align 120s face + ECG windows.")
    parser.add_argument("--detector", default="v1", choices=["v1", "v2"],
                        help="Face feature set: v1 (AU+pose) or v2 (+affect/gaze/blendshapes).")
    cli_args = parser.parse_args()
    main(detector=cli_args.detector)
