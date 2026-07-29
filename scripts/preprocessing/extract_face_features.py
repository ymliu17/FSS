#!/usr/bin/env python3
"""
Step 4 — AID-v2: Extract per-frame face features (AU + head pose) using py-feat.

For each subject × session × task × 120s window:
  - Use ALL valid face crop frames in the window (no subsampling)
  - Run py-feat Detector on face crops (GPU, batch_size=32, output_size=400)
  - Output one row per frame: raw AU intensities + head pose (no mean/std aggregation)

Task order (fixed across all subjects/sessions):
    task1=MOT  task2=RSVP  task3=Search  task4=Sweeps  task5=UFOV

Output:
  <output_dir>/face_frames_120s.csv   — one row per frame
    columns: subject_id, session_id, task_name, task_idx,
             window_idx_in_task, window_idx_in_session,
             window_start_sec, window_end_sec, n_frames_in_window,
             frame_idx_in_window, frame_time_sec, mask_detected,
             AU01..AU43, Pitch, Roll, Yaw

Usage:
  python extract_face_features.py \\
      --crops_csv    data/processed/BREATHE/face_crops_index.csv \\
      --metadata_csv data/processed/BREATHE/video_metadata.csv \\
      --output_dir   data/processed/BREATHE \\
      [--window_sec  120] \\
      [--batch_size  32] \\
      [--device      cuda]
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------


import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TASK_ORDER = [
    ("MOT",    1),
    ("RSVP",   2),
    ("Search", 3),
    ("Sweeps", 4),
    ("UFOV",   5),
]

TASK_TS_KEYS = {
    i: (f"task{i}_start_sec", f"task{i}_end_sec") for i in range(1, 6)
}

AU_COLS   = [
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10",
    "AU11", "AU12", "AU14", "AU15", "AU17", "AU20", "AU23", "AU24",
    "AU25", "AU26", "AU28", "AU43",
]
POSE_COLS = ["Pitch", "Roll", "Yaw"]
FEAT_COLS = AU_COLS + POSE_COLS   # 23 raw features per frame (v1 default)

ARKIT_BLENDSHAPE_COLS = [
    "_neutral",
    "browDownLeft", "browDownRight", "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
    "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker",
    "mouthRight", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
]
V2_FEAT_COLS = (
    AU_COLS + POSE_COLS
    + ["valence", "arousal", "gaze_pitch", "gaze_yaw", "gaze_angle"]
    + ARKIT_BLENDSHAPE_COLS
)  # 80 features per frame (v2)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(output_dir / "extract_face_features.log", mode="w"),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)
    for lib in ("feat", "PIL", "feat.detector", "feat.transforms",
                "feat.utils", "feat.utils.image_operations"):
        logging.getLogger(lib).setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# Window frame collector
# ---------------------------------------------------------------------------

def collect_window_frames(
    crops_df: pd.DataFrame,
    task_ts: dict,
    subject_id: str,
    session_id: str,
    window_sec: float,
) -> list[dict]:
    """
    For each task × window, collect ALL valid face crop frames (no subsampling).
    Returns a flat list of frame-level dicts, each carrying window metadata.
    """
    entries: list[dict] = []
    session_window_idx = 0

    for task_name, task_idx in TASK_ORDER:
        start_key, end_key = TASK_TS_KEYS[task_idx]
        task_start = task_ts.get(start_key)
        task_end   = task_ts.get(end_key)
        if task_start is None or task_end is None:
            continue
        if task_end <= task_start:
            continue

        in_task = (
            crops_df["timestamp_sec"].between(task_start, task_end, inclusive="left")
            & crops_df["crop_success"].eq(True)
        )
        task_frames = crops_df[in_task].sort_values("timestamp_sec")

        n_windows = max(1, int((task_end - task_start) // window_sec))
        for w in range(n_windows):
            win_start = task_start + w * window_sec
            win_end   = win_start + window_sec

            in_win = task_frames["timestamp_sec"].between(
                win_start, win_end, inclusive="left"
            )
            win_frames = task_frames[in_win]
            n_in_win   = len(win_frames)

            for frame_idx, (_, row) in enumerate(win_frames.iterrows()):
                entries.append({
                    "subject_id":            subject_id,
                    "session_id":            session_id,
                    "task_name":             task_name,
                    "task_idx":              task_idx,
                    "window_idx_in_task":    w,
                    "window_idx_in_session": session_window_idx,
                    "window_start_sec":      round(win_start, 2),
                    "window_end_sec":        round(win_end,   2),
                    "n_frames_in_window":    n_in_win,
                    "frame_idx_in_window":   frame_idx,
                    "frame_time_sec":        round(row["timestamp_sec"] - win_start, 2),
                    "frame_path":            row["face_crop_path"],
                    "mask_detected":         bool(row["mask_detected"]),
                })

            session_window_idx += 1

    return entries


# ---------------------------------------------------------------------------
# py-feat inference
# ---------------------------------------------------------------------------

def run_pyfeat(detector, frame_paths: list[str], batch_size: int, output_size: int) -> pd.DataFrame | None:
    """Run py-feat on a list of face crop paths. Returns result DataFrame or None."""
    try:
        result = detector.detect(
            frame_paths,
            data_type="image",
            batch_size=batch_size,
            output_size=output_size,
            num_workers=0,
        )
        return result
    except Exception as exc:
        logging.warning(f"py-feat detection failed: {exc}")
        return None


def filter_pyfeat_cols(result: pd.DataFrame | None, keep_cols: list[str]) -> pd.DataFrame | None:
    """Keep only the specified feature columns in a py-feat result DataFrame."""
    if result is None:
        return None
    cols_present = [c for c in keep_cols if c in result.columns]
    passthrough = [c for c in result.columns if c not in keep_cols and c not in cols_present]
    keep = [c for c in result.columns if c in {"input", "frame"} or c in cols_present]
    return result[keep]


# ---------------------------------------------------------------------------
# Attach py-feat values to frame rows (no aggregation)
# ---------------------------------------------------------------------------

# Metadata columns written before py-feat columns
FRAME_META_COLS = [
    "subject_id", "session_id", "task_name", "task_idx",
    "window_idx_in_task", "window_idx_in_session",
    "window_start_sec", "window_end_sec",
    "n_frames_in_window", "frame_idx_in_window", "frame_time_sec",
    "mask_detected",
]


def attach_pyfeat_to_frames(
    entries_df: pd.DataFrame,
    pyfeat_result: pd.DataFrame | None,
) -> tuple[list[dict], list[str]]:
    """
    Attach ALL py-feat output columns to each frame row (no aggregation).
    Returns (list of per-frame dicts, ordered list of output column names).
    """
    entries_df = entries_df.copy().reset_index(drop=True)

    pyfeat_cols: list[str] = []

    if pyfeat_result is not None and len(pyfeat_result) > 0:
        # De-duplicate: keep first detection per input image
        if "input" in pyfeat_result.columns:
            pyfeat_dedup = pyfeat_result.groupby("input", sort=True).first().reset_index()
        else:
            pyfeat_dedup = pyfeat_result.reset_index(drop=True)

        # Drop internal py-feat index/path columns that are not features
        drop_cols = {"input", "frame", "index", "level_0"}
        pyfeat_feat = pyfeat_dedup.drop(
            columns=[c for c in drop_cols if c in pyfeat_dedup.columns],
            errors="ignore",
        )

        n = len(entries_df)
        pyfeat_feat = pyfeat_feat.iloc[:n].reset_index(drop=True)
        if len(pyfeat_feat) < n:
            pyfeat_feat = pyfeat_feat.reindex(range(n))

        for col in pyfeat_feat.columns:
            entries_df[col] = pyfeat_feat[col].values

        pyfeat_cols = list(pyfeat_feat.columns)
    else:
        # No detections — fill fallback cols with NaN
        fallback = getattr(attach_pyfeat_to_frames, "_fallback_cols", FEAT_COLS)
        for col in fallback:
            entries_df[col] = np.nan
        pyfeat_cols = fallback

    out_cols = FRAME_META_COLS + [c for c in pyfeat_cols if c not in FRAME_META_COLS]
    for col in out_cols:
        if col not in entries_df.columns:
            entries_df[col] = np.nan

    return entries_df[out_cols].to_dict("records"), out_cols


# OUTPUT_COLS is determined dynamically from py-feat output (see attach_pyfeat_to_frames)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract per-frame face features (AU + head pose) — Step 4."
    )
    parser.add_argument("--crops_csv",    required=True)
    parser.add_argument("--metadata_csv", required=True)
    parser.add_argument("--output_dir",   required=True)
    parser.add_argument("--window_sec",   type=float, default=120.0,
                        help="Window length in seconds (default: 120).")
    parser.add_argument("--batch_size",   type=int,   default=128)
    parser.add_argument("--output_size",  type=int,   default=400,
                        help="Resize crops for batched inference (400 = img2pose min size).")
    parser.add_argument("--device",       default="cuda")
    parser.add_argument("--n_workers",    type=int,   default=1,
                        help="Total number of parallel workers (default: 1).")
    parser.add_argument("--worker_id",    type=int,   default=0,
                        help="0-indexed ID of this worker (default: 0).")
    parser.add_argument("--detector",     default="v1", choices=["v1", "v2"],
                        help="py-feat detector version: v1 (XGBoost AU) or v2 (ConvNeXt AU). Default: v1.")
    parser.add_argument("--output_suffix", default="",
                        help="Suffix appended to output filename before .csv, e.g. '_v2'.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    setup_logging(output_dir)

    logging.info(f"Crops CSV   : {args.crops_csv}")
    logging.info(f"Metadata CSV: {args.metadata_csv}")
    logging.info(f"Output dir  : {output_dir}")
    logging.info(f"Window (s)  : {args.window_sec}")
    logging.info(f"Batch size  : {args.batch_size}")
    logging.info(f"Device      : {args.device}")
    logging.info(f"Worker      : {args.worker_id}/{args.n_workers}")
    logging.info(f"Detector    : {args.detector}")
    logging.info(f"Out suffix  : '{args.output_suffix}'")

    # ------------------------------------------------------------------
    # Load inputs
    # ------------------------------------------------------------------
    logging.info("Loading face crops index ...")
    crops = pd.read_csv(args.crops_csv, low_memory=False)
    crops["crop_success"]  = crops["crop_success"].eq(True)
    crops["mask_detected"] = crops["mask_detected"].eq(True)
    logging.info(f"  {len(crops):,} frame rows; {crops['crop_success'].sum():,} with crop_success=True")

    logging.info("Loading video metadata ...")
    meta = pd.read_csv(args.metadata_csv, low_memory=False)
    meta = meta[meta["usable"].eq(True)].copy()

    def parse_ts(val):
        try:
            return json.loads(val)
        except Exception:
            return {}

    meta["_ts"] = meta["task_timestamps_json"].fillna("{}").apply(parse_ts)
    meta_map = {
        row["video_path"]: (row["subject_id"], row["session_id"], row["_ts"])
        for _, row in meta.iterrows()
    }
    logging.info(f"  {len(meta_map)} usable video entries")

    crops = crops.merge(
        meta[["video_path", "subject_id", "session_id"]].rename(
            columns={"video_path": "original_video_path"}
        ),
        on="original_video_path",
        how="inner",
        suffixes=("", "_meta"),
    )
    for col in ("subject_id", "session_id"):
        if f"{col}_meta" in crops.columns:
            crops[col] = crops[f"{col}_meta"].combine_first(crops[col])
            crops.drop(columns=[f"{col}_meta"], inplace=True)

    logging.info(f"  {len(crops):,} frame rows after join")

    # ------------------------------------------------------------------
    # Shard subjects across workers
    # ------------------------------------------------------------------
    all_subjects = sorted(crops["subject_id"].unique())
    # Round-robin assignment: worker i handles subjects [i, i+n, i+2n, ...]
    subjects = all_subjects[args.worker_id::args.n_workers]
    logging.info(f"Subjects assigned to this worker: {len(subjects)} / {len(all_subjects)}")

    # ------------------------------------------------------------------
    # Resume: skip subjects already in output
    # ------------------------------------------------------------------
    shard_suffix = f"_shard{args.worker_id}" if args.n_workers > 1 else ""
    out_csv = output_dir / f"face_frames_120s{args.output_suffix}{shard_suffix}.csv"
    done_subjects: set[str] = set()
    if out_csv.exists():
        try:
            existing = pd.read_csv(out_csv, usecols=["subject_id"])
            done_subjects = set(existing["subject_id"].unique())
            logging.info(f"Resuming — {len(done_subjects)} subjects already done.")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Init py-feat Detector
    # ------------------------------------------------------------------
    logging.info("Initialising py-feat Detector ...")
    import feat
    if args.detector == "v2":
        detector = feat.Detectorv2(device=args.device)
        keep_feat_cols = V2_FEAT_COLS
    else:
        detector = feat.Detectorv1(device=args.device)
        keep_feat_cols = FEAT_COLS
    attach_pyfeat_to_frames._fallback_cols = keep_feat_cols
    logging.info("  Detector ready.")

    first_write = not out_csv.exists()

    for subj in tqdm(subjects, desc=f"Worker {args.worker_id}"):
        if subj in done_subjects:
            continue

        subj_crops   = crops[crops["subject_id"] == subj]
        subj_sessions = subj_crops["session_id"].unique()

        all_entries: list[dict] = []
        for sess_id in sorted(subj_sessions):
            sess_crops = subj_crops[subj_crops["session_id"] == sess_id]

            video_path = sess_crops.groupby("original_video_path").size().idxmax()
            if video_path not in meta_map:
                continue

            _, _, task_ts = meta_map[video_path]
            if not any(task_ts.get(f"task{i}_start_sec") for i in range(1, 6)):
                # No task timestamps (e.g. FACE): use full video duration as task1
                duration = meta[meta["video_path"] == video_path]["video_duration_sec"].values
                if len(duration) == 0 or duration[0] <= 0:
                    continue
                task_ts = {"task1_start_sec": 0.0, "task1_end_sec": float(duration[0])}

            entries = collect_window_frames(
                sess_crops, task_ts,
                str(subj), str(sess_id),
                args.window_sec,
            )
            all_entries.extend(entries)

        if not all_entries:
            continue

        entries_df  = pd.DataFrame(all_entries)
        frame_paths = entries_df["frame_path"].tolist()

        pyfeat_result = run_pyfeat(
            detector, frame_paths,
            args.batch_size, args.output_size,
        )
        if args.detector == "v2" and pyfeat_result is not None:
            pyfeat_result = filter_pyfeat_cols(pyfeat_result, keep_feat_cols)

        frame_rows, out_cols = attach_pyfeat_to_frames(entries_df, pyfeat_result)

        if not frame_rows:
            continue

        df_out = pd.DataFrame(frame_rows, columns=out_cols)
        df_out.to_csv(
            out_csv,
            mode="w" if first_write else "a",
            header=first_write,
            index=False,
        )
        first_write = False
        n_win = entries_df["window_idx_in_task"].nunique() if len(entries_df) else 0
        logging.info(
            f"  {subj}: {len(frame_rows)} frames / {n_win} windows written"
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    if out_csv.exists():
        check_col = "AU01" if args.detector == "v1" else "valence"
        df_final = pd.read_csv(out_csv, usecols=["subject_id", check_col], low_memory=False)
        n_frames = len(df_final)
        n_valid  = df_final[check_col].notna().sum() if check_col in df_final.columns else 0
        logging.info(f"Total frames written   : {n_frames:,}")
        logging.info(f"Frames with AU detected: {n_valid:,}  ({n_valid/n_frames:.1%})" if n_frames else "")
    if args.n_workers > 1:
        logging.info(
            f"Run merge when all workers done: "
            f"python merge_face_shards.py --output_dir {output_dir} --n_workers {args.n_workers}"
        )
    logging.info("Step 4 complete.")


if __name__ == "__main__":
    main()
