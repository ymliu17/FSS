#!/usr/bin/env python3
"""
Step 2 — AID-v2 preprocessing: Sample frames from each video.

Reads video_metadata.csv produced by Step 1, samples frames at the requested
rate (default 1 fps), and writes:

    <output_dir>/processed_frames/<dataset>/<subject>/<session>/<video_stem>/
        frame_000001_t0000.00.jpg
        frame_000002_t0001.00.jpg
        ...

    <output_dir>/sampled_frames_index.csv

Usage examples — see README.md.
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------


import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(output_dir / "sample_video_frames.log", mode="w"),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)


# ---------------------------------------------------------------------------
# Frame-level result dataclass
# ---------------------------------------------------------------------------

@dataclass
class FrameRecord:
    dataset: str = ""
    subject_id: str = ""
    session_id: str = ""
    task_id: str = ""
    video_path: str = ""
    frame_path: str = ""
    frame_index_original: int = 0
    sampled_frame_number: int = 0
    timestamp_sec: float = 0.0
    sampling_fps: float = 1.0
    extraction_success: bool = False
    error_message: str = ""


# ---------------------------------------------------------------------------
# Per-video sampler
# ---------------------------------------------------------------------------

def _make_frame_dir(frames_root: Path, dataset: str, subject_id: str,
                    session_id: str, video_stem: str) -> Path:
    d = frames_root / dataset / subject_id / session_id / video_stem
    d.mkdir(parents=True, exist_ok=True)
    return d


def sample_one_video(
    row: dict,
    frames_root: Path,
    sampling_fps: float,
    overwrite: bool,
    jpeg_quality: int,
) -> list[FrameRecord]:
    """
    Sample frames from one video.  Returns a list of FrameRecord objects,
    one per sampled frame slot (even failures are recorded).
    """
    video_path = Path(row["video_path"])
    dataset = str(row.get("dataset", "UNKNOWN"))
    subject_id = str(row.get("subject_id", "UNKNOWN"))
    session_id = str(row.get("session_id", "UNKNOWN"))
    task_id = str(row.get("task_id", ""))
    video_stem = video_path.stem

    records: list[FrameRecord] = []

    frame_dir = _make_frame_dir(frames_root, dataset, subject_id, session_id, video_stem)

    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if video_fps <= 0:
            cap.release()
            raise ValueError(f"Invalid FPS ({video_fps}) for {video_path}")

        # Number of original frames to step between samples
        frame_step = max(1, round(video_fps / sampling_fps))

        sampled_num = 0
        orig_idx = 0
        current_read_pos = 0  # track sequential read position

        while orig_idx < total_frames:
            timestamp = orig_idx / video_fps
            sampled_num += 1

            frame_name = f"frame_{sampled_num:06d}_t{timestamp:07.2f}.jpg"
            frame_path = frame_dir / frame_name

            rec = FrameRecord(
                dataset=dataset,
                subject_id=subject_id,
                session_id=session_id,
                task_id=task_id,
                video_path=str(video_path),
                frame_path=str(frame_path),
                frame_index_original=orig_idx,
                sampled_frame_number=sampled_num,
                timestamp_sec=round(timestamp, 4),
                sampling_fps=sampling_fps,
            )

            if frame_path.exists() and not overwrite:
                rec.extraction_success = True   # assume previous run succeeded
                records.append(rec)
                orig_idx += frame_step
                continue

            # Sequential read: advance frame-by-frame to target (no seeking)
            # On first unprocessed frame, seek once to sync position
            if current_read_pos == 0 or abs(current_read_pos - orig_idx) > frame_step * 2:
                cap.set(cv2.CAP_PROP_POS_FRAMES, orig_idx)
                current_read_pos = orig_idx

            # Read and discard frames until we reach target
            while current_read_pos < orig_idx:
                cap.read()
                current_read_pos += 1

            ret, frame = cap.read()
            current_read_pos += 1

            if not ret:
                rec.extraction_success = False
                rec.error_message = f"cap.read() failed at frame index {orig_idx}"
            else:
                ok = cv2.imwrite(
                    str(frame_path),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
                )
                if ok:
                    rec.extraction_success = True
                else:
                    rec.extraction_success = False
                    rec.error_message = f"cv2.imwrite failed for {frame_path}"

            records.append(rec)
            orig_idx += frame_step

        cap.release()

    except Exception as exc:
        # Record the failure as a single error row for this video
        records.append(FrameRecord(
            dataset=dataset,
            subject_id=subject_id,
            session_id=session_id,
            task_id=task_id,
            video_path=str(video_path),
            frame_path="",
            extraction_success=False,
            error_message=str(exc),
        ))

    return records


def _worker(args_tuple):
    """Top-level function needed for multiprocessing pickling."""
    row, frames_root, sampling_fps, overwrite, jpeg_quality = args_tuple
    return sample_one_video(row, frames_root, sampling_fps, overwrite, jpeg_quality)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

FRAME_INDEX_COLS = [
    "dataset", "subject_id", "session_id", "task_id",
    "video_path", "frame_path",
    "frame_index_original", "sampled_frame_number",
    "timestamp_sec", "sampling_fps",
    "extraction_success", "error_message",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample video frames for AID-v2 preprocessing (Step 2)."
    )
    parser.add_argument("--metadata_csv", required=True,
                        help="Path to video_metadata.csv from Step 1.")
    parser.add_argument("--output_dir", required=True,
                        help="Root output directory.  Frames go under <output_dir>/processed_frames/.")
    parser.add_argument("--sampling_fps", type=float, default=1.0,
                        help="Target sampling rate in frames per second (default: 1).")
    parser.add_argument("--num_workers", type=int, default=1,
                        help="Number of parallel worker processes (default: 1).")
    parser.add_argument("--jpeg_quality", type=int, default=95,
                        help="JPEG save quality 0-100 (default: 95).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-extract frames even if the output file already exists.")
    parser.add_argument("--skip_unusable", action="store_true",
                        help="Skip rows where usable=False in the metadata CSV.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    setup_logging(output_dir)

    metadata_csv = Path(args.metadata_csv).resolve()
    logging.info(f"Metadata CSV  : {metadata_csv}")
    logging.info(f"Output dir    : {output_dir}")
    logging.info(f"Sampling fps  : {args.sampling_fps}")
    logging.info(f"Num workers   : {args.num_workers}")
    logging.info(f"JPEG quality  : {args.jpeg_quality}")
    logging.info(f"Overwrite     : {args.overwrite}")

    df = pd.read_csv(metadata_csv, dtype=str)
    if args.skip_unusable and "usable" in df.columns:
        before = len(df)
        df = df[df["usable"].str.strip().str.lower() != "false"]
        logging.info(f"Skipped {before - len(df)} unusable rows; {len(df)} remain.")

    frames_root = output_dir / "processed_frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    rows = df.to_dict("records")
    logging.info(f"Processing {len(rows)} video(s) …")

    all_records: list[FrameRecord] = []

    # Write index incrementally to avoid OOM from accumulating all records in memory
    index_csv = output_dir / "sampled_frames_index.csv"
    first_write = not index_csv.exists() or args.overwrite

    def _flush_records(recs):
        nonlocal first_write
        if not recs:
            return
        df = pd.DataFrame([vars(r) for r in recs])
        for c in FRAME_INDEX_COLS:
            if c not in df.columns:
                df[c] = ""
        df[FRAME_INDEX_COLS].to_csv(
            index_csv,
            mode="w" if first_write else "a",
            header=first_write,
            index=False,
        )
        first_write = False
        all_records.extend(recs)

    if args.num_workers > 1:
        work_items = [
            (row, frames_root, args.sampling_fps, args.overwrite, args.jpeg_quality)
            for row in rows
        ]
        with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
            futures = {pool.submit(_worker, item): item[0]["video_path"] for item in work_items}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Videos"):
                vpath = futures[fut]
                try:
                    recs = fut.result()
                    _flush_records(recs)
                except Exception as exc:
                    logging.error(f"Worker failed for {vpath}: {exc}")
    else:
        for row in tqdm(rows, desc="Videos"):
            vpath = row.get("video_path", "?")
            logging.info(f"  Sampling: {vpath}")
            try:
                recs = sample_one_video(
                    row, frames_root, args.sampling_fps, args.overwrite, args.jpeg_quality
                )
                _flush_records(recs)
            except Exception as exc:
                logging.error(f"  Failed: {exc}", exc_info=True)

    n_success = sum(r.extraction_success for r in all_records)
    n_fail = len(all_records) - n_success
    logging.info(f"Sampled {n_success} frame(s), {n_fail} failure(s).")
    logging.info(f"Frame index written → {index_csv}")
    logging.info("Step 2 complete.")


if __name__ == "__main__":
    main()
