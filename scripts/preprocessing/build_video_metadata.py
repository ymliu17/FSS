#!/usr/bin/env python3
"""
Step 1 — AID-v2 preprocessing: Build unified video metadata table.

Scans a video root directory (may contain BREATHE and/or FACE sub-trees),
parses subject / session / task IDs from folder paths and filenames, reads
per-session task timestamps from the BREATHE Excel coding sheet, and writes:

    <output_dir>/video_metadata.csv
    <output_dir>/video_metadata_review_needed.csv  (rows needing manual QC)

Usage examples — see README.md.
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------


import argparse
import json
import logging
import re
import sys
from pathlib import Path

import cv2
import pandas as pd


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(output_dir / "build_video_metadata.log", mode="w"),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)


# ---------------------------------------------------------------------------
# Timestamp Excel loader
# ---------------------------------------------------------------------------

def load_timestamps(excel_path: Path) -> dict:
    """
    Load task timestamps from Video_Task_Time_Coding_DBA.xlsx.

    Returns dict keyed by (subject_id: str, session_num: int) whose values
    are dicts with keys task1_start_sec … task5_end_sec (float or None).
    """
    df = pd.read_excel(excel_path)
    # Subject ID is populated only on the first row of each subject block;
    # forward-fill to cover all session rows.
    df["Subject ID"] = df["Subject ID"].ffill()

    def to_sec(val):
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return None
        if hasattr(val, "total_seconds"):          # datetime.timedelta
            s = val.total_seconds()
            return round(s, 2) if s >= 0 else None
        if hasattr(val, "hour"):                   # datetime.time
            s = val.hour * 3600 + val.minute * 60 + val.second + val.microsecond / 1e6
            return round(s, 2)
        return None

    timestamps: dict = {}
    for _, row in df.iterrows():
        subj = row.get("Subject ID")
        sess = row.get("Session #")
        if pd.isna(subj) or pd.isna(sess):
            continue
        subj = str(subj).strip()
        try:
            sess = int(sess)
        except (ValueError, TypeError):
            continue

        task_info: dict = {}
        for i in range(1, 6):
            task_info[f"task{i}_start_sec"] = to_sec(row.get(f"Task {i} Start"))
            task_info[f"task{i}_end_sec"] = to_sec(row.get(f"Task {i} End"))

        timestamps[(subj, sess)] = task_info

    logging.info(f"Loaded timestamps for {len(timestamps)} (subject, session) pairs from {excel_path}")
    return timestamps


# ---------------------------------------------------------------------------
# Video property reader
# ---------------------------------------------------------------------------

def get_video_props(path: Path):
    """Return (duration_sec, fps, frame_count, error_msg).  Any field may be
    None if the video cannot be read."""
    try:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return None, None, None, "Cannot open video"
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if fps <= 0:
            return None, None, n, f"Unexpected FPS value: {fps}"
        duration = round(n / fps, 3)
        return duration, round(fps, 6), n, ""
    except Exception as exc:
        return None, None, None, str(exc)


# ---------------------------------------------------------------------------
# Path parsers
# ---------------------------------------------------------------------------

def _parse_part_number(stem: str) -> str:
    """
    Extract a normalised part label from a filename stem.

    Handles all observed patterns:
      BREATHE: "part 1", "part 2", "part01", "part02", "-part01", "_part 2", "_part03"
      FACE:    "[part1]", "[part2]", "[part3]"

    Returns e.g. "part1", "part2", … or "" if no part tag found.

    NOTE: the regex word boundary does not work before/after "_" because "_" is
    itself a word character. We use a
    negative lookbehind for letters instead.
    """
    # Square-bracket form: [part1], [part2] — try this first
    m = re.search(r"\[part[\s_-]?(\d+)\]", stem, re.IGNORECASE)
    if m:
        return f"part{int(m.group(1))}"
    # Plain form: part must NOT be immediately preceded by a letter
    # Covers: " part 1", "_part01", "-part02", "_part 2"
    m = re.search(r"(?<![a-zA-Z])part[\s_-]?(\d+)", stem, re.IGNORECASE)
    if m:
        return f"part{int(m.group(1))}"
    return ""


def _is_invalid_filename(stem: str) -> bool:
    """Return True if the filename is explicitly tagged as invalid."""
    return bool(re.search(r"\[invalid", stem, re.IGNORECASE))


def _parse_breathe(path: Path) -> tuple:
    """
    Parse a BREATHE video path.

    Expected tree (relative to the BREATHE folder):
        s<NNN>/s<NNN>[_ ]session <N>_<date>[...].mp4

    Returns (subject_id, session_id, task_id, notes, needs_review, reason,
             is_repaired, is_invalid).
    """
    parts = path.parts
    breathe_idx = parts.index("BREATHE")
    sub = parts[breathe_idx + 1:]

    subject_id = "UNKNOWN"
    session_id = "UNKNOWN"
    task_id = ""
    notes: list[str] = []
    needs_review = False
    reasons: list[str] = []
    is_repaired = False
    is_invalid = False

    # Subject from immediate subfolder
    if len(sub) >= 1:
        m = re.match(r"^(s\d+)$", sub[0], re.IGNORECASE)
        if m:
            subject_id = m.group(1).lower()
        else:
            needs_review = True
            reasons.append(f"Unexpected subject folder: '{sub[0]}'")

    stem = path.stem

    # Invalid flag
    if _is_invalid_filename(stem):
        is_invalid = True
        notes.append("invalid video (filename-tagged)")
        needs_review = True
        reasons.append("Filename explicitly tagged as invalid")

    # Session number
    m = re.search(r"ses+i?on[\s_]*(\d+)", stem, re.IGNORECASE)
    if m:
        session_id = m.group(1)
    else:
        needs_review = True
        reasons.append(f"Cannot parse session number from filename '{stem}'")

    # Multi-part detection (all BREATHE patterns)
    part = _parse_part_number(stem)
    if part:
        task_id = part
        notes.append(f"multi-part video ({part})")

    # Repaired / copy flags
    if re.search(r"\(repaired\)", stem, re.IGNORECASE):
        is_repaired = True
        notes.append("repaired copy")
    if re.search(r"\bcopy\b", stem, re.IGNORECASE) and not is_repaired:
        notes.append("duplicate copy (not repaired)")

    return (subject_id, session_id, task_id, "; ".join(notes),
            needs_review, "; ".join(reasons), is_repaired, is_invalid)


def _parse_face(path: Path) -> tuple:
    """
    Parse a FACE video path.

    Expected trees (relative to the FACE folder):
        Phase_1A / <F-subj> / sub-<subj>_ses_<N>_<date> / <filename>.mp4
        Phase_1B / <FB-subj> / ses-<subj>_<N>          / block-<id>.mp4

    Returns (subject_id, session_id, task_id, notes, needs_review, reason,
             is_repaired, is_invalid).
    """
    parts = path.parts
    face_idx = parts.index("FACE")
    sub = parts[face_idx + 1:]

    subject_id = "UNKNOWN"
    session_id = "UNKNOWN"
    task_id = ""
    notes: list[str] = []
    needs_review = False
    reasons: list[str] = []
    is_repaired = False
    is_invalid = False

    if not sub:
        return (subject_id, session_id, task_id, "", True,
                "No path components after FACE/", False, False)

    phase = sub[0]
    stem = path.stem

    # Invalid flag (applies to any phase)
    if _is_invalid_filename(stem):
        is_invalid = True
        notes.append("invalid video (filename-tagged)")
        needs_review = True
        reasons.append("Filename explicitly tagged as invalid")

    if phase == "Phase_1A":
        # Subject folder
        folder_subject = "UNKNOWN"
        if len(sub) >= 2:
            m = re.match(r"^(F\d+)$", sub[1])
            if m:
                subject_id = m.group(1)
                folder_subject = subject_id
            else:
                needs_review = True
                reasons.append(f"Cannot parse Phase_1A subject from folder '{sub[1]}'")

        # Session folder
        if len(sub) >= 4:
            ses_folder = sub[2]
            m = re.search(r"ses[_-](\d+)", ses_folder, re.IGNORECASE)
            if m:
                session_id = m.group(1)
            else:
                needs_review = True
                reasons.append(f"Cannot parse Phase_1A session from folder '{ses_folder}'")
        elif len(sub) == 3:
            needs_review = True
            reasons.append("Video sits directly in subject folder (no session subfolder)")

        # Part detection (e.g. [part1], [part2])
        part = _parse_part_number(stem)
        if part:
            task_id = part
            notes.append(f"multi-part video ({part})")

        # Subject ID mismatch: filename encodes a different subject than the folder.
        # Phase_1A filenames follow: sub-<FXXX>_ses_... — extract FXXX specifically.
        m_subj = re.search(r"sub-(F\d{4})_ses_", stem, re.IGNORECASE)
        if m_subj and folder_subject != "UNKNOWN":
            fn_subj = m_subj.group(1)
            if fn_subj != folder_subject:
                needs_review = True
                reasons.append(
                    f"Subject ID mismatch: folder='{folder_subject}' but filename encodes '{fn_subj}'"
                )
                notes.append(f"filename subject mismatch ({fn_subj} vs folder {folder_subject})")

    elif phase == "Phase_1B":
        # Subject folder
        if len(sub) >= 2:
            m = re.match(r"^(FB\d+)$", sub[1])
            if m:
                subject_id = m.group(1)
            else:
                needs_review = True
                reasons.append(f"Cannot parse Phase_1B subject from folder '{sub[1]}'")

        # Session folder
        if len(sub) >= 3:
            ses_folder = sub[2]
            m = re.search(r"_(\d+)$", ses_folder)
            if m:
                session_id = m.group(1)
            else:
                needs_review = True
                reasons.append(f"Cannot parse Phase_1B session from folder '{ses_folder}'")

        # Block ID from filename stem
        m = re.match(r"^block-(\d+)$", stem, re.IGNORECASE)
        if m:
            task_id = f"block-{m.group(1)}"
        else:
            needs_review = True
            reasons.append(f"Cannot parse block ID from filename '{stem}'")

    else:
        needs_review = True
        reasons.append(f"Unknown FACE phase folder: '{phase}'")

    return (subject_id, session_id, task_id, "; ".join(notes),
            needs_review, "; ".join(reasons), is_repaired, is_invalid)


def _parse_psopt(path: Path) -> tuple:
    """
    Parse a PSOPT video path.

    Observed session-folder shapes (relative to the PSOPT root):
      • sub-P<NNNN>_ses_<N>_<date>          (BIDS — primary)
      • P<NNNN>_ses_<N>_<date>              (BIDS without sub- prefix)
      • P<NNNN>_<N>_<MM.DD.YY>             (legacy, dot-separated date)
    Subject folder is always P<NNNN>. Subject IDs are kept with the
    uppercase P-prefix per project convention. Filenames
    (WIN_YYYYMMDD_HH_MM_SS_Pro.mp4) carry no additional session / part
    info.

    Returns (subject_id, session_id, task_id, notes, needs_review, reason,
             is_repaired, is_invalid).
    """
    parts = path.parts
    psopt_idx = parts.index("PSOPT")
    sub = parts[psopt_idx + 1:]

    subject_id = "UNKNOWN"
    session_id = "UNKNOWN"
    task_id = ""
    notes: list[str] = []
    needs_review = False
    reasons: list[str] = []
    is_repaired = False
    is_invalid = False

    # Subject from immediate subfolder
    if len(sub) >= 1:
        m = re.match(r"^(P\d+)$", sub[0])
        if m:
            subject_id = m.group(1)            # keep the PSOPT "P####" form as-is
        else:
            needs_review = True
            reasons.append(f"Unexpected PSOPT subject folder: '{sub[0]}'")

    # Session from the second-level folder; try variants in order of
    # specificity (BIDS-with-prefix → BIDS-no-prefix → legacy).
    if len(sub) >= 2:
        ses_folder = sub[1]
        ses_m = re.search(r"ses[_-](\d+)", ses_folder, re.IGNORECASE)
        # Legacy pattern: P<id>_<N>_<...>  — 3+ underscore-delimited tokens
        # where the first matches the subject_id and the second is the
        # session number.
        legacy_m = None
        if not ses_m:
            legacy_m = re.match(
                rf"^{re.escape(subject_id)}_(\d+)_",
                ses_folder,
            )
        if ses_m:
            session_id = ses_m.group(1)
        elif legacy_m:
            session_id = legacy_m.group(1)
        else:
            needs_review = True
            reasons.append(f"Cannot parse session from PSOPT folder '{ses_folder}'")
    else:
        needs_review = True
        reasons.append("PSOPT video missing session subfolder")

    return (subject_id, session_id, task_id, "; ".join(notes),
            needs_review, "; ".join(reasons), is_repaired, is_invalid)


# ---------------------------------------------------------------------------
# Record builder
# ---------------------------------------------------------------------------

def build_record(path: Path, timestamps: dict, dataset_override: str | None) -> dict:
    """Build one metadata row for a single video file."""
    parts = path.parts

    # Infer dataset
    if "BREATHE" in parts:
        dataset = "BREATHE"
    elif "FACE" in parts:
        dataset = "FACE"
    elif "PSOPT" in parts:
        dataset = "PSOPT"
    elif dataset_override:
        dataset = dataset_override
    else:
        dataset = "UNKNOWN"

    subject_id = "UNKNOWN"
    session_id = "UNKNOWN"
    task_id = ""
    notes = ""
    needs_review = False
    review_reason = ""
    is_repaired = False
    is_invalid = False

    if dataset == "BREATHE":
        (subject_id, session_id, task_id, notes,
         needs_review, review_reason, is_repaired, is_invalid) = _parse_breathe(path)
    elif dataset == "FACE":
        (subject_id, session_id, task_id, notes,
         needs_review, review_reason, is_repaired, is_invalid) = _parse_face(path)
    elif dataset == "PSOPT":
        (subject_id, session_id, task_id, notes,
         needs_review, review_reason, is_repaired, is_invalid) = _parse_psopt(path)
    else:
        needs_review = True
        review_reason = f"Dataset could not be determined for: {path}"

    # Video properties
    duration, fps, n_frames, vid_err = get_video_props(path)
    if vid_err:
        needs_review = True
        review_reason = "; ".join(filter(None, [review_reason, f"Video read error: {vid_err}"]))

    # Timestamp lookup (BREATHE sessions only)
    task_timestamps: dict = {}
    if dataset == "BREATHE" and subject_id != "UNKNOWN" and session_id != "UNKNOWN":
        try:
            key = (subject_id, int(session_id))
            if key in timestamps:
                task_timestamps = timestamps[key]
            else:
                logging.debug(f"No timestamp entry for {key}")
        except (ValueError, TypeError):
            pass

    # Invalid videos start as usable=False
    usable = not is_invalid

    return {
        "dataset": dataset,
        "subject_id": subject_id,
        "session_id": session_id,
        "task_id": task_id,
        "video_path": str(path),
        "video_filename": path.name,
        "video_duration_sec": duration if duration is not None else "",
        "fps_original": fps if fps is not None else "",
        "frame_count_original": n_frames if n_frames is not None else "",
        "start_time": "",
        "end_time": "",
        "task_timestamps_json": json.dumps(task_timestamps) if task_timestamps else "",
        "usable": usable,
        "notes": notes,
        "_needs_review": needs_review,
        "_review_reason": review_reason,
        "_is_repaired": is_repaired,
        "_is_invalid": is_invalid,
    }


def _resolve_repaired_originals(records: list[dict]) -> list[dict]:
    """
    When a repaired copy and its original co-exist for the same session,
    keep the repaired as usable=True and mark the original as usable=False.

    Groups are formed by (dataset, subject_id, session_id, task_id).
    Within each group, if any record is marked repaired, all non-repaired
    records in that group are marked usable=False with an explanatory note.
    """
    # Index records by group
    from collections import defaultdict
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        key = (rec["dataset"], rec["subject_id"], rec["session_id"], rec["task_id"])
        groups[key].append(i)

    for key, indices in groups.items():
        if len(indices) < 2:
            continue
        repaired_indices = [i for i in indices if records[i]["_is_repaired"]]
        original_indices = [i for i in indices if not records[i]["_is_repaired"]]
        if repaired_indices and original_indices:
            for i in original_indices:
                records[i]["usable"] = False
                old_notes = records[i]["notes"]
                records[i]["notes"] = "; ".join(filter(None, [
                    old_notes, "superseded by repaired copy — set usable=False automatically"
                ]))
                records[i]["_needs_review"] = True
                records[i]["_review_reason"] = "; ".join(filter(None, [
                    records[i]["_review_reason"],
                    "Original file superseded by repaired copy"
                ]))
                logging.info(
                    f"  Marked usable=False (original superseded): "
                    f"{records[i]['video_filename']}"
                )

    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

OUTPUT_COLS = [
    "dataset", "subject_id", "session_id", "task_id",
    "video_path", "video_filename",
    "video_duration_sec", "fps_original", "frame_count_original",
    "start_time", "end_time", "task_timestamps_json",
    "usable", "notes",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build video metadata CSV for AID-v2 preprocessing (Step 1)."
    )
    parser.add_argument("--video_root", required=True,
                        help="Root directory to scan for video files (e.g. data/ or data/BREATHE).")
    parser.add_argument("--output_dir", required=True,
                        help="Directory where output CSV files and logs are written.")
    parser.add_argument("--dataset_name", default=None, choices=["BREATHE", "FACE", "PSOPT"],
                        help="Force a dataset label when it cannot be inferred from the path.")
    parser.add_argument("--timestamp_excel", default=None,
                        help="Path to Video_Task_Time_Coding_DBA.xlsx for BREATHE task timestamps.")
    args = parser.parse_args()

    video_root = Path(args.video_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    setup_logging(output_dir)

    logging.info(f"Video root : {video_root}")
    logging.info(f"Output dir : {output_dir}")

    timestamps: dict = {}
    if args.timestamp_excel:
        timestamps = load_timestamps(Path(args.timestamp_excel))

    # Discover all video files
    VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV", ".MKV"}
    all_videos = sorted(p for p in video_root.rglob("*")
                        if p.is_file() and p.suffix in VIDEO_EXTS)
    logging.info(f"Found {len(all_videos)} video file(s) under {video_root}")

    records: list[dict] = []
    review_records: list[dict] = []

    for i, vp in enumerate(all_videos, 1):
        logging.info(f"[{i:>4}/{len(all_videos)}] {vp.relative_to(video_root)}")
        try:
            rec = build_record(vp, timestamps, args.dataset_name)
        except Exception as exc:
            logging.error(f"  Unhandled error: {exc}", exc_info=True)
            rec = {col: "" for col in OUTPUT_COLS}
            rec.update({
                "video_path": str(vp),
                "video_filename": vp.name,
                "dataset": args.dataset_name or "UNKNOWN",
                "usable": True,
                "_needs_review": True,
                "_review_reason": f"Unhandled processing error: {exc}",
                "_is_repaired": False,
                "_is_invalid": False,
            })

        records.append(rec)

    # Post-process: mark originals superseded by repaired copies
    logging.info("Resolving repaired/original pairs …")
    records = _resolve_repaired_originals(records)

    # Collect review records (after post-processing, usable flag may have changed)
    for rec in records:
        if rec["_needs_review"]:
            review_records.append(rec)
            logging.warning(f"  -> REVIEW: {rec['video_filename']} — {rec['_review_reason']}")

    # Write outputs
    def _write(rows, path, extra_cols=None):
        cols = OUTPUT_COLS + (extra_cols or [])
        df = pd.DataFrame(rows)
        for c in cols:
            if c not in df.columns:
                df[c] = ""
        df[cols].to_csv(path, index=False)
        logging.info(f"Wrote {len(df)} row(s) → {path}")

    _write(records, output_dir / "video_metadata.csv")
    if review_records:
        _write(
            review_records,
            output_dir / "video_metadata_review_needed.csv",
            extra_cols=["_review_reason", "_is_repaired", "_is_invalid"],
        )
        logging.info(f"{len(review_records)} file(s) flagged for manual review.")
    else:
        logging.info("No files flagged for review.")

    logging.info("Step 1 complete.")


if __name__ == "__main__":
    main()
