#!/usr/bin/env python3
"""
Step 3 — AID-v2 preprocessing: Detect and crop faces from sampled frames.

Reads sampled_frames_index.csv produced by Step 2, runs OpenCV YuNet face
detection on each frame (with Haar cascade as automatic fallback), selects
the primary face (largest by default), crops it with padding, and writes:

    <output_dir>/face_crops/<dataset>/<subject>/<session>/<video_stem>/
        face_000001_t0000.00.jpg
        ...

    <output_dir>/face_crops_index.csv
    <output_dir>/video_face_qc_report.csv

Usage examples — see README.md.
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------


import argparse
import logging
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Model constants
# ---------------------------------------------------------------------------

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(output_dir / "detect_and_crop_faces.log", mode="w"),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)


# ---------------------------------------------------------------------------
# Detector setup
# ---------------------------------------------------------------------------

def ensure_yunet_model(model_dir: Path) -> Path | None:
    """Download YuNet ONNX model if not already present.  Returns path or None."""
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / YUNET_FILENAME
    if model_path.exists():
        return model_path
    logging.info(f"Downloading YuNet model → {model_path} …")
    try:
        urllib.request.urlretrieve(YUNET_URL, model_path)
        logging.info("YuNet model downloaded successfully.")
        return model_path
    except Exception as exc:
        logging.warning(f"Cannot download YuNet model: {exc}. Falling back to Haar cascade.")
        return None


def make_yunet_detector(model_path: Path, score_threshold: float):
    """Create a cv2.FaceDetectorYN instance."""
    det = cv2.FaceDetectorYN.create(
        model=str(model_path),
        config="",
        input_size=(320, 320),      # resized per-frame at detect time
        score_threshold=score_threshold,
        nms_threshold=0.3,
    )
    return det


def make_haar_detector():
    """Create an OpenCV Haar cascade face detector (always available)."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(cascade_path)


# ---------------------------------------------------------------------------
# Detection wrappers
# ---------------------------------------------------------------------------

def detect_yunet(detector, bgr: np.ndarray) -> list[dict]:
    """
    Run YuNet on a BGR image.

    YuNet row layout (15 values):
      [x, y, w, h,  x_re,y_re, x_le,y_le, x_nt,y_nt, x_rcm,y_rcm, x_lcm,y_lcm,  conf]
       0  1  2  3   4    5     6    7      8    9      10    11      12    13       14

    Returns list of dicts with bbox, keypoints, and confidence (all absolute pixels).
    """
    h, w = bgr.shape[:2]
    detector.setInputSize((w, h))
    n, faces = detector.detect(bgr)
    if faces is None or n == 0:
        return []
    results = []
    for row in faces:
        results.append({
            "x": float(row[0]),  "y": float(row[1]),
            "w": float(row[2]),  "h": float(row[3]),
            # keypoints
            "kp_re":  (float(row[4]),  float(row[5])),   # right eye
            "kp_le":  (float(row[6]),  float(row[7])),   # left eye
            "kp_nt":  (float(row[8]),  float(row[9])),   # nose tip
            "kp_rcm": (float(row[10]), float(row[11])),  # right mouth corner
            "kp_lcm": (float(row[12]), float(row[13])),  # left mouth corner
            "confidence": float(row[14]),
        })
    return results


def detect_haar(detector, bgr: np.ndarray, min_neighbors: int = 5) -> list[dict]:
    """
    Run Haar cascade on a BGR image.

    Returns list of dicts: {x, y, w, h, confidence}  (confidence = 1.0 placeholder).
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=min_neighbors,
        minSize=(40, 40),
    )
    if len(faces) == 0:
        return []
    return [{"x": float(x), "y": float(y), "w": float(w), "h": float(h), "confidence": 1.0}
            for x, y, w, h in faces]


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class FaceRecord:
    dataset: str = ""
    subject_id: str = ""
    session_id: str = ""
    task_id: str = ""
    original_video_path: str = ""
    frame_path: str = ""
    face_crop_path: str = ""
    upper_crop_path: str = ""
    timestamp_sec: float = 0.0
    face_detected: bool = False
    detection_confidence: float = 0.0
    bbox_x: float = 0.0
    bbox_y: float = 0.0
    bbox_w: float = 0.0
    bbox_h: float = 0.0
    face_area_ratio: float = 0.0
    multiple_faces_detected: bool = False
    selected_face_rule: str = "none"
    mask_detected: bool = False
    lower_face_skin_ratio: float = 0.0
    crop_success: bool = False
    upper_crop_success: bool = False
    error_message: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _crop_dir(crops_root: Path, dataset: str, subject_id: str,
              session_id: str, video_stem: str) -> Path:
    d = crops_root / dataset / subject_id / session_id / video_stem
    d.mkdir(parents=True, exist_ok=True)
    return d


def _padded_crop(x, y, w, h, pad: float, img_h: int, img_w: int):
    """Return (x1, y1, x2, y2) with padding, clipped to image bounds."""
    x1 = max(0, int(x - w * pad))
    y1 = max(0, int(y - h * pad))
    x2 = min(img_w, int(x + w + w * pad))
    y2 = min(img_h, int(y + h + h * pad))
    return x1, y1, x2, y2


def _detect_mask(face_crop_bgr: np.ndarray,
                 lower_fraction: float = 0.45,
                 skin_threshold: float = 0.25) -> tuple[bool, float]:
    """
    Detect mask from a face crop using lower-face skin-colour ratio.

    Calibrated on BREATHE data:
      - Participants wearing a face covering: lower-face skin ratio  7–17 %
      - Participants not wearing one:        lower-face skin ratio 31–87 %
    Threshold 0.25 gives clear separation with comfortable margin.

    Returns (mask_detected, skin_ratio).
    """
    h = face_crop_bgr.shape[0]
    lower = face_crop_bgr[int(h * (1 - lower_fraction)):, :]
    if lower.size == 0:
        return False, 0.0

    hsv = cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)
    # Two HSV skin ranges to cover light and dark skin tones
    m1 = cv2.inRange(hsv, np.array([0,   25,  60], np.uint8),
                          np.array([25,  255, 255], np.uint8))
    m2 = cv2.inRange(hsv, np.array([160, 25,  60], np.uint8),
                          np.array([180, 255, 255], np.uint8))
    skin_pixels = int(m1.sum() + m2.sum()) // 255
    total_pixels = lower.shape[0] * lower.shape[1]
    skin_ratio = skin_pixels / total_pixels if total_pixels > 0 else 0.0
    return skin_ratio < skin_threshold, round(skin_ratio, 4)


def _save_upper_crop(bgr: np.ndarray,
                     bx: float, by: float, bw: float, bh: float,
                     upper_fraction: float,
                     pad: float,
                     img_h: int, img_w: int) -> np.ndarray | None:
    """
    Return the upper `upper_fraction` of the face bounding box with padding.
    Captures forehead, eyes, and brows — unaffected by a mask.
    Returns None if the crop is empty.
    """
    upper_h = bh * upper_fraction
    x1, y1, x2, y2 = _padded_crop(bx, by, bw, upper_h, pad, img_h, img_w)
    crop = bgr[y1:y2, x1:x2]
    return crop if crop.size > 0 else None


def _select_face(detections: list[dict], strategy: str) -> tuple[dict, str]:
    """Choose the primary face from multiple detections."""
    if len(detections) == 1:
        return detections[0], "only_face"
    if strategy == "central":
        def dist(d):
            cx = (d["x"] + d["w"] / 2)
            cy = (d["y"] + d["h"] / 2)
            return cx, cy        # return the one closest to centre (not known without img size here)
            # Handled in process_frame
        # fall through to largest for now — caller passes img dims separately
    # largest (default)
    best = max(detections, key=lambda d: d["w"] * d["h"])
    return best, "largest"


def _select_face_central(detections: list[dict], img_h: int, img_w: int) -> tuple[dict, str]:
    """Select face whose bbox centre is closest to the image centre."""
    if len(detections) == 1:
        return detections[0], "only_face"
    cx_img, cy_img = img_w / 2, img_h / 2
    def dist(d):
        fcx = d["x"] + d["w"] / 2
        fcy = d["y"] + d["h"] / 2
        return (fcx - cx_img) ** 2 + (fcy - cy_img) ** 2
    best = min(detections, key=dist)
    return best, "central"


# ---------------------------------------------------------------------------
# Per-frame processor
# ---------------------------------------------------------------------------

def process_frame(
    row: dict,
    crops_root: Path,
    upper_crops_root: Path,
    yunet_det,          # cv2.FaceDetectorYN or None
    haar_det,           # cv2.CascadeClassifier (fallback)
    pad: float,
    overwrite: bool,
    jpeg_quality: int,
    selection_strategy: str,
    mask_skin_threshold: float = 0.25,
    upper_fraction: float = 0.55,
) -> FaceRecord:
    frame_path = Path(row["frame_path"])
    dataset = str(row.get("dataset", "UNKNOWN"))
    subject_id = str(row.get("subject_id", "UNKNOWN"))
    session_id = str(row.get("session_id", "UNKNOWN"))
    task_id = str(row.get("task_id", ""))
    video_path = str(row.get("video_path", row.get("original_video_path", "")))
    sampled_num = int(row.get("sampled_frame_number", 0))
    timestamp = float(row.get("timestamp_sec", 0.0))
    video_stem = Path(video_path).stem if video_path else "unknown"

    rec = FaceRecord(
        dataset=dataset,
        subject_id=subject_id,
        session_id=session_id,
        task_id=task_id,
        original_video_path=video_path,
        frame_path=str(frame_path),
        timestamp_sec=timestamp,
    )

    crop_name = f"face_{sampled_num:06d}_t{timestamp:07.2f}.jpg"
    upper_name = f"upper_{sampled_num:06d}_t{timestamp:07.2f}.jpg"
    crop_dir = _crop_dir(crops_root, dataset, subject_id, session_id, video_stem)
    upper_dir = _crop_dir(upper_crops_root, dataset, subject_id, session_id, video_stem)
    crop_path = crop_dir / crop_name
    upper_path = upper_dir / upper_name
    rec.face_crop_path = str(crop_path)
    rec.upper_crop_path = str(upper_path)

    if not frame_path.is_file():
        rec.error_message = f"Frame not found: {frame_path}"
        return rec

    if crop_path.exists() and upper_path.exists() and not overwrite:
        rec.face_detected = True
        rec.crop_success = True
        rec.upper_crop_success = True
        rec.selected_face_rule = "cached"
        return rec

    try:
        bgr = cv2.imread(str(frame_path))
        if bgr is None:
            raise IOError(f"cv2.imread returned None")
        img_h, img_w = bgr.shape[:2]
    except Exception as exc:
        rec.error_message = f"Image read error: {exc}"
        return rec

    # Run detection
    try:
        if yunet_det is not None:
            detections = detect_yunet(yunet_det, bgr)
        else:
            detections = detect_haar(haar_det, bgr)
    except Exception as exc:
        rec.error_message = f"Detector error: {exc}"
        return rec

    if not detections:
        rec.face_detected = False
        rec.selected_face_rule = "none"
        return rec

    rec.face_detected = True
    rec.multiple_faces_detected = len(detections) > 1

    # Select primary face
    if selection_strategy == "central":
        best, rule = _select_face_central(detections, img_h, img_w)
    else:
        best, rule = _select_face(detections, strategy="largest")

    rec.selected_face_rule = rule
    rec.detection_confidence = round(best["confidence"], 4)
    rec.bbox_x = round(best["x"], 2)
    rec.bbox_y = round(best["y"], 2)
    rec.bbox_w = round(best["w"], 2)
    rec.bbox_h = round(best["h"], 2)
    rec.face_area_ratio = round((best["w"] * best["h"]) / (img_w * img_h), 6)

    # Full-face crop with padding
    try:
        x1, y1, x2, y2 = _padded_crop(best["x"], best["y"], best["w"], best["h"],
                                        pad, img_h, img_w)
        crop = bgr[y1:y2, x1:x2]
        if crop.size == 0:
            raise ValueError(f"Empty crop region [{x1}:{x2}, {y1}:{y2}]")
        ok = cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        rec.crop_success = bool(ok)
        if not ok:
            rec.error_message = "cv2.imwrite returned False"
    except Exception as exc:
        rec.error_message = f"Crop error: {exc}"
        rec.crop_success = False

    # Mask detection on the full-face crop
    if rec.crop_success:
        try:
            full_crop = cv2.imread(str(crop_path))
            if full_crop is not None:
                is_masked, skin_ratio = _detect_mask(
                    full_crop,
                    lower_fraction=0.45,
                    skin_threshold=mask_skin_threshold,
                )
                rec.mask_detected = is_masked
                rec.lower_face_skin_ratio = skin_ratio
        except Exception as exc:
            logging.debug(f"Mask detection error: {exc}")

    # Upper face crop (forehead + eyes + brows — unaffected by mask)
    try:
        upper = _save_upper_crop(
            bgr, best["x"], best["y"], best["w"], best["h"],
            upper_fraction, pad, img_h, img_w,
        )
        if upper is not None:
            ok_u = cv2.imwrite(str(upper_path), upper,
                               [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            rec.upper_crop_success = bool(ok_u)
        else:
            rec.upper_crop_success = False
    except Exception as exc:
        rec.upper_crop_success = False
        logging.debug(f"Upper crop error: {exc}")

    return rec


# ---------------------------------------------------------------------------
# Per-video batch processor (used by multiprocessing workers)
# ---------------------------------------------------------------------------

def _process_video_group(
    group_rows: list[dict],
    crops_root: Path,
    upper_crops_root: Path,
    model_path: str | None,
    pad: float,
    overwrite: bool,
    jpeg_quality: int,
    selection_strategy: str,
    score_threshold: float,
    mask_skin_threshold: float,
    upper_fraction: float,
) -> list[FaceRecord]:
    """Process all frames for one video in a single detector context."""
    yunet_det = None
    haar_det = make_haar_detector()
    if model_path and Path(model_path).exists():
        try:
            yunet_det = make_yunet_detector(Path(model_path), score_threshold)
        except Exception as exc:
            logging.warning(f"Failed to load YuNet model: {exc}. Using Haar cascade.")

    records: list[FaceRecord] = []
    for row in group_rows:
        try:
            rec = process_frame(
                row, crops_root, upper_crops_root, yunet_det, haar_det,
                pad, overwrite, jpeg_quality, selection_strategy,
                mask_skin_threshold, upper_fraction,
            )
        except Exception as exc:
            rec = FaceRecord(
                dataset=str(row.get("dataset", "")),
                subject_id=str(row.get("subject_id", "")),
                session_id=str(row.get("session_id", "")),
                task_id=str(row.get("task_id", "")),
                original_video_path=str(row.get("video_path", row.get("original_video_path", ""))),
                frame_path=str(row.get("frame_path", "")),
                error_message=f"Unhandled error: {exc}",
            )
        records.append(rec)
    return records


def _worker(args_tuple):
    (group_rows, crops_root, upper_crops_root, model_path, pad, overwrite,
     jq, strategy, score_thr, mask_thr, upper_frac) = args_tuple
    return _process_video_group(
        group_rows, crops_root, upper_crops_root, model_path, pad, overwrite,
        jq, strategy, score_thr, mask_thr, upper_frac,
    )


# ---------------------------------------------------------------------------
# QC report
# ---------------------------------------------------------------------------

QC_COLS = [
    "dataset", "subject_id", "session_id", "video_path",
    "total_sampled_frames", "detected_face_frames", "face_detection_rate",
    "mean_detection_confidence", "mean_face_area_ratio",
    "multiple_face_frame_count", "crop_success_rate",
    "mask_frame_count", "mask_frame_rate", "mean_lower_face_skin_ratio",
    "recommended_status", "notes",
]


def build_qc_report(df: pd.DataFrame) -> pd.DataFrame:
    groups = df.groupby(["dataset", "subject_id", "session_id", "original_video_path"])
    rows = []
    for (dataset, subj, sess, vpath), grp in groups:
        total = len(grp)
        detected = int(grp["face_detected"].sum())
        det_rate = detected / total if total > 0 else 0.0
        conf_vals = grp.loc[grp["face_detected"], "detection_confidence"]
        mean_conf = float(conf_vals.mean()) if len(conf_vals) > 0 else 0.0
        area_vals = grp.loc[grp["face_detected"], "face_area_ratio"]
        mean_area = float(area_vals.mean()) if len(area_vals) > 0 else 0.0
        multi = int(grp["multiple_faces_detected"].sum())
        crop_ok = int(grp.loc[grp["face_detected"], "crop_success"].sum())
        crop_rate = crop_ok / detected if detected > 0 else 0.0
        mask_count = int(grp["mask_detected"].sum())
        mask_rate = mask_count / detected if detected > 0 else 0.0
        skin_vals = grp.loc[grp["face_detected"], "lower_face_skin_ratio"]
        mean_skin = float(skin_vals.mean()) if len(skin_vals) > 0 else 0.0

        if det_rate >= 0.70:
            status = "PASS"
        elif det_rate >= 0.50:
            status = "REVIEW"
        else:
            status = "EXCLUDE_CANDIDATE"

        rows.append({
            "dataset": dataset,
            "subject_id": subj,
            "session_id": sess,
            "video_path": vpath,
            "total_sampled_frames": total,
            "detected_face_frames": detected,
            "face_detection_rate": round(det_rate, 4),
            "mean_detection_confidence": round(mean_conf, 4),
            "mean_face_area_ratio": round(mean_area, 6),
            "multiple_face_frame_count": multi,
            "crop_success_rate": round(crop_rate, 4),
            "mask_frame_count": mask_count,
            "mask_frame_rate": round(mask_rate, 4),
            "mean_lower_face_skin_ratio": round(mean_skin, 4),
            "recommended_status": status,
            "notes": "",
        })
    return pd.DataFrame(rows, columns=QC_COLS)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

FACE_INDEX_COLS = [
    "dataset", "subject_id", "session_id", "task_id",
    "original_video_path", "frame_path", "face_crop_path", "upper_crop_path",
    "timestamp_sec",
    "face_detected", "detection_confidence",
    "bbox_x", "bbox_y", "bbox_w", "bbox_h",
    "face_area_ratio",
    "multiple_faces_detected", "selected_face_rule",
    "mask_detected", "lower_face_skin_ratio",
    "crop_success", "upper_crop_success", "error_message",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect and crop faces from sampled frames (Step 3)."
    )
    parser.add_argument("--frames_csv", required=True,
                        help="Path to sampled_frames_index.csv from Step 2.")
    parser.add_argument("--output_dir", required=True,
                        help="Root output directory.  Crops go under <output_dir>/face_crops/.")
    parser.add_argument("--model_path", default=None,
                        help="Path to YuNet ONNX model.  Auto-downloaded if not provided.")
    parser.add_argument("--num_workers", type=int, default=1,
                        help="Number of parallel worker processes (default: 1).")
    parser.add_argument("--pad", type=float, default=0.3,
                        help="Fractional padding added to each bbox side (default: 0.3).")
    parser.add_argument("--score_threshold", type=float, default=0.6,
                        help="YuNet detection score threshold (default: 0.6).")
    parser.add_argument("--selection_strategy", default="largest",
                        choices=["largest", "central"],
                        help="Which face to keep when multiple are detected (default: largest).")
    parser.add_argument("--jpeg_quality", type=int, default=95,
                        help="JPEG save quality 0-100 (default: 95).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-run detection even if a crop file already exists.")
    parser.add_argument("--skip_failed_frames", action="store_true",
                        help="Skip rows where extraction_success=False in frames CSV.")
    parser.add_argument("--mask_skin_threshold", type=float, default=0.25,
                        help="Lower-face skin-colour ratio below which a mask is declared "
                             "(default: 0.25; calibrated on BREATHE data).")
    parser.add_argument("--upper_fraction", type=float, default=0.55,
                        help="Fraction of face bbox height kept for the upper-face crop "
                             "(forehead + eyes + brows; default: 0.55).")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    setup_logging(output_dir)

    logging.info(f"Frames CSV        : {args.frames_csv}")
    logging.info(f"Output dir        : {output_dir}")
    logging.info(f"Pad               : {args.pad}")
    logging.info(f"Score threshold   : {args.score_threshold}")
    logging.info(f"Selection strategy: {args.selection_strategy}")
    logging.info(f"Num workers       : {args.num_workers}")
    logging.info(f"Overwrite         : {args.overwrite}")
    logging.info(f"Mask threshold    : {args.mask_skin_threshold}")
    logging.info(f"Upper fraction    : {args.upper_fraction}")

    # Resolve / download YuNet model
    if args.model_path:
        model_path = Path(args.model_path)
        if not model_path.exists():
            logging.error(f"Model not found: {model_path}")
            sys.exit(1)
    else:
        model_path = ensure_yunet_model(output_dir / "models")

    if model_path:
        logging.info(f"Detector          : YuNet ({model_path.name})")
    else:
        logging.warning("Detector          : Haar cascade (YuNet unavailable)")

    df = pd.read_csv(args.frames_csv, dtype=str)
    if args.skip_failed_frames and "extraction_success" in df.columns:
        before = len(df)
        df = df[df["extraction_success"].str.strip().str.lower() == "true"]
        logging.info(f"Skipped {before - len(df)} failed-extraction rows; {len(df)} remain.")

    crops_root = output_dir / "face_crops"
    crops_root.mkdir(parents=True, exist_ok=True)
    upper_crops_root = output_dir / "upper_crops"
    upper_crops_root.mkdir(parents=True, exist_ok=True)

    # Group frames by video path
    vpath_col = "video_path" if "video_path" in df.columns else "original_video_path"
    n_videos = df[vpath_col].nunique()
    n_frames = len(df)
    logging.info(f"Processing {n_frames} frame(s) across {n_videos} video(s) …")

    # Build groups lazily as a generator to avoid holding all 500K rows as dicts at once
    def _iter_video_groups():
        for vpath, grp in df.groupby(vpath_col, sort=False):
            yield vpath, grp.to_dict("records")


    model_path_str = str(model_path) if model_path else None

    # Incremental write to avoid OOM from accumulating all records in memory
    index_csv = output_dir / "face_crops_index.csv"
    first_write = not index_csv.exists() or args.overwrite

    def _flush(recs):
        nonlocal first_write
        if not recs:
            return
        df = pd.DataFrame([vars(r) for r in recs])
        for c in FACE_INDEX_COLS:
            if c not in df.columns:
                df[c] = ""
        df[FACE_INDEX_COLS].to_csv(
            index_csv,
            mode="w" if first_write else "a",
            header=first_write,
            index=False,
        )
        first_write = False

    if args.num_workers > 1:
        with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
            futures = {}
            for vpath, group_rows in _iter_video_groups():
                item = (
                    group_rows, crops_root, upper_crops_root, model_path_str,
                    args.pad, args.overwrite, args.jpeg_quality,
                    args.selection_strategy, args.score_threshold,
                    args.mask_skin_threshold, args.upper_fraction,
                )
                futures[pool.submit(_worker, item)] = vpath
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Videos"):
                vpath = futures[fut]
                try:
                    recs = fut.result()
                    _flush(recs)
                except Exception as exc:
                    logging.error(f"Worker failed for {vpath}: {exc}")
    else:
        yunet_det = None
        haar_det = make_haar_detector()
        if model_path:
            try:
                yunet_det = make_yunet_detector(model_path, args.score_threshold)
            except Exception as exc:
                logging.warning(f"Failed to load YuNet model: {exc}. Using Haar cascade.")

        for vpath, group_rows in tqdm(_iter_video_groups(), total=n_videos, desc="Videos"):
            logging.info(f"  Detecting: {Path(vpath).name}  ({len(group_rows)} frames)")
            recs = []
            for row in group_rows:
                try:
                    rec = process_frame(
                        row, crops_root, upper_crops_root, yunet_det, haar_det,
                        args.pad, args.overwrite, args.jpeg_quality,
                        args.selection_strategy,
                        args.mask_skin_threshold, args.upper_fraction,
                    )
                except Exception as exc:
                    logging.error(f"  Frame error: {exc}", exc_info=True)
                    rec = FaceRecord(
                        dataset=str(row.get("dataset", "")),
                        subject_id=str(row.get("subject_id", "")),
                        session_id=str(row.get("session_id", "")),
                        task_id=str(row.get("task_id", "")),
                        original_video_path=str(row.get("video_path",
                                                         row.get("original_video_path", ""))),
                        frame_path=str(row.get("frame_path", "")),
                        error_message=str(exc),
                    )
                recs.append(rec)
            _flush(recs)
    logging.info(f"Face crops index written → {index_csv}")

    # Read back from disk for QC (avoids keeping all records in memory)
    df_faces = pd.read_csv(index_csv, low_memory=False)
    for bool_col in ("face_detected", "multiple_faces_detected", "crop_success",
                     "mask_detected", "upper_crop_success"):
        if bool_col in df_faces.columns:
            df_faces[bool_col] = df_faces[bool_col].map(
                lambda v: str(v).strip().lower() in ("true", "1", "yes")
            )
    for num_col in ("detection_confidence", "face_area_ratio", "lower_face_skin_ratio"):
        if num_col in df_faces.columns:
            df_faces[num_col] = pd.to_numeric(df_faces[num_col], errors="coerce").fillna(0.0)

    qc_df = build_qc_report(df_faces)
    qc_csv = output_dir / "video_face_qc_report.csv"
    qc_df.to_csv(qc_csv, index=False)
    logging.info(f"QC report written → {qc_csv}")

    n_total = len(df_faces)
    n_det = df_faces["face_detected"].sum() if "face_detected" in df_faces.columns else 0
    n_masked = df_faces["mask_detected"].sum() if "mask_detected" in df_faces.columns else 0
    pct = 100 * n_det / n_total if n_total > 0 else 0.0
    mask_pct = 100 * n_masked / n_det if n_det > 0 else 0.0
    logging.info(f"Detected faces in {n_det}/{n_total} frames ({pct:.1f}%).")
    logging.info(f"Mask detected in {n_masked}/{n_det} face frames ({mask_pct:.1f}%).")
    status_counts = qc_df["recommended_status"].value_counts().to_dict()
    logging.info(f"QC status counts: {status_counts}")
    logging.info("Step 3 complete.")


if __name__ == "__main__":
    main()
