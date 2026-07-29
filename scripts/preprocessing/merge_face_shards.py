#!/usr/bin/env python3
"""
Merge face_frames_120s_shard*.csv into face_frames_120s.csv.
Run after all workers finish.

Usage:
  python merge_face_shards.py --output_dir data/processed/BREATHE --n_workers 4
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import argparse
from pathlib import Path
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n_workers",  type=int, required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    out_csv    = output_dir / "face_frames_120s.csv"

    shards = []
    for i in range(args.n_workers):
        shard_csv = output_dir / f"face_frames_120s_shard{i}.csv"
        if not shard_csv.exists():
            print(f"WARNING: shard {i} not found: {shard_csv}")
            continue
        df = pd.read_csv(shard_csv, low_memory=False)
        print(f"  shard{i}: {len(df):,} rows, {df['subject_id'].nunique()} subjects")
        shards.append(df)

    if not shards:
        print("No shards found.")
        return

    merged = pd.concat(shards, ignore_index=True)
    merged = merged.sort_values(
        ["subject_id", "session_id", "task_idx", "window_idx_in_task", "frame_idx_in_window"]
    ).reset_index(drop=True)

    merged.to_csv(out_csv, index=False)
    print(f"\nMerged {len(merged):,} rows → {out_csv}")
    print(f"Subjects: {merged['subject_id'].nunique()}")

if __name__ == "__main__":
    main()
