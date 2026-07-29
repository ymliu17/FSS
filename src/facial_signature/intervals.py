"""Rebuilding participant signatures from window-level data over session intervals.

Used by the early-course analyses (first 25%, first 50%, full course) and by the
task-robustness analyses. This is a **different feature construction** from the
precomputed participant-level table used by the primary analysis: features are
recomputed from windows for whatever subset of sessions or tasks is in scope, and
the resulting sample size can differ (BREATHE full course n=88 versus n=87 for the
primary fixed-signature analysis).

The two helpers below existed as byte-identical copies in the early-course and
external-validation scripts. They are consolidated here so a single definition
serves both, which is what the original duplicated code already did numerically.
"""

from __future__ import annotations

import math

import pandas as pd

from facial_signature.core import WF, session_stats, subject_stats


def cut_sessions(windows: pd.DataFrame, kind: str, param) -> pd.DataFrame:
    """Restrict window-level data to a subset of each participant's sessions.

    Parameters
    ----------
    windows
        Window-level table with ``subject_id`` and ``session_number`` columns.
    kind
        ``"pct"`` to keep the first ``param`` fraction of each participant's
        sessions, or ``"range"`` to keep an inclusive ``(low, high)`` session range.
    param
        A fraction in (0, 1] for ``"pct"``, or a ``(low, high)`` tuple for ``"range"``.

    Notes
    -----
    The per-participant cutoff is ``max(1, ceil(param * n_sessions))``, so every
    participant contributes at least one session even at the smallest fraction.
    The cutoff is computed per participant, not globally, because participants
    completed different numbers of sessions.
    """
    if kind == "range":
        low, high = param
        return windows[(windows["session_number"] >= low)
                       & (windows["session_number"] <= high)].copy()
    if kind != "pct":
        raise ValueError(f"kind must be 'pct' or 'range', got {kind!r}")
    win = windows.copy()
    per_subject_max = win.groupby("subject_id")["session_number"].max()
    win["_cutoff"] = win["subject_id"].map(per_subject_max).apply(
        lambda m: max(1, math.ceil(param * m))
    )
    return win[win["session_number"] <= win["_cutoff"]].drop(columns=["_cutoff"])


def signature_from_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """Aggregate window -> session -> participant to rebuild the feature table.

    Returns an empty frame when no windows survive the preceding cut, so callers
    can detect an empty interval rather than raising.
    """
    win = windows.sort_values(
        ["subject_id", "session_number", "task_idx", "window_idx_in_task"]
    )
    sessions = pd.DataFrame(
        [session_stats(g, WF) for _, g in win.groupby(["subject_id", "session_number"])]
    )
    if sessions.empty:
        return pd.DataFrame()
    cols = [c for c in sessions.columns if c not in ("subject_id", "session_number")]
    return pd.DataFrame(
        [subject_stats(g, cols) for _, g in sessions.groupby("subject_id")]
    )


def merge_psopt_labels(signatures: pd.DataFrame) -> pd.DataFrame:
    """Attach PSOPT outcomes and keep only recordings passing the strict-usability flag."""
    from facial_signature.core import PSOPT_LABELS

    labels = pd.read_csv(PSOPT_LABELS)
    labels["subject_id"] = labels["subject_id"].astype(str)
    sig = signatures.copy()
    sig["subject_id"] = sig["subject_id"].astype(str)
    merged = sig.merge(
        labels[["subject_id", "ef_change", "ef_responder", "usable_strict"]],
        on="subject_id", how="inner",
    )
    kept = merged[merged["usable_strict"] == True].reset_index(drop=True)  # noqa: E712
    dropped = len(merged) - len(kept)
    if dropped:
        print(f"    [psopt] {dropped} participant(s) excluded by usable_strict=False "
              f"({len(kept)} retained).")
    return kept


__all__ = ["cut_sessions", "signature_from_windows", "merge_psopt_labels"]
