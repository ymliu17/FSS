#!/usr/bin/env python3
"""Stage 1 -- build the 2,208 candidate multiscale facial features.

Aggregates py-feat action-unit estimates from 120-second training-session windows
up to the participant level:

    frame -> 120 s window -> session -> participant

giving 4 across-session aggregations x 12 session-level statistics x 23 channels
(20 action units + 3 head-pose) x 2 window-level statistics = 2,208 candidate
participant-level features.

This stage requires the restricted window-level facial data and will fail with an
explicit error naming the missing file and its schema if they are absent. It is
the only stage that touches the raw recording pipeline; stages 2-14 operate on its
output. Most users reproducing the paper will already have the participant-level
feature table and can start at stage 2.

This script is a thin command-line front end over
``facial_signature.feature_construction``, which holds the implementation. It
replaces four single-line shim scripts that each hard-coded one subcommand.

Usage
-----
    python scripts/01_build_features.py windows      --config config/paths.yaml
    python scripts/01_build_features.py sessions     --config config/paths.yaml
    python scripts/01_build_features.py participants --config config/paths.yaml
    python scripts/01_build_features.py all          --config config/paths.yaml

Any additional arguments are forwarded unchanged to the underlying pipeline.
"""

from __future__ import annotations

import sys

from facial_signature.runtime import start_run

#: public stage name -> underlying pipeline subcommand
STAGES: dict[str, str] = {
    "windows": "build-window-dataset",
    "sessions": "session-features",
    "participants": "subject-signatures",
    "report": "report",
}
#: Order used by the ``all`` stage; each depends on the previous one.
ORDER: tuple[str, ...] = ("windows", "sessions", "participants")


def _usage() -> str:
    return (
        f"usage: 01_build_features.py {{{'|'.join([*STAGES, 'all'])}}} [pipeline args]\n\n"
        "  windows       build the window-level dataset from per-frame AU estimates\n"
        "  sessions      aggregate windows to session-level statistics\n"
        "  participants  aggregate sessions to the 2,208 participant-level features\n"
        "  report        regenerate the feature dictionary and missingness summaries\n"
        "  all           run windows, sessions and participants in order\n"
    )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage())
        return 0 if argv else 2
    stage, rest = argv[0], argv[1:]
    if stage not in STAGES and stage != "all":
        print(f"error: unknown stage {stage!r}\n\n{_usage()}", file=sys.stderr)
        return 2

    run = start_run(__file__, argv=rest)
    from facial_signature.feature_construction import main as pipeline_main

    stages = ORDER if stage == "all" else (stage,)
    for s in stages:
        subcommand = STAGES[s]
        print(f"\n=== 01_build_features: {s} ({subcommand}) ===", flush=True)
        rc = pipeline_main([subcommand, *rest])
        if rc:
            print(f"error: stage {s!r} failed with exit code {rc}", file=sys.stderr)
            return int(rc)
    run.note_output("see the pipeline's own logging for the files written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
