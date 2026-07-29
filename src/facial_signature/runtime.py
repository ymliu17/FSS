"""Run-time bookkeeping shared by every executable script.

:func:`start_run` is called once at the top of each script in ``scripts/``. It

* parses the standard ``--config`` / ``--output-dir`` / ``--seed`` arguments,
* fixes the random seed (default 42),
* creates the output directory,
* and writes a run record naming the script, configuration, resolved inputs,
  software versions, seed, and wall-clock duration.

It deliberately performs no analysis. Its only effect on results is fixing the
seed, which the original analyses already fixed to the same value.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_SEED = 42


def _versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "statsmodels", "matplotlib", "feat"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "not installed"
    return out


class RunRecord:
    """Handle returned by :func:`start_run`; records inputs and outputs."""

    def __init__(self, script: Path, args: argparse.Namespace) -> None:
        self.script = script
        self.args = args
        self.seed = args.seed
        self.started = time.time()
        self.inputs: list[str] = []
        self.outputs: list[str] = []
        self._log_dir: Path | None = None

    def note_input(self, path: str | Path) -> None:
        self.inputs.append(str(path))

    def note_output(self, path: str | Path) -> None:
        self.outputs.append(str(path))

    def _write(self) -> None:
        try:
            from .config import load_config, output_root
            cfg = load_config(self.args.config)
            log_dir = Path(self.args.output_dir or output_root(cfg)) / "_runs"
            cfg_file = cfg["_config_file"]
        except Exception:
            log_dir = Path(self.args.output_dir or ".") / "_runs"
            cfg_file = str(self.args.config) if self.args.config else "unresolved"
        log_dir.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "script": self.script.name,
            "config_file": cfg_file,
            "seed": self.seed,
            "started_unix": self.started,
            "duration_seconds": round(time.time() - self.started, 3),
            "argv": sys.argv[1:],
            "inputs": sorted(set(self.inputs)),
            "outputs": sorted(set(self.outputs)),
            "versions": _versions(),
        }
        target = log_dir / f"{self.script.stem}.run.json"
        target.write_text(json.dumps(record, indent=2, sort_keys=True))


def start_run(script_file: str | Path, *, argv: list[str] | None = None) -> RunRecord:
    """Parse standard arguments, seed the RNGs, and begin a run record."""
    script = Path(script_file)
    parser = argparse.ArgumentParser(
        prog=script.name,
        description=(
            f"{script.name} — part of the facial-signature analysis. "
            "See docs/analysis_workflow.md for the intended execution order."
        ),
    )
    parser.add_argument("--config", default=None, metavar="PATH",
                        help="path configuration (default: config/paths.yaml)")
    parser.add_argument("--output-dir", default=None, metavar="PATH",
                        help="override the working output directory")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, metavar="N",
                        help=f"random seed (default: {DEFAULT_SEED})")
    # Unknown arguments are ignored so that scripts retaining their own
    # argument handling keep working unchanged.
    args, _unknown = parser.parse_known_args(argv)

    random.seed(args.seed)
    os.environ.setdefault("PYTHONHASHSEED", str(args.seed))
    try:
        import numpy as np
        np.random.seed(args.seed)
    except Exception:
        pass

    if args.config:
        os.environ["FACIAL_SIGNATURE_CONFIG"] = str(args.config)

    run = RunRecord(script, args)
    atexit.register(run._write)
    return run
