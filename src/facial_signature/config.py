"""Configuration and path resolution for the facial-signature analysis.

All restricted input locations and all output locations are resolved here, so that
no analysis module contains a user-specific absolute path. Resolution order:

1. an explicit path passed to :func:`load_config`
2. the ``FACIAL_SIGNATURE_CONFIG`` environment variable
3. ``config/paths.yaml`` relative to the repository root
4. ``config/paths.example.yaml`` (template; will not contain real data)

The repository root is located by walking up from this file until a directory
containing ``config/`` is found, so the package works from any working directory.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

#: Keys that must be present in the ``inputs`` block of the configuration.
REQUIRED_INPUT_KEYS: tuple[str, ...] = (
    "breathe_signatures",
    "breathe_windows",
    "psopt_signatures",
    "psopt_windows",
    "ef_labels",
    "em_labels",
    "psopt_labels",
    "breathe_merged",
)


class ConfigError(RuntimeError):
    """Raised when configuration is missing, malformed, or points nowhere."""


class MissingRestrictedInputError(FileNotFoundError):
    """Raised when a required restricted input file is not present on disk."""


@lru_cache(maxsize=1)
def repo_root() -> Path:
    """Return the repository root (the directory that contains ``config/``)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config").is_dir():
            return parent
    raise ConfigError(
        "Could not locate the repository root: no parent of "
        f"{here} contains a 'config' directory."
    )


def _config_path(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise ConfigError(f"Configuration file not found: {p}")
        return p
    env = os.environ.get("FACIAL_SIGNATURE_CONFIG")
    if env:
        p = Path(env).expanduser()
        if not p.is_file():
            raise ConfigError(
                f"FACIAL_SIGNATURE_CONFIG points to a file that does not exist: {p}"
            )
        return p
    root = repo_root()
    for candidate in (root / "config" / "paths.yaml",
                      root / "config" / "paths.example.yaml"):
        if candidate.is_file():
            return candidate
    raise ConfigError(
        f"No configuration found. Copy {root / 'config' / 'paths.example.yaml'} to "
        f"{root / 'config' / 'paths.yaml'} and fill in your restricted-data locations."
    )


@lru_cache(maxsize=8)
def load_config(explicit: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the path configuration."""
    path = _config_path(explicit)
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path} did not parse to a mapping.")
    cfg["_config_file"] = str(path)
    for block in ("data_root", "inputs", "outputs"):
        if block not in cfg:
            raise ConfigError(f"{path} is missing the required '{block}' block.")
    missing = [k for k in REQUIRED_INPUT_KEYS if k not in cfg["inputs"]]
    if missing:
        raise ConfigError(
            f"{path} is missing these required inputs: {', '.join(missing)}"
        )
    return cfg


def _resolve(value: str, base: Path) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (base / p)


def data_root(cfg: dict[str, Any] | None = None) -> Path:
    """Root directory beneath which the restricted study data live."""
    cfg = cfg or load_config()
    return _resolve(cfg["data_root"], repo_root())


def output_root(cfg: dict[str, Any] | None = None) -> Path:
    """Working directory for generated analysis outputs. Created if absent."""
    cfg = cfg or load_config()
    out = _resolve(cfg["outputs"]["working_dir"], repo_root())
    out.mkdir(parents=True, exist_ok=True)
    return out


def input_path(key: str, cfg: dict[str, Any] | None = None, *,
               require: bool = False) -> Path:
    """Resolve a named restricted input.

    Parameters
    ----------
    key
        One of :data:`REQUIRED_INPUT_KEYS`.
    require
        When True, raise :class:`MissingRestrictedInputError` if the file is
        absent, naming the schema that describes it. Analyses that genuinely
        need the file should pass ``require=True`` so that a missing input
        fails loudly rather than silently producing an empty result.
    """
    cfg = cfg or load_config()
    if key not in cfg["inputs"]:
        raise ConfigError(
            f"'{key}' is not defined in the inputs block of {cfg['_config_file']}."
        )
    path = _resolve(cfg["inputs"][key], data_root(cfg))
    if require and not path.is_file():
        schema = repo_root() / "data" / "schemas" / f"{key}.schema.yaml"
        raise MissingRestrictedInputError(
            f"Required restricted input '{key}' was not found at:\n    {path}\n\n"
            f"This file contains participant-level study data and is NOT distributed "
            f"with this repository.\n"
            f"Its required columns and dtypes are documented in:\n    {schema}\n"
            f"Authorised users should place the real file at the path above, or edit "
            f"'inputs.{key}' in:\n    {cfg['_config_file']}\n"
            f"See docs/privacy_and_data_access.md for the data-access procedure."
        )
    return path


def analysis_settings(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load ``config/analysis_config.yaml`` (seed, K, thresholds, permutations)."""
    path = repo_root() / "config" / "analysis_config.yaml"
    if not path.is_file():
        raise ConfigError(f"Analysis configuration not found: {path}")
    with open(path) as fh:
        return yaml.safe_load(fh) or {}
