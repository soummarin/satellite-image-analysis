"""Locations of data, runs and artifacts. Each can be moved with an environment variable."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    if env := os.environ.get("TERRASCOPE_ROOT"):
        return Path(env).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def _dir(env: str, default: str) -> Path:
    value = os.environ.get(env)
    return Path(value).expanduser().resolve() if value else project_root() / default


def data_dir() -> Path:
    return _dir("TERRASCOPE_DATA", "data")


def raw_dir() -> Path:
    return data_dir() / "raw"


def processed_dir() -> Path:
    return data_dir() / "processed"


def splits_dir() -> Path:
    return project_root() / "data" / "splits"


def results_dir() -> Path:
    return _dir("TERRASCOPE_RESULTS", "experiments/results")


def models_dir() -> Path:
    return _dir("TERRASCOPE_MODELS", "artifacts/models")


def predictions_dir() -> Path:
    return _dir("TERRASCOPE_PREDICTIONS", "artifacts/predictions")
