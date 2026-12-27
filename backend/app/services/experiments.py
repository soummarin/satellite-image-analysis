"""Stored experiment results, passed through without editing."""

from __future__ import annotations

import json

from app.core.errors import not_found
from terrascope.training.registry import Run, table
from terrascope.utils.paths import results_dir


def runs() -> list[dict]:
    frame = table()
    return [] if frame.empty else json.loads(frame.to_json(orient="records"))


def run(run_id: str) -> dict:
    found = Run(run_id)
    if "/" in run_id or ".." in run_id or found.read("run") is None:
        raise not_found("The run")
    return {
        "run_id": run_id,
        "config": found.config,
        **{k: found.read(k) for k in ("run", "history", "val", "test")},
    }


def summaries() -> dict:
    """Study summaries written by scripts/analyse.py."""
    folder = results_dir().parent / "summaries"
    return {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
