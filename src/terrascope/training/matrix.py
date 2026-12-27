"""Expand a study file into single-run configurations."""

from __future__ import annotations

import itertools
from pathlib import Path

import yaml

from terrascope.utils.config import apply_overrides, load_config


def expand(path: str | Path, tags: list[str] | None = None) -> list[dict]:
    """Configurations ordered by priority, then seed, so partial results stay balanced."""
    path = Path(path)
    plan = yaml.safe_load(path.read_text())
    jobs = []
    for study in plan["studies"]:
        if tags and study["tag"] not in tags:
            continue
        grid = study.get("grid", {})
        fixed = {**plan.get("defaults", {}), **study.get("set", {})}
        for seed in study["seeds"]:
            for values in itertools.product(*grid.values()):
                settings = {
                    **fixed,
                    **dict(zip(grid, values, strict=True)),
                    "seed": seed,
                    "tag": study["tag"],
                }
                config = apply_overrides(
                    load_config(path.parent / study["config"]),
                    [f"{k}={v}" for k, v in settings.items()],
                )
                jobs.append((study["priority"], len(jobs), config))
    return [config for *_, config in sorted(jobs, key=lambda j: j[:2])]
