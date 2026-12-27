"""One folder per run. Every reported number is read back from here."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from terrascope.utils.config import config_hash
from terrascope.utils.paths import models_dir, results_dir


def run_id(config: dict) -> str:
    model = config["model"]
    bands = config["bands"] if isinstance(config["bands"], str) else "custom"
    return "-".join(
        [
            config["task"][:3],
            config["dataset"].split("_")[0],
            model["arch"],
            bands,
            model["init"],
            f"s{config['seed']}",
            config_hash(config),
        ]
    )


class Run:
    def __init__(self, name: str):
        self.id = name
        self.folder = results_dir() / name
        self.models = models_dir() / name

    @classmethod
    def create(cls, config: dict) -> Run:
        run = cls(run_id(config))
        run.folder.mkdir(parents=True, exist_ok=True)
        run.models.mkdir(parents=True, exist_ok=True)
        (run.folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        return run

    @property
    def config(self) -> dict:
        return yaml.safe_load((self.folder / "config.yaml").read_text())

    def read(self, name: str) -> dict | None:
        path = self.folder / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def write(self, name: str, payload: dict) -> None:
        (self.folder / f"{name}.json").write_text(json.dumps(payload, indent=2))

    @property
    def completed(self) -> bool:
        return (self.read("run") or {}).get("status") == "completed"

    @property
    def checkpoint(self) -> Path:
        return self.models / "best.pt"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def all_runs() -> list[Run]:
    if not results_dir().exists():
        return []
    return [Run(p.parent.name) for p in sorted(results_dir().glob("*/run.json"))]


def table(tag: str | None = None) -> pd.DataFrame:
    """One row per completed run, with validation and, where opened, test scores."""
    rows = []
    for run in all_runs():
        info = run.read("run")
        config = run.config
        if info["status"] != "completed" or (tag and config.get("tag") != tag):
            continue
        row = {
            "run_id": run.id,
            "tag": config.get("tag"),
            "task": config["task"],
            "dataset": config["dataset"],
            "split": config["split"],
            "arch": config["model"]["arch"],
            "bands": config["bands"],
            "init": config["model"]["init"],
            "seed": config["seed"],
            "parameters": info["parameters"],
            "train_seconds": info["train_seconds"],
            "device": info["hardware"]["device"],
        }
        for part in ("val", "test"):
            for key, value in ((run.read(part) or {}).get("scores") or {}).items():
                if isinstance(value, (int, float)):
                    row[f"{part}_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)
