"""YAML configuration with inheritance and command-line overrides."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def merge(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    path = Path(path)
    config = yaml.safe_load(path.read_text()) or {}
    if parent := config.pop("extends", None):
        config = merge(load_config(path.parent / parent), config)
    return apply_overrides(config, overrides or [])


def apply_overrides(config: dict, overrides: list[str]) -> dict:
    """Apply ``a.b=value`` strings. Unknown keys are refused, so typos do not pass silently."""
    config = copy.deepcopy(config)
    for item in overrides:
        dotted, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} must look like key=value")
        *parents, leaf = dotted.split(".")
        node: Any = config
        for name in parents:
            node = node[name]
        if leaf not in node:
            raise KeyError(f"unknown setting {dotted!r}")
        node[leaf] = yaml.safe_load(raw)
    return config


# Settings that change speed or logging but not the experiment itself.
_NOT_IDENTITY = {"device", "num_workers", "amp"}


def config_hash(config: dict) -> str:
    slim = {k: v for k, v in config.items() if k not in _NOT_IDENTITY}
    if "train" in slim:
        slim["train"] = {k: v for k, v in slim["train"].items() if k not in _NOT_IDENTITY}
    return hashlib.sha256(json.dumps(slim, sort_keys=True).encode()).hexdigest()[:8]
