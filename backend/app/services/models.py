"""Trained models found on disk. Nothing is offered unless its checkpoint exists."""

from __future__ import annotations

from collections import OrderedDict
from threading import Lock

import torch

from app.core.errors import ApiError
from app.core.settings import settings
from app.schemas.models import ModelInfo, TaskStatus
from terrascope.inference import Predictor
from terrascope.training.registry import Run, all_runs

HEADLINE = {
    "classification": ("macro_f1", "accuracy"),
    "segmentation": ("miou", "accuracy"),
    "change_detection": ("change_f1", "change_iou"),
}
TASKS = tuple(HEADLINE)
_specs: dict[str, dict] = {}
_cache: OrderedDict[str, Predictor] = OrderedDict()
_lock = Lock()


def _spec(run: Run) -> dict:
    if run.id not in _specs:
        _specs[run.id] = torch.load(run.checkpoint, map_location="cpu", weights_only=True)["spec"]
    return _specs[run.id]


def _info(model_id: str, runs: list[Run]) -> ModelInfo:
    spec = _spec(runs[0])
    results = [r.read("test") for r in runs]
    keys = HEADLINE[spec["task"]]
    test = None
    if all(results):  # an ensemble shows the mean of its members, not an unmeasured score
        test = {k: sum(r["scores"][k] for r in results) / len(results) for k in keys}
    return ModelInfo(
        id=model_id,
        task=spec["task"],
        arch=spec["arch"],
        bands=spec["bands"],
        classes=spec["classes"],
        members=len(runs),
        gsd_m=spec["gsd_m"],
        level=spec["level"],
        dataset=spec["dataset"],
        test=test,
        run_ids=[r.id for r in runs],
    )


def available() -> list[ModelInfo]:
    """Single models, plus an ensemble wherever several seeds of one setup exist."""
    singles, groups = [], {}
    for run in all_runs():
        config = run.config
        # Models trained on the leaky random split exist for comparison only.
        if not (run.completed and run.checkpoint.exists()) or config["split"].startswith("random"):
            continue
        singles.append(_info(run.id, [run]))
        key = (
            config["task"],
            config["dataset"],
            config["model"]["arch"],
            str(config["bands"]),
            config["model"]["init"],
            str(config.get("hold_out")),
            str(config["train"]["limit"]),
        )
        groups.setdefault(key, []).append(run)
    ensembles = [
        _info("ensemble-" + "-".join([k[1], k[2], k[3], k[4]]), runs)
        for k, runs in groups.items()
        if len(runs) > 1
    ]
    # Ranked on validation data. Ranking on the test score would be choosing a model with it.
    return sorted(ensembles + singles, key=_validation, reverse=True)


def _validation(model: ModelInfo) -> tuple[float, int]:
    key = HEADLINE[model.task][0]
    scores = [Run(r).read("val")["scores"][key] for r in model.run_ids]
    return sum(scores) / len(scores), model.members


def status() -> list[TaskStatus]:
    models = available()
    out = []
    for task in TASKS:
        mine = [m for m in models if m.task == task]
        message = (
            f"{len(mine)} models ready"
            if mine
            else "Not trained yet. Train it with scripts/run_matrix.py; no result is shown until "
            "a checkpoint exists."
        )
        out.append(
            TaskStatus(
                task=task, status="ready" if mine else "not_trained", message=message, models=mine
            )
        )
    return out


def load(model_id: str, task: str) -> tuple[ModelInfo, Predictor]:
    mine = [m for m in available() if m.task == task]
    if not mine:
        raise ApiError(
            409, "model_not_trained", f"No {task.replace('_', ' ')} model has been trained yet."
        )
    info = next((m for m in mine if m.id == model_id), None)
    if info is None:
        raise ApiError(
            404, "unknown_model", f"There is no {task.replace('_', ' ')} model called '{model_id}'."
        )
    with _lock:
        if model_id not in _cache:
            _cache[model_id] = Predictor(
                [Run(r).checkpoint for r in info.run_ids], settings().device
            )
        _cache.move_to_end(model_id)
        while len(_cache) > settings().cached_models:
            _cache.popitem(last=False)
        return info, _cache[model_id]
