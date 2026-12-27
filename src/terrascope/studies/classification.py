"""Classification comparisons on the spatial test set."""

from __future__ import annotations

import numpy as np
import pandas as pd

from terrascope.data.eurosat import CLASSES
from terrascope.data.splits import blocks
from terrascope.evaluation.metrics import scores
from terrascope.evaluation.stats import grouped_confusions, paired_bootstrap
from terrascope.training.registry import Run, all_runs
from terrascope.utils.paths import processed_dir, splits_dir

MAIN = ("cls_main", "cpu_cls_main")
LEAKAGE = ("cls_leakage", "cpu_cls_leakage")
PRETRAINED = ("cls_pretrained",)


def macro_f1(matrix: np.ndarray) -> float:
    return scores(matrix)["macro_f1"]


def tested(tags: tuple[str, ...]) -> list[Run]:
    """Finished runs of a study whose test split has been scored."""
    return [r for r in all_runs() if r.config.get("tag") in tags and r.completed and r.read("test")]


def by_setup(runs: list[Run]) -> dict[tuple[str, str, str], list[Run]]:
    groups: dict[tuple[str, str, str], list[Run]] = {}
    for run in runs:
        c = run.config
        groups.setdefault((c["model"]["arch"], c["bands"], c["model"]["init"]), []).append(run)
    return {k: sorted(v, key=lambda r: r.config["seed"]) for k, v in sorted(groups.items())}


def matrices(runs: list[Run]) -> np.ndarray:
    """(seeds, groups, C, C) confusion counts, checking that the groups line up."""
    loaded = [np.load(r.folder / "test_arrays.npz") for r in runs]
    if any(not np.array_equal(loaded[0]["groups"], x["groups"]) for x in loaded):
        raise ValueError("runs were scored on different groups")
    return np.stack([x["per_group"] for x in loaded])


def spread(values: list[float]) -> dict:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "values": [round(v, 5) for v in values],
    }


def _test(run: Run, key: str) -> float:
    return run.read("test")["scores"][key]


def summarise() -> dict:
    full = tested(MAIN[:1])
    runs = full or tested(MAIN[1:])
    if not runs:
        raise FileNotFoundError("no tested classification runs; run scripts/run_matrix.py first")
    groups = by_setup(runs + tested(PRETRAINED))
    models = []
    for (arch, bands, init), members in groups.items():
        info = members[0].read("run")
        total = matrices(members).sum((0, 1))
        per_class = scores(total, CLASSES)["per_class"]
        models.append(
            {
                "arch": arch,
                "bands": bands,
                "init": init,
                "seeds": len(members),
                "run_ids": [r.id for r in members],
                "parameters": info["parameters"],
                "train_samples": info["train_samples"],
                "checkpoint_mb": info["checkpoint_mb"],
                **{
                    k: spread([_test(r, k) for r in members])
                    for k in (
                        "accuracy",
                        "macro_precision",
                        "macro_recall",
                        "macro_f1",
                        "weighted_f1",
                    )
                },
                "per_class_f1": {c: round(v["f1"], 4) for c, v in per_class.items()},
                "confusion": total.astype(int).tolist(),
            }
        )
    comparisons = []

    def compare(question: str, a: tuple, b: tuple) -> None:
        if a in groups and b in groups:
            comparisons.append(
                {
                    "question": question,
                    "from": "/".join(a),
                    "to": "/".join(b),
                    **paired_bootstrap(matrices(groups[a]), matrices(groups[b]), macro_f1),
                }
            )

    for init in ("scratch", "ssl4eo"):
        for arch in ("small_cnn", "resnet18", "efficientnet_b0"):
            compare("bands", (arch, "rgb", init), (arch, "ms", init))
    for bands in ("rgb", "ms"):
        compare("architecture", ("small_cnn", bands, "scratch"), ("resnet18", bands, "scratch"))
        compare(
            "architecture", ("small_cnn", bands, "scratch"), ("efficientnet_b0", bands, "scratch")
        )
        compare(
            "architecture", ("resnet18", bands, "scratch"), ("efficientnet_b0", bands, "scratch")
        )
        compare("pretraining", ("resnet18", bands, "scratch"), ("resnet18", bands, "ssl4eo"))
    result = {
        "scope": "full" if full else "reduced",
        "classes": CLASSES,
        "train_samples": runs[0].read("run")["train_samples"],
        "epochs": runs[0].config["train"]["epochs"],
        "test_samples": runs[0].read("test")["samples"],
        "test_blocks": runs[0].read("test")["groups"],
        "models": models,
        "comparisons": comparisons,
    }
    leaky = tested(LEAKAGE[:1] if full else LEAKAGE[1:])
    fair = groups.get(("resnet18", "ms", "scratch"))
    if leaky and fair:
        result["leakage"] = {
            split: {k: spread([_test(r, k) for r in members]) for k in ("accuracy", "macro_f1")}
            | {"run_ids": [r.id for r in members]}
            for split, members in (("spatial", fair), ("random", leaky))
        }
    return result


def shared_patches() -> dict:
    """Random against spatial split on the test patches that both splits share.

    The headline scores of the two splits come from different test sets. This re-reads the stored
    predictions of the same runs, on identical patches. It trains and predicts nothing.
    """
    runs = {split: tested(tags[1:]) for split, tags in (("spatial", MAIN), ("random", LEAKAGE))}
    runs["spatial"] = [
        r
        for r in runs["spatial"]
        if (r.config["model"]["arch"], r.config["bands"]) == ("resnet18", "ms")
    ]
    if not all(runs.values()):
        raise FileNotFoundError("stored runs of both splits")
    index = pd.read_csv(processed_dir() / "eurosat_ms" / "index.csv")
    part = {
        split: pd.read_csv(splits_dir() / f"eurosat_{split}_v1.csv")["split"].eq("test").to_numpy()
        for split in runs
    }
    shared = part["spatial"] & part["random"]
    places = blocks(index[shared])
    labels = index.loc[shared, "label"].to_numpy()
    counts, scored = {}, {}
    for split, members in runs.items():
        inside = shared[part[split]]  # stored predictions follow the order of the split file
        per_seed = []
        for run in sorted(members, key=lambda r: r.config["seed"]):
            stored = np.load(run.folder / "test_arrays.npz")
            if not np.array_equal(stored["labels"][inside], labels):
                raise ValueError(f"{run.id}: stored labels do not match the split file")
            predicted = stored["logits"][inside].argmax(1)
            per_seed.append(grouped_confusions(labels, predicted, places, len(CLASSES)))
        counts[split] = np.stack(per_seed)
        scored[split] = spread([macro_f1(c.sum(0)) for c in counts[split]])
    return {
        "kind": "re-analysis of stored predictions; no new training or inference",
        "arch": "resnet18",
        "bands": "ms",
        "patches": int(shared.sum()),
        "macro_f1": scored,
        "random_minus_spatial": paired_bootstrap(counts["spatial"], counts["random"], macro_f1),
        "run_ids": {split: [r.id for r in members] for split, members in runs.items()},
    }
