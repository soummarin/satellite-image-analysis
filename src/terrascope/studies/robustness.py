"""Uncertainty and cloud robustness of the trained patch classifiers."""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import softmax

from terrascope.data.eurosat import CLASSES, EuroSAT
from terrascope.evaluation.metrics import confusion, scores
from terrascope.preprocessing.clouds import CLOUD_REFLECTANCE, cloud_alpha
from terrascope.studies.classification import spread, tested
from terrascope.training.engine import Normaliser, load_checkpoint
from terrascope.training.registry import Run
from terrascope.uncertainty import estimators as u
from terrascope.utils.runtime import pick_device

ENSEMBLE = (("cls_main", "ensemble_cls"), ("cpu_cls_main", "cpu_ensemble_cls"))
COVERS = (0.0, 0.05, 0.1, 0.2, 0.4)
PASSES = 20


def members(arch: str, bands: str) -> list[Run]:
    """Seeds of one scratch-trained setup, preferring the full study."""
    for tags in ENSEMBLE:
        found = [
            r
            for r in tested(tags)
            if r.checkpoint.exists()
            and (r.config["model"]["arch"], r.config["bands"], r.config["model"]["init"])
            == (arch, bands, "scratch")
        ]
        if found:
            return sorted(found, key=lambda r: r.config["seed"])
    raise FileNotFoundError(f"no trained {arch} with {bands} bands")


@torch.inference_mode()
def _features(run: Run, part: str) -> tuple[torch.nn.Module, torch.Tensor, np.ndarray]:
    """Pooled ResNet features. Dropout sits only in the head, so the body runs once."""
    device = pick_device()
    model, spec = load_checkpoint(run.checkpoint, device)
    data = EuroSAT(run.config["split"], part, tuple(spec["bands"]))
    norm = Normaliser(spec["mean"], spec["std"], device)
    head, model.fc = model.fc, torch.nn.Identity()
    out = [
        model(norm(torch.from_numpy(data.load(np.arange(i, min(i + 256, len(data))))).to(device)))
        for i in range(0, len(data), 256)
    ]
    return head, torch.cat(out), data.labels


def _describe(probs: np.ndarray, labels: np.ndarray, uncertainty: np.ndarray) -> dict:
    predicted = probs.argmax(1)
    correct = predicted == labels
    quality = scores(confusion(labels, predicted, len(CLASSES)))
    return {
        "accuracy": quality["accuracy"],
        "macro_f1": quality["macro_f1"],
        "nll": float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1)).mean()),
        "reliability": u.reliability(probs.max(1), correct),
        "error_auroc": u.error_auroc(uncertainty, correct),
        "risk_coverage": u.risk_coverage(uncertainty, correct),
    }


def uncertainty(arch: str = "resnet18", bands: str = "ms") -> dict:
    """Single model, Monte Carlo dropout and deep ensemble on the same test patches."""
    runs = members(arch, bands)
    single, scaled, dropout, stacked, temperatures = [], [], [], [], []
    torch.manual_seed(0)
    for run in runs:
        head, val, val_labels = _features(run, "val")
        with torch.inference_mode():
            temperature = u.fit_temperature(head(val).cpu().numpy(), val_labels)
            _, test, labels = _features(run, "test")
            logits = head(test).cpu().numpy()
            u.enable_dropout(head)
            samples = np.stack([head(test).softmax(1).cpu().numpy() for _ in range(PASSES)])
        probs = softmax(logits, 1)
        stacked.append(probs)
        temperatures.append(temperature)
        single.append(_describe(probs, labels, u.entropy(probs)))
        cooled = softmax(logits / temperature, 1)
        scaled.append(_describe(cooled, labels, u.entropy(cooled)))
        mean = samples.mean(0)
        dropout.append(_describe(mean, labels, u.entropy(mean)))
    ensemble = np.stack(stacked)
    joint = _describe(ensemble.mean(0), labels, u.entropy(ensemble.mean(0)))
    joint["disagreement_auroc"] = u.error_auroc(
        u.mutual_information(ensemble), ensemble.mean(0).argmax(1) == labels
    )

    def average(rows: list[dict]) -> dict:
        out = {
            k: spread([r[k] for r in rows]) for k in ("accuracy", "macro_f1", "nll", "error_auroc")
        }
        out["ece"] = spread([r["reliability"]["ece"] for r in rows])
        out["aurc"] = spread([r["risk_coverage"]["aurc"] for r in rows])
        return out | {"example": {k: rows[0][k] for k in ("reliability", "risk_coverage")}}

    return {
        "arch": arch,
        "bands": bands,
        "members": len(runs),
        "run_ids": [r.id for r in runs],
        "passes": PASSES,
        "test_samples": len(labels),
        "temperature": spread(temperatures),
        "methods": {
            "single": average(single),
            "temperature_scaled": average(scaled),
            "mc_dropout": average(dropout),
            "ensemble": joint,
        },
    }


def clouds(arch: str = "resnet18") -> dict:
    """Test accuracy and uncertainty under simulated cloud, same clouds for every model."""
    rng = np.random.default_rng(0)
    out = {
        "arch": arch,
        "covers": list(COVERS),
        "bands": {},
        "note": "Simulated clouds: no shadows and no real atmospheric physics.",
    }
    count = len(EuroSAT("spatial_v1", "test", ("B04",)))
    alphas = {c: np.stack([cloud_alpha(64, 64, c, rng) for _ in range(count)]) for c in COVERS if c}
    device = pick_device()
    for bands in ("rgb", "ms"):
        rows = {
            c: {"macro_f1": [], "entropy": [], "error_auroc": [], "confident_errors": []}
            for c in COVERS
        }
        runs = members(arch, bands)[:3]
        for run in runs:
            model, spec = load_checkpoint(run.checkpoint, device)
            data = EuroSAT(run.config["split"], "test", tuple(spec["bands"]))
            norm = Normaliser(spec["mean"], spec["std"], device)
            bright = np.array([CLOUD_REFLECTANCE[b] for b in spec["bands"]], np.float32)[
                None, :, None, None
            ]
            for cover in COVERS:
                probs = []
                for start in range(0, len(data), 256):
                    rows_at = np.arange(start, min(start + 256, len(data)))
                    x = data.load(rows_at)
                    if cover:
                        a = alphas[cover][rows_at][:, None]
                        x = x * (1 - a) + bright * a
                    with torch.inference_mode():
                        probs.append(
                            model(norm(torch.from_numpy(x).to(device))).softmax(1).cpu().numpy()
                        )
                p = np.concatenate(probs)
                predicted, ent = p.argmax(1), u.entropy(p)
                correct = predicted == data.labels
                row = rows[cover]
                row["macro_f1"].append(
                    scores(confusion(data.labels, predicted, len(CLASSES)))["macro_f1"]
                )
                row["entropy"].append(float(ent.mean()))
                row["error_auroc"].append(u.error_auroc(ent, correct))
                row["confident_errors"].append(float((~correct & (p.max(1) > 0.9)).mean()))
        out["bands"][bands] = {
            "run_ids": [r.id for r in runs],
            "results": [
                {"cover": c, **{k: spread(v) for k, v in r.items()}} for c, r in rows.items()
            ],
        }
    return out
