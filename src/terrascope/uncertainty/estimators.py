"""Monte Carlo dropout, deep ensembles, calibration and selective prediction."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def enable_dropout(model: nn.Module) -> int:
    """Eval mode everywhere except dropout. Returns how many dropout layers are active."""
    model.eval()
    count = 0
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d)) and module.p > 0:
            module.train()
            count += 1
    return count


@torch.inference_mode()
def mc_dropout(model: nn.Module, inputs: tuple[torch.Tensor, ...], passes: int = 20):
    """(passes, B, C, ...) class probabilities."""
    if enable_dropout(model) == 0:
        raise ValueError("this model has no active dropout layer")
    samples = torch.stack([model(*inputs).softmax(1) for _ in range(passes)])
    model.eval()
    return samples


def entropy(probs: np.ndarray, axis: int = 1) -> np.ndarray:
    """Predictive entropy scaled to 0..1."""
    p = np.clip(probs, 1e-12, 1)
    return -(p * np.log(p)).sum(axis) / np.log(probs.shape[axis])


def mutual_information(samples: np.ndarray) -> np.ndarray:
    """Disagreement between members for (members, N, C, ...) probabilities, scaled to 0..1."""
    return np.clip(entropy(samples.mean(0)) - np.mean([entropy(s) for s in samples], axis=0), 0, 1)


def reliability(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> dict:
    """Reliability diagram and expected calibration error."""
    confidence, correct = np.ravel(confidence), np.ravel(correct).astype(float)
    which = np.clip((confidence * bins).astype(int), 0, bins - 1)
    count = np.bincount(which, minlength=bins)
    conf = np.bincount(which, confidence, bins) / np.maximum(count, 1)
    acc = np.bincount(which, correct, bins) / np.maximum(count, 1)
    ece = float((np.abs(conf - acc) * count).sum() / max(count.sum(), 1))
    return {
        "ece": ece,
        "count": count.tolist(),
        "confidence": conf.tolist(),
        "accuracy": acc.tolist(),
    }


def risk_coverage(uncertainty: np.ndarray, correct: np.ndarray, points: int = 50) -> dict:
    """Error rate as the most uncertain predictions are rejected. AURC: lower is better."""
    order = np.argsort(np.ravel(uncertainty), kind="stable")
    wrong = 1 - np.ravel(correct)[order].astype(float)
    n = len(wrong)
    risk = np.cumsum(wrong) / np.arange(1, n + 1)
    at = np.unique(np.linspace(max(1, n // points), n, points).astype(int)) - 1
    return {
        "coverage": ((at + 1) / n).tolist(),
        "risk": risk[at].tolist(),
        "aurc": float(risk.mean()),
    }


def error_auroc(uncertainty: np.ndarray, correct: np.ndarray) -> float:
    """Chance that a wrong prediction is more uncertain than a right one."""
    from scipy.stats import rankdata

    wrong = ~np.ravel(correct).astype(bool)
    n_wrong, n_right = int(wrong.sum()), int((~wrong).sum())
    if not n_wrong or not n_right:
        return float("nan")
    ranks = rankdata(np.ravel(uncertainty))
    return float((ranks[wrong].sum() - n_wrong * (n_wrong + 1) / 2) / (n_wrong * n_right))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature that minimises validation loss. Never fit this on test data."""
    from scipy.optimize import minimize_scalar
    from scipy.special import log_softmax

    rows = np.arange(len(labels))

    def loss(log_t: float) -> float:
        return float(-log_softmax(logits / np.exp(log_t), axis=1)[rows, labels].mean())

    return float(np.exp(minimize_scalar(loss, bounds=(-3, 3), method="bounded").x))
