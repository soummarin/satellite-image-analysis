"""Uncertainty of scores, resampled over places instead of pixels or patches."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def grouped_confusions(truth, pred, groups, classes: int) -> np.ndarray:
    """One confusion matrix per geographic group."""
    from terrascope.evaluation.metrics import confusion

    truth, pred, groups = map(np.asarray, (truth, pred, groups))
    return np.stack(
        [confusion(truth[groups == g], pred[groups == g], classes) for g in np.unique(groups)]
    )


def bootstrap(
    per_group: np.ndarray,
    metric: Callable[[np.ndarray], float],
    repeats: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Interval for a metric, drawing whole groups with replacement."""
    rng = np.random.default_rng(seed)
    n = len(per_group)
    draws = [metric(per_group[rng.integers(0, n, n)].sum(0)) for _ in range(repeats)]
    low, high = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return {"value": metric(per_group.sum(0)), "low": float(low), "high": float(high), "groups": n}


def paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    metric: Callable[[np.ndarray], float],
    repeats: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Interval for metric(b) - metric(a) on the same resampled groups.

    ``a`` and ``b`` are (seeds, groups, C, C). Seeds are resampled too, so the interval covers
    both geography and training noise.
    """
    if a.shape[1] != b.shape[1]:
        raise ValueError("both models must be scored on the same groups")
    rng = np.random.default_rng(seed)
    groups = a.shape[1]

    def average(runs: np.ndarray, seeds: np.ndarray, pick: np.ndarray) -> float:
        return float(np.mean([metric(runs[s][pick].sum(0)) for s in seeds]))

    everything = np.arange(groups)
    point = average(b, np.arange(len(b)), everything) - average(a, np.arange(len(a)), everything)
    draws = []
    for _ in range(repeats):
        pick = rng.integers(0, groups, groups)
        draws.append(
            average(b, rng.integers(0, len(b), len(b)), pick)
            - average(a, rng.integers(0, len(a), len(a)), pick)
        )
    low, high = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return {
        "difference": point,
        "low": float(low),
        "high": float(high),
        "groups": groups,
        "seeds": [len(a), len(b)],
        "conclusive": bool(low > 0 or high < 0),
    }
