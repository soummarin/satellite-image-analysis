"""Classical baseline: change vector magnitude with a threshold."""

from __future__ import annotations

import numpy as np


def match_radiometry(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Shift and scale each band of ``after`` to the median and spread of ``before``.

    Removes scene-wide differences in haze and sun angle, which are not land-cover change.
    """
    out = np.empty_like(after, dtype=np.float32)
    for i, (b, a) in enumerate(zip(before, after, strict=True)):
        (b25, b50, b75), (a25, a50, a75) = (np.percentile(x, (25, 50, 75)) for x in (b, a))
        out[i] = (a - a50) * ((b75 - b25) / max(a75 - a25, 1e-6)) + b50
    return out


def change_magnitude(before: np.ndarray, after: np.ndarray, match: bool = True) -> np.ndarray:
    """Per-pixel length of the spectral change vector for (C, H, W) reflectance."""
    if match:
        after = match_radiometry(before, after)
    return np.sqrt(((after.astype(np.float32) - before) ** 2).mean(0))


def otsu(values: np.ndarray, bins: int = 256) -> float:
    """Threshold that best separates two groups, with no labels."""
    count, edges = np.histogram(values, bins)
    centre = (edges[:-1] + edges[1:]) / 2
    left = np.cumsum(count)
    right = left[-1] - left
    mean_left = np.cumsum(count * centre) / np.maximum(left, 1)
    mean_right = (np.sum(count * centre) - np.cumsum(count * centre)) / np.maximum(right, 1)
    return float(centre[np.argmax(left * right * (mean_left - mean_right) ** 2)])


def best_threshold(magnitudes: list[np.ndarray], truths: list[np.ndarray], steps: int = 200):
    """Threshold with the highest change F1 on validation scenes, and that F1."""
    values = np.concatenate([m.ravel() for m in magnitudes])
    truth = np.concatenate([t.ravel() for t in truths])
    values, truth = values[truth != 255], truth[truth != 255] == 1
    best = (float("inf"), 0.0)
    for threshold in np.quantile(values, np.linspace(0.5, 0.999, steps)):
        called = values > threshold
        hit = float((called & truth).sum())
        f1 = 2 * hit / max(called.sum() + truth.sum(), 1)
        if f1 > best[1]:
            best = (float(threshold), f1)
    return best
