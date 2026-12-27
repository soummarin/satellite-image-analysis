"""Does a mask really belong to an image? Tested by content, not only by metadata."""

from __future__ import annotations

import numpy as np

from terrascope.data.tiles import IGNORE


def class_separation(image: np.ndarray, mask: np.ndarray) -> float:
    """Share of spectral variance explained by the classes (eta squared), averaged over bands."""
    keep = (mask != IGNORE) & image.any(0)
    x, y = image[:, keep].astype(np.float64), mask[keep]
    if len(np.unique(y)) < 2:
        return float("nan")
    count = np.bincount(y)
    grand = x.mean(1, keepdims=True)
    total = ((x - grand) ** 2).sum(1)
    between = np.stack(
        [
            count * (np.bincount(y, band) / np.maximum(count, 1) - m) ** 2
            for band, m in zip(x, grand[:, 0], strict=True)
        ]
    ).sum(1)
    return float(np.mean(between / np.maximum(total, 1e-12)))


def shift_test(image: np.ndarray, mask: np.ndarray, radius: int = 6, step: int = 2) -> dict:
    """Slide the mask and find where classes separate the spectra best.

    A true match peaks at or next to zero. A wrong scene, tile or grid does not. Tolerance is one
    step, because hand-drawn borders are a few pixels loose.
    """
    offsets = range(-radius, radius + 1, step)
    core = (slice(radius, -radius), slice(radius, -radius))
    table = {
        (dy, dx): class_separation(image[:, *core], np.roll(mask, (dy, dx), (0, 1))[core])
        for dy in offsets
        for dx in offsets
    }
    if np.isnan(table[0, 0]):
        return {"status": "one class only", "separation": None, "best_shift": None}
    best = max(table, key=lambda k: table[k])
    ok = max(abs(best[0]), abs(best[1])) <= step
    return {
        "status": "aligned" if ok else "suspect",
        "separation": round(table[0, 0], 4),
        "best_separation": round(table[best], 4),
        "best_shift": list(best),
    }
