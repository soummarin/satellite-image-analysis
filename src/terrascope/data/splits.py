"""Spatial splits, and the checks that show whether they leak."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PARTS = ("train", "val", "test")


def spatial_split(
    index: pd.DataFrame,
    block_km: float = 50,
    buffer_km: float = 5,
    shares=(0.6, 0.2, 0.2),
    seed: int = 0,
) -> pd.Series:
    """Assign whole map blocks to one part, then drop samples too close to a stricter part.

    ``index`` needs projected metres ``x`` and ``y`` and an integer ``label``. Large blocks are
    placed first, each into the part whose class counts it brings closest to target.
    """
    block = (
        np.floor(index["x"] / (block_km * 1000)).astype(int).astype(str)
        + "_"
        + np.floor(index["y"] / (block_km * 1000)).astype(int).astype(str)
    )
    table = pd.crosstab(block, index["label"])
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(table)), -table.sum(axis=1).to_numpy()))
    totals = table.sum().to_numpy(float)
    target = np.outer(shares, totals)
    filled = np.zeros_like(target)
    chosen: dict[str, str] = {}
    for i in order:
        counts = table.iloc[i].to_numpy(float)
        cost = [
            (((filled + (np.arange(3) == p)[:, None] * counts - target) / totals) ** 2).sum()
            for p in range(3)
        ]
        best = int(np.argmin(cost))
        filled[best] += counts
        chosen[table.index[i]] = PARTS[best]
    split = block.map(chosen)
    xy = index[["x", "y"]].to_numpy()
    for part, protected in (("val", ("test",)), ("train", ("val", "test"))):
        guard = xy[split.isin(protected).to_numpy()]
        inside = (split == part).to_numpy()
        near = cKDTree(guard).query(xy[inside])[0] < buffer_km * 1000
        split.iloc[np.flatnonzero(inside)[near]] = "buffer"
    return split


def random_split(index: pd.DataFrame, shares=(0.6, 0.2, 0.2), seed: int = 0) -> pd.Series:
    """Random assignment. Kept only to estimate how optimistic it is."""
    draw = np.random.default_rng(seed).permutation(len(index)) / len(index)
    return pd.Series(
        np.select([draw < shares[0], draw < shares[0] + shares[1]], ["train", "val"], "test"),
        index=index.index,
    )


def leakage_report(index: pd.DataFrame, split: pd.Series, patch_m: float = 640) -> dict:
    """Distance from each held-out sample to its nearest training sample."""
    xy = index[["x", "y"]].to_numpy()
    tree = cKDTree(xy[(split == "train").to_numpy()])
    report = {"counts": split.value_counts().to_dict()}
    for part in ("val", "test"):
        distance = tree.query(xy[(split == part).to_numpy()])[0]
        report[part] = {
            "min_km": round(float(distance.min()) / 1000, 3),
            "median_km": round(float(np.median(distance)) / 1000, 3),
            "touching_share": round(float((distance < patch_m * np.sqrt(2) * 1.01).mean()), 4),
            "within_5km_share": round(float((distance < 5000).mean()), 4),
        }
    return report


def blocks(index: pd.DataFrame, block_km: float = 50) -> np.ndarray:
    """Block name per sample, the unit for bootstrap resampling."""
    size = block_km * 1000
    return (
        np.floor(index["x"] / size).astype(int).astype(str)
        + "_"
        + np.floor(index["y"] / size).astype(int).astype(str)
    ).to_numpy()
