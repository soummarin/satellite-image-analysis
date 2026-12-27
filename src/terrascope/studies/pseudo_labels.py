"""How far can Dynamic World predictions be trusted as training labels?

Compares the published model probabilities with expert consensus on 409 held-out tiles.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

from terrascope.data.tiles import DW_CLASSES, IGNORE, dw_mask
from terrascope.evaluation.metrics import boundary_mask, confusion, scores
from terrascope.evaluation.stats import bootstrap
from terrascope.utils.paths import raw_dir

BINS = 50  # confidence histogram resolution


def region_of(lon: float) -> str:
    """The three longitude zones used to build Dynamic World."""
    return "western" if lon < -20 else "eastern_1" if lon < 100 else "eastern_2"


def _stats(correct: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """Histogram of (count, correct, confidence sum) by confidence."""
    which = np.clip((conf * BINS).astype(int), 0, BINS - 1)
    return np.stack(
        [np.bincount(which, w, BINS) for w in (np.ones(len(conf)), correct, conf)]
    ).astype(float)


def measure() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Per-tile confusion matrices and confidence histograms, split by border and interior."""
    folder = raw_dir() / "dynamic_world_test" / "dw_test_zenodo"
    meta = pd.read_csv(folder / "meta.csv")
    rows, matrices, borders, hists, class_hists, mismatch = [], [], [], [], [], 0
    for tile in meta.itertuples():
        with rasterio.open(folder / f"label_{tile.filename}.tif") as src:
            if src.descriptions != ("label", "lulc"):
                raise ValueError(f"{tile.filename}: unexpected bands {src.descriptions}")
            published, expert = src.read()
            grid = (src.crs, src.transform, src.shape)
            to_wgs = Transformer.from_crs(src.crs, 4326, always_xy=True)
            lon, lat = to_wgs.transform(*(src.transform @ (src.width / 2, src.height / 2)))
        with rasterio.open(folder / f"probs_{tile.filename}.tif") as src:
            if (src.crs, src.transform, src.shape) != grid:
                raise ValueError(f"{tile.filename}: probabilities are on another grid")
            probs = src.read()
        truth = dw_mask(expert)
        truth[np.isnan(probs).any(0)] = IGNORE
        keep = truth != IGNORE
        probs = np.nan_to_num(probs)
        pred, conf = probs.argmax(0), probs.max(0)
        mismatch += int((pred[keep] != published[keep]).sum())
        border = boundary_mask(expert, 3) & keep
        matrices.append(confusion(truth, pred, 9))
        borders.append(confusion(truth[border], pred[border], 9))
        correct = (pred == truth)[keep]
        hists.append(_stats(correct, conf[keep]))
        # By predicted class, because a filter only sees the prediction.
        called = pred[keep]
        class_hists.append(
            np.stack([_stats(correct[called == c], conf[keep][called == c]) for c in range(9)])
        )
        rows.append(
            {
                "tile": tile.filename,
                "scene": tile.s2_system_index,
                "lon": lon,
                "lat": lat,
                "region": region_of(lon),
                "marked_share": float(keep.mean()),
                "agreement": float(correct.mean()) if keep.any() else np.nan,
            }
        )
    arrays = {
        "matrices": np.stack(matrices),
        "borders": np.stack(borders),
        "hists": np.stack(hists),
        "class_hists": np.stack(class_hists),
    }
    frame = pd.DataFrame(rows)
    frame.attrs["argmax_mismatch"] = mismatch
    return frame, arrays


def _overall(m: np.ndarray) -> float:
    return float(np.trace(m) / m.sum())


def _miou(m: np.ndarray) -> float:
    return scores(m)["miou"]


def summarise(frame: pd.DataFrame, arrays: dict[str, np.ndarray]) -> dict:
    matrices, borders, hists = arrays["matrices"], arrays["borders"], arrays["hists"]
    total = matrices.sum(0)
    count, right, conf = hists.sum(0)
    accuracy = np.divide(right, count, out=np.zeros(BINS), where=count > 0)
    mean_conf = np.divide(conf, count, out=np.zeros(BINS), where=count > 0)
    ece = float((np.abs(accuracy - mean_conf) * count).sum() / count.sum())
    curve = []
    for threshold in (0.0, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75):
        start = round(threshold * BINS)
        n, r = hists[:, 0, start:].sum(), hists[:, 1, start:].sum()
        by_class = arrays["class_hists"].sum(0)[:, 0, start:].sum(1)
        everything = arrays["class_hists"].sum(0)[:, 0].sum(1)
        curve.append(
            {
                "threshold": threshold,
                "kept": float(n / count.sum()),
                "agreement": float(r / max(n, 1)),
                "kept_by_class": dict(
                    zip(
                        DW_CLASSES,
                        (by_class / np.maximum(everything, 1)).round(4).tolist(),
                        strict=True,
                    )
                ),
            }
        )
    interior = matrices.sum(0) - borders.sum(0)
    regions = {}
    for name, index in frame.groupby("region").groups.items():
        part = matrices[index]
        regions[name] = {
            "tiles": len(index),
            "agreement": bootstrap(part, _overall, 1000),
            "miou": bootstrap(part, _miou, 1000),
        }
    normal = total / total.sum(1, keepdims=True)
    off = [
        (DW_CLASSES[i], DW_CLASSES[j], round(float(normal[i, j]), 3))
        for i in range(9)
        for j in range(9)
        if i != j
    ]
    return {
        "source": "Zenodo 4766508, dw_test.zip, MD5 verified",
        "tiles": len(frame),
        "pixels": int(total.sum()),
        "argmax_mismatch_pixels": frame.attrs["argmax_mismatch"],
        "agreement": bootstrap(matrices, _overall),
        "miou": bootstrap(matrices, _miou),
        "per_class": scores(total, DW_CLASSES)["per_class"],
        "confusion": total.astype(int).tolist(),
        "classes": DW_CLASSES,
        "largest_confusions": sorted(off, key=lambda t: -t[2])[:8],
        "border_agreement": _overall(borders.sum(0)),
        "interior_agreement": _overall(interior),
        "border_share": float(borders.sum() / total.sum()),
        "ece": ece,
        "mean_confidence": float(conf.sum() / count.sum()),
        "reliability": {
            "confidence": mean_conf.round(4).tolist(),
            "accuracy": accuracy.round(4).tolist(),
            "count": count.astype(int).tolist(),
        },
        "filtering": curve,
        "regions": regions,
    }
