"""EuroSAT multispectral: one memory-mapped array in canonical band order, plus an index."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

from terrascope.preprocessing.bands import CANONICAL, EUROSAT_FILE_ORDER, indices
from terrascope.preprocessing.radiometry import QUANTIFICATION
from terrascope.utils.paths import processed_dir, raw_dir, splits_dir

CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]
SHAPE = (13, 64, 64)


def prepare(force: bool = False) -> dict:
    """Pack the GeoTIFFs, checking size, bands, data type and coordinates of every file."""
    out = processed_dir() / "eurosat_ms"
    if (out / "report.json").exists() and not force:
        return json.loads((out / "report.json").read_text())
    files = sorted((raw_dir() / "eurosat_ms").rglob("*.tif"))
    if not files:
        raise FileNotFoundError(
            "EuroSAT is missing. Run: python scripts/download_data.py eurosat_ms"
        )
    out.mkdir(parents=True, exist_ok=True)
    array = np.lib.format.open_memmap(out / "images.npy", "w+", np.uint16, (len(files), *SHAPE))
    order = indices("all", EUROSAT_FILE_ORDER)
    to_wgs: dict[str, Transformer] = {}
    rows, rejected = [], []
    for path in files:
        with rasterio.open(path) as src:
            if (src.count, src.height, src.width) != SHAPE or src.crs is None:
                rejected.append(path.name)
                continue
            pixels = src.read()
            crs, transform = src.crs.to_string(), src.transform
        if crs not in to_wgs:
            to_wgs[crs] = Transformer.from_crs(crs, 4326, always_xy=True)
        lon, lat = to_wgs[crs].transform(*(transform @ (32, 32)))
        array[len(rows)] = pixels[order]
        rows.append(
            {
                "filename": path.name,
                "label": CLASSES.index(path.parent.name),
                "lon": lon,
                "lat": lat,
                "crs": crs,
                "left": transform.c,
                "top": transform.f,
                "pixel_m": transform.a,
                "zero_share": float((pixels == 0).mean()),
            }
        )
    array.flush()
    index = pd.DataFrame(rows)
    laea = Transformer.from_crs(4326, 3035, always_xy=True)
    index["x"], index["y"] = laea.transform(index["lon"].to_numpy(), index["lat"].to_numpy())
    index.to_csv(out / "index.csv", index=False)
    means = array[: len(rows) : 20].mean((0, 2, 3))
    report = {
        "patches": len(rows),
        "rejected": rejected,
        "per_class": index["label"].map(lambda i: CLASSES[i]).value_counts().to_dict(),
        "crs": index["crs"].value_counts().to_dict(),
        "pixel_m": [float(index["pixel_m"].min()), float(index["pixel_m"].max())],
        "duplicate_footprints": int(index.duplicated(["crs", "left", "top"]).sum()),
        "band_mean_dn": {b: round(float(m), 1) for b, m in zip(CANONICAL, means, strict=True)},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


class EuroSAT:
    """Patches of one split as reflectance. Loads whole batches at once for speed."""

    def __init__(self, split: str, part: str, bands: tuple[str, ...], limit: int | None = None):
        folder = processed_dir() / "eurosat_ms"
        if not (folder / "index.csv").exists():
            raise FileNotFoundError("Run: python scripts/prepare_data.py eurosat_ms")
        index = pd.read_csv(folder / "index.csv")
        assignment = pd.read_csv(splits_dir() / f"eurosat_{split}.csv")
        index = index.reset_index(names="row").merge(assignment, on="filename", validate="1:1")
        frame = index[index["split"] == part]
        if limit and limit < len(frame):
            # The same stratified subset for every seed, so seeds differ in training noise only.
            frame = _stratified(frame, limit)
        self.frame = frame.reset_index(drop=True)
        self.images = np.load(folder / "images.npy", mmap_mode="r")
        self.bands = indices(bands)
        self.labels = self.frame["label"].to_numpy(np.int64)

    def __len__(self) -> int:
        return len(self.frame)

    def load(self, positions: np.ndarray) -> np.ndarray:
        rows = self.frame["row"].to_numpy()[positions]
        order = np.argsort(rows)  # sequential reads are much faster from disk
        out = np.empty((len(rows), len(self.bands), *SHAPE[1:]), np.float32)
        out[order] = self.images[rows[order]][:, self.bands]
        return out / QUANTIFICATION

    def statistics(self, sample: int = 3000) -> tuple[list[float], list[float]]:
        picks = np.linspace(0, len(self) - 1, min(sample, len(self))).astype(int)
        x = self.load(picks)
        return x.mean((0, 2, 3)).tolist(), x.std((0, 2, 3)).tolist()


def _stratified(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    share = limit / len(frame)
    return pd.concat(
        [g.sample(round(share * len(g)), random_state=0) for _, g in frame.groupby("label")]
    )
