"""Generated scenes with learnable structure, for testing the pipeline without downloads.

They prove that training, resuming and export work. They are never used for reported results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from affine import Affine
from pyproj import CRS

from terrascope.data.splits import PARTS
from terrascope.geospatial.raster import Grid, write_geotiff
from terrascope.preprocessing.bands import CANONICAL
from terrascope.preprocessing.clouds import fractal_noise
from terrascope.utils.paths import processed_dir


def scene_grid(size: int, step: int = 0) -> Grid:
    return Grid(
        CRS.from_epsg(32630), Affine(10, 0, 600000 + step * 5000, 0, -10, 3860000), size, size
    )


def paint(classes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(13, H, W) uint16 image whose spectrum depends on the class."""
    spectra = np.random.default_rng(1).integers(500, 5000, (9, 13))
    image = spectra[classes].astype(float) + rng.normal(0, 150, (*classes.shape, 13))
    return np.clip(np.moveaxis(image, -1, 0), 1, 10000).astype(np.uint16)


def write_segmentation(count: int = 12, size: int = 64) -> None:
    root, rng, rows = processed_dir() / "dynamic_world_train", np.random.default_rng(0), []
    for i in range(count):
        classes = (fractal_noise(size, size, rng, 3) > 0.95).astype(np.uint8) * 4
        mask = classes.copy()
        mask[:3] = 255
        grid = scene_grid(size, i)
        write_geotiff(
            root / f"{i}_image.tif", paint(classes, rng), grid, descriptions=list(CANONICAL)
        )
        write_geotiff(root / f"{i}_mask.tif", mask, grid)
        rows.append(
            {
                "id": i,
                "image": f"{i}_image.tif",
                "mask": f"{i}_mask.tif",
                "group": f"g{i}",
                "split": PARTS[0 if i % 4 < 2 else i % 4 - 1],
                "region": "eastern_1" if i % 3 == 0 else "western",
            }
        )
    pd.DataFrame(rows).to_csv(root / "index.csv", index=False)


def change_pair(size: int, rng: np.random.Generator):
    before = (fractal_noise(size, size, rng, 3) > 0.95).astype(np.uint8)
    after = before.copy()
    top, left = rng.integers(4, size - 28, 2)
    after[top : top + 20, left : left + 20] = 6
    return paint(before, rng), paint(after, rng), (after != before).astype(np.uint8)


def write_change(count: int = 12, size: int = 64) -> None:
    root, rng, rows = processed_dir() / "oscd", np.random.default_rng(0), []
    for i in range(count):
        before, after, mask = change_pair(size, rng)
        grid = scene_grid(size, i)
        for name, data in (("before", before), ("after", after), ("mask", mask)):
            write_geotiff(root / f"{i}_{name}.tif", data, grid)
        rows.append(
            {
                "id": i,
                "image": f"{i}_before.tif",
                "image_b": f"{i}_after.tif",
                "mask": f"{i}_mask.tif",
                "group": f"city{i}",
                "split": PARTS[0 if i % 4 < 2 else i % 4 - 1],
            }
        )
    pd.DataFrame(rows).to_csv(root / "index.csv", index=False)
