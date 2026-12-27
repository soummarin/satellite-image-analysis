"""Copy one EuroSAT test patch per class into data/examples.

The choice is the first test file of each class by name, so examples are not picked for looking
good. EuroSAT is MIT licensed. Its notice ships with the files in data/examples/LICENSE.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import rasterio

from terrascope.data import eurosat
from terrascope.geospatial.raster import Grid, write_geotiff
from terrascope.preprocessing.bands import CANONICAL, EUROSAT_FILE_ORDER, indices
from terrascope.utils.paths import project_root, raw_dir, splits_dir

if __name__ == "__main__":
    out = project_root() / "data" / "examples"
    split = pd.read_csv(splits_dir() / "eurosat_spatial_v1.csv")
    names = split.loc[split["split"] == "test", "filename"]
    files = {p.name: p for p in (raw_dir() / "eurosat_ms").rglob("*.tif")}
    entries = []
    for label in eurosat.CLASSES:
        name = min(n for n in names if n.split("_")[0] == label)
        with rasterio.open(files[name]) as src:
            pixels, grid = src.read(), Grid.of(src)
        write_geotiff(
            out / name,
            pixels[indices("all", EUROSAT_FILE_ORDER)].astype(np.uint16),
            grid,
            descriptions=list(CANONICAL),
            tags={"source": "EuroSAT", "licence": "MIT"},
        )
        entries.append(
            {
                "name": name.removesuffix(".tif"),
                "file": name,
                "reference_label": label,
                "note": "EuroSAT patch from the spatial test split",
            }
        )
    (out / "index.json").write_text(json.dumps(entries, indent=2))
    print(f"{len(entries)} examples in {out}")
