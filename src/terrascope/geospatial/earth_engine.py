"""Sentinel-2 Level-1C from Earth Engine, cut to an exact pixel grid.

Uses the harmonised collection, where the offset added in January 2022 is already removed.
Needs ``pip install earthengine-api``, ``earthengine authenticate`` and a Cloud project ID in
``EE_PROJECT``.
"""

from __future__ import annotations

import io
import os
from datetime import date

import numpy as np
import rasterio

from terrascope.geospatial.raster import Grid
from terrascope.preprocessing.bands import CANONICAL

COLLECTION = "COPERNICUS/S2_HARMONIZED"
EE_BANDS = [b.replace("B0", "B") for b in CANONICAL]

# lon/lat boxes around the two case-study cities: west, south, east, north.
SITES = {
    "tlemcen": (-1.42, 34.82, -1.22, 34.95),
    "oran": (-0.75, 35.60, -0.52, 35.76),
}


def connect():
    try:
        import ee
    except ImportError as err:
        raise RuntimeError("Install Earth Engine: pip install -e '.[earthengine]'") from err
    project = os.environ.get("EE_PROJECT")
    if not project:
        raise RuntimeError("Set EE_PROJECT to your Earth Engine Cloud project ID")
    try:
        ee.Initialize(project=project)
    except Exception as err:  # noqa: BLE001 - the library raises several unrelated types
        raise RuntimeError(
            f"Earth Engine refused the connection: {err}. Run 'earthengine authenticate' first."
        ) from err
    return ee


def list_scenes(
    ee, box: tuple[float, float, float, float], start: date, end: date, max_cloud: float = 10
) -> list[dict]:
    """Scenes that cover the whole box, least cloudy first."""
    region = ee.Geometry.Rectangle(list(box))
    found = (
        ee.ImageCollection(COLLECTION)
        .filterDate(str(start), str(end))
        .filter(ee.Filter.contains(".geo", region))
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
        .sort("CLOUDY_PIXEL_PERCENTAGE")
        .limit(500)
        .getInfo()["features"]
    )
    return [
        {
            "id": f["id"],
            "scene": f["properties"]["system:index"],
            "date": str(date.fromtimestamp(f["properties"]["system:time_start"] / 1000)),
            "cloud": f["properties"]["CLOUDY_PIXEL_PERCENTAGE"],
            "baseline": f["properties"].get("PROCESSING_BASELINE"),
            "orbit": f["properties"].get("SENSING_ORBIT_NUMBER"),
        }
        for f in found
    ]


def box_grid(box: tuple[float, float, float, float], pixel_m: float = 10) -> Grid:
    """UTM grid covering a lon/lat box, snapped to whole pixels."""
    from pyproj import CRS, Transformer

    west, south, east, north = box
    zone = int(((west + east) / 2 + 180) // 6) + 1
    crs = CRS.from_epsg((32600 if north > 0 else 32700) + zone)
    bounds = Transformer.from_crs(4326, crs, always_xy=True).transform_bounds(*box)
    left, bottom = (np.floor(v / pixel_m) * pixel_m for v in bounds[:2])
    right, top = (np.ceil(v / pixel_m) * pixel_m for v in bounds[2:])
    return Grid(
        crs,
        rasterio.Affine(pixel_m, 0, left, 0, -pixel_m, top),
        round((top - bottom) / pixel_m),
        round((right - left) / pixel_m),
    )


def read_scene(ee, image_id: str, grid: Grid, tile: int = 1024) -> np.ndarray:
    """(13, H, W) digital numbers in canonical order, sampled exactly on ``grid``."""
    image = ee.Image(image_id).select(EE_BANDS).toUint16()
    out = np.zeros((13, grid.height, grid.width), np.uint16)
    for row in range(0, grid.height, tile):
        for col in range(0, grid.width, tile):
            height, width = min(tile, grid.height - row), min(tile, grid.width - col)
            t = grid.transform @ rasterio.Affine.translation(col, row)
            payload = ee.data.computePixels(
                {
                    "expression": image,
                    "fileFormat": "GEO_TIFF",
                    "grid": {
                        "dimensions": {"width": width, "height": height},
                        "affineTransform": {
                            "scaleX": t.a,
                            "shearX": t.b,
                            "translateX": t.c,
                            "shearY": t.d,
                            "scaleY": t.e,
                            "translateY": t.f,
                        },
                        "crsCode": f"EPSG:{grid.crs.to_epsg()}",
                    },
                }
            )
            with rasterio.open(io.BytesIO(payload)) as src:
                out[:, row : row + height, col : col + width] = src.read()
    return out
