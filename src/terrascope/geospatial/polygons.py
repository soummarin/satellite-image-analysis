"""Vector output from masks."""

from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
from rasterio.features import shapes
from shapely.geometry import shape

from terrascope.geospatial.raster import GEOD, Grid


def geodesic_area(geometry) -> float:
    """Square metres on the ellipsoid, for a lon/lat geometry."""
    return abs(GEOD.geometry_area_perimeter(geometry)[0])


def mask_to_polygons(
    mask: np.ndarray,
    grid: Grid,
    min_area_m2: float = 0,
    names: list[str] | None = None,
    values: list[int] | None = None,
    score: np.ndarray | None = None,
) -> gpd.GeoDataFrame:
    """Regions of equal value as lon/lat polygons with true areas."""
    if not grid.georeferenced:
        raise ValueError("polygons need an image with coordinates")
    wanted = set(values) if values is not None else set(np.unique(mask).tolist())
    rows = []
    source = mask.astype(np.int32)
    for geometry, value in shapes(
        source, mask=np.isin(mask, list(wanted)), connectivity=8, transform=grid.transform
    ):
        rows.append({"geometry": shape(geometry), "value": int(value)})
    if not rows:
        return gpd.GeoDataFrame({"value": [], "area_m2": []}, geometry=[], crs=4326)
    frame = gpd.GeoDataFrame(rows, crs=grid.crs.to_wkt())
    if score is not None:
        frame["mean_score"] = _mean_inside(frame, score, grid)
    frame = frame.to_crs(4326)
    frame["area_m2"] = [round(geodesic_area(g), 1) for g in frame.geometry]
    if names:
        frame["label"] = [names[v] for v in frame["value"]]
    kept = frame[frame["area_m2"] >= min_area_m2]
    return kept.sort_values("area_m2", ascending=False).reset_index(drop=True)


def _mean_inside(frame: gpd.GeoDataFrame, score: np.ndarray, grid: Grid) -> list[float]:
    from rasterio.features import rasterize

    ids = rasterize(
        ((g, i + 1) for i, g in enumerate(frame.geometry)), score.shape, transform=grid.transform
    )
    total = np.bincount(ids.ravel(), score.ravel(), len(frame) + 1)
    count = np.bincount(ids.ravel(), minlength=len(frame) + 1)
    return [round(float(v), 4) for v in total[1:] / np.maximum(count[1:], 1)]


def to_geojson(frame: gpd.GeoDataFrame) -> dict:
    return json.loads(frame.to_json())
