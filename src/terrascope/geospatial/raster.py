"""Raster grids: reading, alignment checks, resampling, true ground area and GeoTIFF output."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS, Geod, Transformer
from rasterio.warp import Resampling, reproject

GEOD = Geod(ellps="WGS84")


class AlignmentError(ValueError):
    """Two rasters do not share a grid."""


@dataclass(frozen=True)
class Grid:
    crs: CRS | None
    transform: Affine
    height: int
    width: int

    @property
    def georeferenced(self) -> bool:
        return self.crs is not None and self.transform != Affine.identity()

    @classmethod
    def of(cls, src: rasterio.DatasetBase) -> Grid:
        crs = CRS.from_user_input(src.crs) if src.crs else None
        return cls(crs, src.transform, src.height, src.width)

    def bounds_wgs84(self) -> tuple[float, float, float, float] | None:
        if not self.georeferenced:
            return None
        west, north = self.transform @ (0, 0)
        east, south = self.transform @ (self.width, self.height)
        to_wgs = Transformer.from_crs(self.crs, 4326, always_xy=True)
        return to_wgs.transform_bounds(
            min(west, east), min(north, south), max(west, east), max(north, south)
        )

    def resolution_m(self) -> tuple[float, float] | None:
        """Ground size (width, height) of the central pixel, by geodesic distance."""
        if not self.georeferenced:
            return None
        to_wgs = Transformer.from_crs(self.crs, 4326, always_xy=True)
        row, col = self.height / 2, self.width / 2
        lon, lat = to_wgs.transform(
            *zip(
                *[self.transform @ p for p in ((col, row), (col + 1, row), (col, row + 1))],
                strict=True,
            )
        )
        return (
            GEOD.inv(lon[0], lat[0], lon[1], lat[1])[2],
            GEOD.inv(lon[0], lat[0], lon[2], lat[2])[2],
        )

    def pixel_area_m2(self, samples: int = 64) -> np.ndarray:
        """True ground area of a pixel in each row.

        Measured on the ellipsoid, so it holds for UTM, for degrees and for Web Mercator, where
        multiplying the nominal pixel size would be wrong.
        """
        if not self.georeferenced:
            raise ValueError("area needs a coordinate reference system")
        to_wgs = Transformer.from_crs(self.crs, 4326, always_xy=True)
        rows = np.unique(np.linspace(0, self.height - 1, min(samples, self.height)).astype(int))
        areas = []
        for row in rows:
            # A strip across the whole row averages out any change along it.
            cols = np.linspace(0, self.width, 9)
            ring = [(c, row) for c in cols] + [(c, row + 1) for c in cols[::-1]]
            lon, lat = to_wgs.transform(*zip(*[self.transform @ p for p in ring], strict=True))
            areas.append(abs(GEOD.polygon_area_perimeter(lon, lat)[0]) / self.width)
        return np.interp(np.arange(self.height), rows, areas)


def class_areas(mask: np.ndarray, grid: Grid, classes: int) -> np.ndarray:
    """Square metres covered by each class."""
    per_row = np.stack([(mask == c).sum(1) for c in range(classes)], axis=1)
    return grid.pixel_area_m2() @ per_row


def misalignment(a: Grid, b: Grid) -> list[str]:
    """Reasons two grids differ. An empty list means they match to 1% of a pixel."""
    problems = []
    if (a.height, a.width) != (b.height, b.width):
        problems.append(f"size {a.width}x{a.height} against {b.width}x{b.height} pixels")
    if a.georeferenced != b.georeferenced:
        problems.append("only one image has coordinates")
    elif a.georeferenced:
        if a.crs != b.crs:
            problems.append(f"coordinate system {a.crs.to_string()} against {b.crs.to_string()}")
        elif not a.transform.almost_equals(b.transform, abs(a.transform.a) * 0.01):
            problems.append("different origin or pixel size")
    return problems


def align_to(image: np.ndarray, source: Grid, target: Grid, categorical: bool = False):
    """Resample a (C, H, W) array to another grid. Labels use nearest neighbour."""
    if not (source.georeferenced and target.georeferenced):
        raise AlignmentError("both images need coordinates to be aligned")
    out = np.zeros((image.shape[0], target.height, target.width), image.dtype)
    reproject(
        image,
        out,
        src_transform=source.transform,
        src_crs=source.crs,
        dst_transform=target.transform,
        dst_crs=target.crs,
        resampling=Resampling.nearest if categorical else Resampling.bilinear,
    )
    return out


def write_geotiff(
    path: Path,
    array: np.ndarray,
    grid: Grid,
    nodata: float | None = None,
    descriptions: list[str] | None = None,
    tags: dict | None = None,
    colormap: dict[int, tuple[int, int, int]] | None = None,
) -> Path:
    """Write (H, W) or (C, H, W), keeping coordinates, band names and provenance tags."""
    array = array[None] if array.ndim == 2 else array
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(
        driver="GTiff",
        count=array.shape[0],
        height=array.shape[1],
        width=array.shape[2],
        dtype=array.dtype,
        compress="deflate",
        nodata=nodata,
    )
    if grid.georeferenced:
        profile |= dict(crs=grid.crs.to_wkt(), transform=grid.transform)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array)
        for i, name in enumerate(descriptions or [], 1):
            dst.set_band_description(i, name)
        if colormap:
            dst.write_colormap(1, colormap)
        dst.update_tags(**{k: str(v) for k, v in (tags or {}).items()})
    return path
