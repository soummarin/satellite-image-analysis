"""Uploaded images: validation, band naming, storage and previews."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path
from typing import BinaryIO

import numpy as np
import rasterio
from PIL import Image
from rasterio.errors import RasterioError

from app.core.errors import ApiError, not_found
from app.core.settings import settings
from app.schemas.models import ImageInfo
from terrascope.geospatial.raster import Grid
from terrascope.preprocessing.bands import BAND_SETS, CANONICAL, EUROSAT_FILE_ORDER
from terrascope.preprocessing.radiometry import QUANTIFICATION, display_rgb, remove_offset
from terrascope.utils.paths import predictions_dir, project_root

FORMATS = {".tif": "GTiff", ".tiff": "GTiff", ".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
ORDERS = {
    "sentinel2": CANONICAL,
    "eurosat": EUROSAT_FILE_ORDER,
    "surface10": BAND_SETS["ms"],
    "rgb": BAND_SETS["rgb"],
}


def examples_dir() -> Path:
    return project_root() / "data" / "examples"


def _folder(image_id: str) -> Path:
    return predictions_dir() / "images" / image_id


def _band_names(src: rasterio.DatasetBase, order: str) -> list[str]:
    if order != "auto":
        names = ORDERS[order]
        if len(names) != src.count:
            raise ApiError(
                422,
                "band_count",
                f"The '{order}' order has {len(names)} bands but the file has {src.count}.",
            )
        return list(names)
    named = [(d or "").strip().upper() for d in src.descriptions]
    named = [re.sub(r"^B(\dA?)$", r"B0\1", n).replace("B08A", "B8A") for n in named]
    if all(n in CANONICAL for n in named) and len(set(named)) == len(named):
        return named
    if src.count in (3, 4):
        return list(BAND_SETS["rgb"])  # a fourth band here is transparency
    raise ApiError(
        422,
        "band_order_unknown",
        f"The file has {src.count} unnamed bands. Choose the band order, because the "
        "wrong one would give a wrong prediction without any error.",
    )


def save(
    stream: BinaryIO,
    filename: str,
    order: str = "auto",
    baseline: float | None = None,
    origin: str = "upload",
) -> ImageInfo:
    """Store an image after checking size, format, bands and values."""
    suffix = Path(filename).suffix.lower()
    if suffix not in FORMATS:
        raise ApiError(415, "format", "Use a GeoTIFF, PNG or JPEG file.")
    if order not in ("auto", *ORDERS):
        raise ApiError(422, "band_order", f"Unknown band order '{order}'.")
    image_id = uuid.uuid4().hex
    folder = _folder(image_id)
    folder.mkdir(parents=True)
    source = folder / f"source{suffix}"
    limit = settings().max_upload_mb * 1_000_000
    try:
        written = 0
        with source.open("wb") as out:
            while block := stream.read(1 << 20):
                written += len(block)
                if written > limit:
                    raise ApiError(
                        413, "too_large", f"The file is larger than {settings().max_upload_mb} MB."
                    )
                out.write(block)
        info = _inspect(
            source, FORMATS[suffix], image_id, Path(filename).name, order, baseline, origin
        )
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    (folder / "info.json").write_text(info.model_dump_json(indent=2))
    return info


def _inspect(
    path: Path,
    driver: str,
    image_id: str,
    name: str,
    order: str,
    baseline: float | None,
    origin: str,
) -> ImageInfo:
    try:
        with rasterio.open(path, driver=driver) as src:
            if src.width * src.height > settings().max_pixels:
                raise ApiError(
                    413,
                    "too_many_pixels",
                    f"The image is {src.width} x {src.height} pixels, above the limit.",
                )
            bands = _band_names(src, order)
            grid = Grid.of(src)
            dtype = src.dtypes[0]
            pixels = src.read(list(range(1, len(bands) + 1)))
    except RasterioError as err:
        raise ApiError(422, "unreadable", "The file could not be read as an image.") from err
    warnings = []
    if dtype == "uint8":
        reflectance = False
        values = pixels.astype(np.float32) / 255
        warnings.append(
            "8-bit picture: brightness was adjusted for display, so Sentinel-2 models "
            "cannot use it."
        )
    elif np.issubdtype(pixels.dtype, np.integer):
        reflectance = True
        values = remove_offset(pixels, baseline, False).astype(np.float32) / QUANTIFICATION
    else:
        values = np.nan_to_num(pixels.astype(np.float32))
        reflectance = bool(np.percentile(values, 99) <= 2 and values.min() >= -0.2)
        if not reflectance:
            raise ApiError(422, "scale", "Floating-point images must hold reflectance from 0 to 1.")
    if reflectance and "B10" not in bands and len(bands) > 3:
        warnings.append(
            "Band B10 is absent. If this is Level-2A data, published scores do not "
            "apply, because the models were trained on Level-1C."
        )
    empty = float((~values.any(0)).mean())
    if empty > 0.05:
        warnings.append(f"{empty:.0%} of pixels are empty.")
    np.save(path.parent / "pixels.npy", values)
    resolution = grid.resolution_m()
    corners = None
    if grid.georeferenced:
        from pyproj import Transformer

        to_wgs = Transformer.from_crs(grid.crs, 4326, always_xy=True)
        corners = [
            list(to_wgs.transform(*(grid.transform @ p)))
            for p in ((0, 0), (grid.width, 0), (grid.width, grid.height), (0, grid.height))
        ]
    else:
        warnings.append("No coordinates: results are given in pixels, not in ground area.")
    return ImageInfo(
        id=image_id,
        name=name,
        origin=origin,
        width=grid.width,
        height=grid.height,
        bands=bands,
        dtype=dtype,
        reflectance=reflectance,
        warnings=warnings,
        corners=corners,
        crs=grid.crs.to_string() if grid.crs else None,
        resolution_m=round(sum(resolution) / 2, 3) if resolution else None,
        bounds=list(grid.bounds_wgs84()) if grid.georeferenced else None,
    )


def get(image_id: str) -> ImageInfo:
    path = _folder(image_id) / "info.json"
    if not path.exists():
        raise not_found("The image")
    return ImageInfo(**json.loads(path.read_text()))


def pixels(image_id: str) -> np.ndarray:
    return np.load(_folder(image_id) / "pixels.npy")


def grid_of(image_id: str) -> Grid:
    source = next(_folder(image_id).glob("source.*"))
    with rasterio.open(source) as src:
        return Grid.of(src)


def rgb(info: ImageInfo, values: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 true colour."""
    missing = [b for b in BAND_SETS["rgb"] if b not in info.bands]
    picks = [0] * 3 if missing else [info.bands.index(b) for b in BAND_SETS["rgb"]]
    chosen = values[picks]
    if not info.reflectance:
        return (np.moveaxis(chosen, 0, -1) * 255).astype(np.uint8)
    return display_rgb(chosen)


def preview(image_id: str) -> Path:
    path = _folder(image_id) / "preview.png"
    if not path.exists():
        Image.fromarray(rgb(get(image_id), pixels(image_id))).save(path)
    return path


def list_examples() -> list[dict]:
    index = examples_dir() / "index.json"
    return json.loads(index.read_text()) if index.exists() else []


def load_example(name: str) -> ImageInfo:
    match = next((e for e in list_examples() if e["name"] == name), None)
    if match is None:
        raise not_found("The example")
    with (examples_dir() / match["file"]).open("rb") as handle:
        return save(handle, match["file"], "auto", origin="example")
