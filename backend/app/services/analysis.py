"""The three analyses. Each runs a trained model and writes its files to one folder."""

from __future__ import annotations

import csv
import json
import shutil
import uuid
from pathlib import Path

import geopandas as gpd
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from app.core.errors import ApiError, not_found
from app.core.settings import settings
from app.schemas.models import Analysis, Compatibility, ImageInfo
from app.services import imagery, models
from app.services.report import write_report
from terrascope.geospatial.polygons import geodesic_area, mask_to_polygons, to_geojson
from terrascope.geospatial.raster import class_areas, misalignment, write_geotiff
from terrascope.inference import IncompatibleImageError, check_input
from terrascope.training.registry import now
from terrascope.utils.paths import predictions_dir

PATCH = 64
MAX_CELLS = 1600
PALETTES = {
    "classification": [
        "#c9b44a",
        "#2f6b3c",
        "#93b06a",
        "#8c8c94",
        "#a4508b",
        "#bcd08a",
        "#d58b3f",
        "#c8493f",
        "#4b93c7",
        "#23527c",
    ],
    "segmentation": [
        "#3b7fc4",
        "#2f6b3c",
        "#93b06a",
        "#5fa39a",
        "#d9a441",
        "#b9a36c",
        "#c8493f",
        "#a89f91",
        "#d8e4ee",
    ],
    "change_detection": ["#00000000", "#e4572e"],
}


def _rgb(colour: str) -> tuple[int, int, int]:
    return tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))


def _root() -> Path:
    return predictions_dir() / "analyses"


def _prepare(info: ImageInfo, spec: dict) -> tuple[np.ndarray, list[str]]:
    """Select the model's bands, or explain why the image does not fit."""
    if spec["level"] == "L1C" and not info.reflectance:
        raise ApiError(
            422,
            "not_reflectance",
            "This model needs Sentinel-2 reflectance. An 8-bit picture has lost that information.",
        )
    if spec["level"] != "L1C" and info.reflectance:
        raise ApiError(
            422,
            "wrong_sensor",
            "This model was trained on 0.5 m aerial pictures, not on Sentinel-2.",
        )
    try:
        warnings = check_input(spec, info.bands, info.resolution_m)
    except IncompatibleImageError as err:
        raise ApiError(422, "incompatible_image", str(err)) from err
    picks = [info.bands.index(b) for b in spec["bands"]]
    return imagery.pixels(info.id)[picks], warnings


def _heat(values: np.ndarray, low: str = "#fdf3d8", high: str = "#7a1f3d") -> Image.Image:
    a, b = np.array(_rgb(low)), np.array(_rgb(high))
    t = np.clip(values, 0, 1)[..., None]
    alpha = np.clip(values * 1.6, 0, 0.85)[..., None] * 255
    return Image.fromarray(np.concatenate([a + (b - a) * t, alpha], -1).astype(np.uint8), "RGBA")


def _overlay(mask: np.ndarray, palette: list[str]) -> Image.Image:
    table = np.array([(*_rgb(c[:7]), 0 if len(c) == 9 else 255) for c in palette], np.uint8)
    return Image.fromarray(table[mask], "RGBA")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _finish(
    folder: Path,
    task: str,
    images: list[ImageInfo],
    model,
    method: str,
    result: dict,
    warnings: list[str],
) -> Analysis:
    analysis = Analysis(
        id=folder.name,
        task=task,
        created=now(),
        images=images,
        model=model,
        origin="example" if all(i.origin == "example" for i in images) else "upload",
        uncertainty_method=method,
        result=result,
        files=[],
        warnings=list(dict.fromkeys([*(w for i in images for w in i.warnings), *warnings])),
    )
    write_report(folder / "report.html", analysis)
    analysis.files = sorted([p.name for p in folder.iterdir()] + ["analysis.json"])
    (folder / "analysis.json").write_text(analysis.model_dump_json(indent=2))
    return analysis


def _new_folder() -> Path:
    folder = _root() / uuid.uuid4().hex
    folder.mkdir(parents=True)
    return folder


def classify(image_id: str, model_id: str) -> Analysis:
    """One label for a 64 x 64 patch, or one label per 64 x 64 cell of a larger image."""
    info = imagery.get(image_id)
    model, predictor = models.load(model_id, "classification")
    values, warnings = _prepare(info, predictor.spec)
    rows, cols = info.height // PATCH, info.width // PATCH
    if rows == 0 or cols == 0:
        raise ApiError(422, "too_small", f"The classifier needs at least {PATCH} x {PATCH} pixels.")
    if rows * cols > MAX_CELLS:
        raise ApiError(
            422,
            "too_many_cells",
            f"The image holds {rows * cols} patches; the limit is {MAX_CELLS}. Crop it first.",
        )
    if (rows * PATCH, cols * PATCH) != (info.height, info.width):
        warnings.append("Pixels beyond the last full 64-pixel cell were left out.")
    classes = model.classes
    palette = PALETTES["classification"]
    labels = np.zeros((rows, cols), np.uint8)
    top, unsure = np.zeros((rows, cols), np.float32), np.zeros((rows, cols), np.float32)
    first = None
    for r in range(rows):
        for c in range(cols):
            cell = values[:, r * PATCH : (r + 1) * PATCH, c * PATCH : (c + 1) * PATCH]
            out = predictor.predict(cell, passes=settings().dropout_passes)
            first = first or out
            labels[r, c] = out.probabilities.argmax()
            top[r, c], unsure[r, c] = out.probabilities.max(), out.entropy
    folder = _new_folder()
    result = {
        "kind": "patch" if rows * cols == 1 else "grid",
        "rows": rows,
        "cols": cols,
        "palette": palette,
        "classes": classes,
    }
    if rows * cols == 1:
        cam, target = predictor.explain(values[:, :PATCH, :PATCH])
        _heat(cam).resize((PATCH * 4,) * 2, Image.Resampling.BILINEAR).save(folder / "gradcam.png")
        order = np.argsort(-first.probabilities)
        result |= {
            "label": classes[order[0]],
            "confidence": round(float(first.probabilities.max()), 4),
            "entropy": round(float(first.entropy), 4),
            "disagreement": round(float(first.disagreement), 4),
            "explained": classes[target],
            "probabilities": [
                {"label": classes[i], "value": round(float(first.probabilities[i]), 4)}
                for i in order
            ],
        }
        _write_csv(folder / "probabilities.csv", result["probabilities"])
    else:
        count = np.bincount(labels.ravel(), minlength=len(classes))
        result["cells"] = {
            "labels": labels.tolist(),
            "confidence": top.round(3).tolist(),
            "entropy": unsure.round(3).tolist(),
        }
        result["shares"] = [
            {"label": n, "cells": int(k), "share": round(k / count.sum(), 4)}
            for n, k in zip(classes, count, strict=True)
        ]
        big = labels.repeat(PATCH, 0).repeat(PATCH, 1)
        _overlay(big, palette).save(folder / "overlay.png")
        _write_csv(folder / "shares.csv", result["shares"])
    if info.crs:
        grid = imagery.grid_of(info.id)
        features = []
        for r in range(rows):
            for c in range(cols):
                corners = [(c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1)]
                shape = Polygon([grid.transform @ (x * PATCH, y * PATCH) for x, y in corners])
                features.append(
                    {
                        "geometry": shape,
                        "label": classes[labels[r, c]],
                        "confidence": round(float(top[r, c]), 4),
                        "entropy": round(float(unsure[r, c]), 4),
                    }
                )
        frame = gpd.GeoDataFrame(features, crs=grid.crs.to_wkt()).to_crs(4326)
        frame["area_m2"] = [round(geodesic_area(g), 1) for g in frame.geometry]
        (folder / "patches.geojson").write_text(json.dumps(to_geojson(frame)))
        result["area_km2"] = round(float(frame["area_m2"].sum()) / 1e6, 4)
    return _finish(folder, "classification", [info], model, first.method, result, warnings)


def _area_rows(mask: np.ndarray, info: ImageInfo, classes: list[str]) -> list[dict]:
    count = np.bincount(mask.ravel(), minlength=len(classes))
    rows = [
        {"label": n, "pixels": int(k), "share": round(k / mask.size, 5)}
        for n, k in zip(classes, count, strict=True)
    ]
    if info.crs:
        areas = class_areas(mask, imagery.grid_of(info.id), len(classes))
        for row, area in zip(rows, areas, strict=True):
            row["area_km2"] = round(float(area) / 1e6, 6)
    return rows


def segment(image_id: str, model_id: str) -> Analysis:
    info = imagery.get(image_id)
    model, predictor = models.load(model_id, "segmentation")
    values, warnings = _prepare(info, predictor.spec)
    out = predictor.predict_large(values, passes=settings().dropout_passes)
    mask = out.probabilities.argmax(0).astype(np.uint8)
    folder, palette = _new_folder(), PALETTES["segmentation"]
    _overlay(mask, palette).save(folder / "overlay.png")
    _heat(out.entropy).save(folder / "uncertainty.png")
    grid = imagery.grid_of(info.id)
    tags = {"model": model.id, "software": "TerraScope"}
    write_geotiff(
        folder / "land_cover.tif",
        mask,
        grid,
        tags=tags,
        colormap={i: _rgb(c) for i, c in enumerate(palette)},
    )
    write_geotiff(folder / "uncertainty.tif", out.entropy.astype(np.float32), grid, tags=tags)
    rows = _area_rows(mask, info, model.classes)
    _write_csv(folder / "shares.csv", rows)
    if info.crs:
        frame = mask_to_polygons(mask, grid, min_area_m2=1000, names=model.classes)
        (folder / "land_cover.geojson").write_text(json.dumps(to_geojson(frame)))
    result = {
        "classes": model.classes,
        "palette": palette,
        "shares": rows,
        "mean_entropy": round(float(out.entropy.mean()), 4),
    }
    return _finish(folder, "segmentation", [info], model, out.method, result, warnings)


def compatibility(before_id: str, after_id: str) -> Compatibility:
    a, b = imagery.get(before_id), imagery.get(after_id)
    problems = misalignment(imagery.grid_of(a.id), imagery.grid_of(b.id))
    if a.bands != b.bands:
        problems.append("the images have different bands")
    if a.reflectance != b.reflectance:
        problems.append("one image is an 8-bit picture and the other is reflectance")
    if a.id == b.id:
        problems.append("the same image was given twice")
    return Compatibility(compatible=not problems, problems=problems)


def detect_change(
    before_id: str, after_id: str, model_id: str, threshold: float, min_area_m2: float
) -> Analysis:
    before, after = imagery.get(before_id), imagery.get(after_id)
    check = compatibility(before_id, after_id)
    if not check.compatible:
        raise ApiError(
            422, "not_aligned", "The images cannot be compared: " + "; ".join(check.problems) + "."
        )
    model, predictor = models.load(model_id, "change_detection")
    (a, warnings), (b, _) = _prepare(before, predictor.spec), _prepare(after, predictor.spec)
    out = predictor.predict_large(a, b, passes=settings().dropout_passes)
    change = out.probabilities[1]
    mask = (change >= threshold).astype(np.uint8)
    folder, grid = _new_folder(), imagery.grid_of(before.id)
    _overlay(mask, PALETTES["change_detection"]).save(folder / "overlay.png")
    _heat(change).save(folder / "probability.png")
    _heat(out.entropy).save(folder / "uncertainty.png")
    tags = {"model": model.id, "threshold": threshold, "software": "TerraScope"}
    write_geotiff(folder / "change_mask.tif", mask, grid, tags=tags)
    write_geotiff(folder / "change_probability.tif", change.astype(np.float32), grid, tags=tags)
    rows = _area_rows(mask, before, model.classes)
    _write_csv(folder / "shares.csv", rows)
    result = {
        "classes": model.classes,
        "palette": PALETTES["change_detection"],
        "shares": rows,
        "threshold": threshold,
        "changed_share": round(float(mask.mean()), 5),
    }
    if before.crs:
        frame = mask_to_polygons(mask, grid, min_area_m2, values=[1], score=change)
        (folder / "change_regions.geojson").write_text(json.dumps(to_geojson(frame)))
        result |= {"regions": len(frame), "min_area_m2": min_area_m2}
    warnings.append(
        "A difference between two dates can be seasonal or atmospheric. These regions "
        "are candidates for change, not confirmed change."
    )
    return _finish(folder, "change_detection", [before, after], model, out.method, result, warnings)


def get(analysis_id: str) -> Analysis:
    path = _root() / analysis_id / "analysis.json"
    if not path.exists():
        raise not_found("The analysis")
    return Analysis(**json.loads(path.read_text()))


def recent(limit: int = 50) -> list[Analysis]:
    if not _root().exists():
        return []
    found = [get(p.parent.name) for p in _root().glob("*/analysis.json")]
    return sorted(found, key=lambda a: a.created, reverse=True)[:limit]


def file(analysis_id: str, name: str) -> Path:
    if name not in get(analysis_id).files:
        raise not_found("The file")
    return _root() / analysis_id / name


def delete(analysis_id: str) -> None:
    get(analysis_id)
    shutil.rmtree(_root() / analysis_id)
