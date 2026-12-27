"""Convert OSCD and LEVIR-CD downloads into the shared tile layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image

from terrascope.geospatial.raster import Grid, write_geotiff
from terrascope.preprocessing.bands import CANONICAL
from terrascope.utils.paths import processed_dir, raw_dir


def _find(root: Path, name: str) -> Path:
    found = [p for p in root.rglob(name) if "__MACOSX" not in p.parts]
    if not found:
        raise FileNotFoundError(f"{name!r} not found below {root}")
    return min(found, key=lambda p: len(p.parts))


def _names(path: Path) -> list[str]:
    return [n.strip() for n in path.read_text().replace("\n", ",").split(",") if n.strip()]


def prepare_oscd(val_cities: int = 3) -> dict:
    """Stack the 10 m resampled bands of each city. The official test cities stay untouched."""
    raw, out = raw_dir() / "oscd", processed_dir() / "oscd"
    train, test = _names(_find(raw, "train.txt")), _names(_find(raw, "test.txt"))
    if set(train) & set(test):
        raise ValueError("the official OSCD split has cities on both sides")
    held = set(np.random.default_rng(0).choice(sorted(train), val_cities, replace=False))
    rows = []
    for city in sorted(train + test):
        folder = _find(raw, "train.txt").parent / city
        mask_path = next(p for p in raw.rglob("cm.png") if p.parent.parent.name == city)
        mask = np.asarray(Image.open(mask_path).convert("L")) > 127
        target = out / city
        for name, source in (("before", "imgs_1_rect"), ("after", "imgs_2_rect")):
            layers = []
            for band in CANONICAL:
                matches = sorted((folder / source).glob(f"*{band}.tif"))
                if len(matches) != 1:
                    raise ValueError(f"{city}/{source}: {len(matches)} files for {band}")
                with rasterio.open(matches[0]) as src:
                    layers.append(src.read(1))
                    grid = Grid.of(src)
            image = np.stack(layers)
            if image.shape[1:] != mask.shape:
                raise ValueError(f"{city}: image {image.shape[1:]} but mask {mask.shape}")
            write_geotiff(target / f"{name}.tif", image, grid, descriptions=list(CANONICAL))
        write_geotiff(target / "mask.tif", mask.astype(np.uint8), grid)
        dates = folder / "dates.txt"
        rows.append(
            {
                "id": city,
                "image": f"{city}/before.tif",
                "image_b": f"{city}/after.tif",
                "mask": f"{city}/mask.tif",
                "group": city,
                "change_share": float(mask.mean()),
                "split": "test" if city in test else "val" if city in held else "train",
                "dates": dates.read_text().strip().replace("\n", " ") if dates.exists() else "",
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "index.csv", index=False)
    return {
        "cities": frame["split"].value_counts().to_dict(),
        "validation": sorted(held),
        "change_share": round(float(frame["change_share"].mean()), 4),
    }


def prepare_levir() -> dict:
    """Index the official folders. Images are read in place, so nothing is copied."""
    raw, out = raw_dir() / "levir_cd", processed_dir() / "levir_cd"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for part in ("train", "val", "test"):
        before = sorted((raw / part / "A").glob("*.png"))
        if not before:
            raise FileNotFoundError(f"no images in {raw / part / 'A'}")
        (out / part).mkdir(exist_ok=True)
        for path in before:
            label = np.asarray(Image.open(raw / part / "label" / path.name).convert("L")) > 127
            mask = out / part / f"{path.stem}.tif"
            write_geotiff(
                mask, label.astype(np.uint8), Grid(None, rasterio.Affine.identity(), *label.shape)
            )
            relative = Path("../../raw/levir_cd") / part
            # No region names are published per file, so each image is its own bootstrap group.
            rows.append(
                {
                    "id": path.stem,
                    "image": str(relative / "A" / path.name),
                    "image_b": str(relative / "B" / path.name),
                    "mask": f"{part}/{mask.name}",
                    "split": part,
                    "group": path.stem,
                }
            )
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    return {"pairs": len(rows)}
