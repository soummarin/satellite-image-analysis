"""Fetch the exact Sentinel-2 scene behind each Dynamic World tile and test the match.

  python scripts/export_dw_imagery.py --check 20     alignment report on 20 expert test tiles
  python scripts/export_dw_imagery.py --train 1200   build the segmentation dataset

Dynamic World metadata names the source scene of every tile, so imagery is matched by scene ID and
cut on the tile's own pixel grid. Needs Earth Engine: see docs/setup.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import rasterio

from terrascope.data.tiles import dw_mask
from terrascope.geospatial.alignment import shift_test
from terrascope.geospatial.earth_engine import COLLECTION, connect, read_scene
from terrascope.geospatial.raster import Grid, write_geotiff
from terrascope.preprocessing.bands import CANONICAL
from terrascope.studies.pseudo_labels import region_of
from terrascope.utils.paths import processed_dir, raw_dir, results_dir


def test_tiles() -> pd.DataFrame:
    """The 409 expert consensus tiles, reserved for testing."""
    folder = raw_dir() / "dynamic_world_test" / "dw_test_zenodo"
    meta = pd.read_csv(folder / "meta.csv")
    return pd.DataFrame(
        {
            "id": meta["filename"],
            "scene": meta["s2_system_index"],
            "split": "test",
            "band": 2,
            "path": [folder / f"label_{n}.tif" for n in meta["filename"]],
        }
    )


def train_tiles(count: int, labeller: str) -> pd.DataFrame:
    """Human-labelled training tiles with their scene IDs, from the PANGAEA download.

    The PANGAEA archive could not be opened while this was written, so column names are detected
    and checked instead of assumed. If detection fails, the error lists what was found.
    """
    root = raw_dir() / "dynamic_world_train"
    files = {
        p.stem: p
        for p in root.rglob("*.tif")
        if ("non" in str(p).lower()) == (labeller == "non_expert")
    }
    if not files:
        raise FileNotFoundError(f"no {labeller} tiles below {root}; see docs/datasets.md")
    tables = [*root.rglob("*.xlsx"), *root.rglob("*.csv"), *root.rglob("*.tab")]
    scene_like = r"^\d{8}T\d{6}_\d{8}T\d{6}_T\w{5}$"
    for path in tables:
        frame = (
            pd.read_excel(path)
            if path.suffix == ".xlsx"
            else pd.read_csv(path, sep=None, engine="python", on_bad_lines="skip")
        )
        text = frame.select_dtypes(exclude="number").astype(str)
        scene = next((c for c in text if text[c].str.match(scene_like).mean() > 0.5), None)
        name = next(
            (
                c
                for c in text
                if text[c].map(lambda v: v.rsplit("/")[-1].removesuffix(".tif") in files).mean()
                > 0.2
            ),
            None,
        )
        if scene and name:
            ids = text[name].map(lambda v: v.rsplit("/")[-1].removesuffix(".tif"))
            found = pd.DataFrame({"id": ids, "scene": text[scene]})
            found = found[found["id"].isin(files) & found["scene"].str.match(scene_like)]
            found = found.drop_duplicates("id").sample(frac=1, random_state=0).head(count)
            split = np.where(np.arange(len(found)) % 6 == 0, "val", "train")
            return found.assign(split=split, band=1, path=found["id"].map(files))
    raise ValueError(f"no table with tile names and scene IDs among {[t.name for t in tables]}")


def fetch(ee, tile, out) -> dict:
    """Write image and mask for one tile and test their alignment."""
    with rasterio.open(tile.path) as src:
        mask, grid = dw_mask(src.read(tile.band)), Grid.of(src)
    image_path = out / f"{tile.id}_image.tif"
    if image_path.exists():
        with rasterio.open(image_path) as src:
            image = src.read()
    else:
        image = read_scene(ee, f"{COLLECTION}/{tile.scene}", grid)
        write_geotiff(
            image_path,
            image,
            grid,
            descriptions=list(CANONICAL),
            tags={"scene": tile.scene, "level": "L1C", "harmonised": True},
        )
        write_geotiff(out / f"{tile.id}_mask.tif", mask, grid)
    west, south, east, north = grid.bounds_wgs84()
    return {
        "id": tile.id,
        "scene": tile.scene,
        "image": image_path.name,
        "mask": f"{tile.id}_mask.tif",
        "split": tile.split,
        "region": region_of((west + east) / 2),
        "group": tile.id,
        "lon": (west + east) / 2,
        "lat": (south + north) / 2,
        "crs": grid.crs.to_string(),
        "empty_share": round(float((~image.any(0)).mean()), 4),
        **shift_test(image, mask),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--check", type=int, metavar="N")
    parser.add_argument("--train", type=int, metavar="N")
    parser.add_argument("--labeller", choices=["expert", "non_expert"], default="expert")
    args = parser.parse_args()
    if not (args.check or args.train):
        parser.error("choose --check or --train")
    out = processed_dir() / "dynamic_world_train"
    out.mkdir(parents=True, exist_ok=True)
    try:
        ee = connect()
        tiles = test_tiles()
        if args.check:
            tiles = tiles.sample(args.check, random_state=0)
        else:
            tiles = pd.concat([train_tiles(args.train, args.labeller), tiles])
    except (RuntimeError, FileNotFoundError, ValueError) as err:
        print(err)
        return 1
    rows = []
    for i, tile in enumerate(tiles.itertuples(), 1):
        for attempt in range(4):
            try:
                rows.append(fetch(ee, tile, out))
                break
            except Exception as err:  # noqa: BLE001 - quota and network errors share no type
                if attempt == 3:
                    rows.append({"id": tile.id, "scene": tile.scene, "status": f"failed: {err}"})
                time.sleep(2**attempt)
        print(f"{i}/{len(tiles)} {tile.id} {rows[-1]['status']}")
    frame = pd.DataFrame(rows)
    counts = frame["status"].value_counts().to_dict()
    report = {"tiles": len(frame), "status": counts, "rows": frame.to_dict("records")}
    folder = results_dir().parent / "summaries"
    (folder / ("dw_alignment_check.json" if args.check else "dw_alignment_full.json")).write_text(
        json.dumps(report, indent=2)
    )
    if args.train:  # only tiles that pass reach training
        frame[(frame["status"] == "aligned") & (frame["empty_share"] < 0.2)].to_csv(
            out / "index.csv", index=False
        )
    print(counts)
    usable = counts.get("aligned", 0) + counts.get("suspect", 0)
    return 0 if usable and counts.get("aligned", 0) / usable >= 0.9 else 1


if __name__ == "__main__":
    sys.exit(main())
