"""Dataset converters against miniature copies of the official folder layouts."""

import numpy as np
import pandas as pd
import pytest
import rasterio
from PIL import Image
from synthetic import scene_grid

from terrascope.data.download import DownloadError, safe_extract
from terrascope.data.prepare_pairs import prepare_levir, prepare_oscd
from terrascope.data.tiles import RasterTiles
from terrascope.geospatial.raster import write_geotiff
from terrascope.preprocessing.bands import BAND_SETS, CANONICAL
from terrascope.utils.paths import processed_dir, raw_dir

PREFIX = "Onera Satellite Change Detection dataset - "


@pytest.fixture
def oscd_raw(workspace):
    images = raw_dir() / "oscd" / f"{PREFIX}Images"
    cities = [f"city{i}" for i in range(8)]
    for city in cities:
        for date in ("imgs_1_rect", "imgs_2_rect"):
            for i, band in enumerate(CANONICAL):
                write_geotiff(
                    images / city / date / f"{band}.tif",
                    np.full((40, 50), 100 * (i + 1), np.uint16),
                    scene_grid(40),
                )
        (images / city / "dates.txt").write_text("date_1: 20160101\ndate_2: 20180101\n")
        part = "Train" if city < "city6" else "Test"
        folder = raw_dir() / "oscd" / f"{PREFIX}{part} Labels" / city / "cm"
        folder.mkdir(parents=True)
        mask = np.zeros((40, 50), np.uint8)
        mask[:10, :10] = 255
        Image.fromarray(mask).save(folder / "cm.png")
    (images / "train.txt").write_text(",".join(cities[:6]))
    (images / "test.txt").write_text(",".join(cities[6:]))
    return images


def test_oscd_keeps_official_test_cities(oscd_raw):
    assert prepare_oscd(val_cities=2)["cities"] == {"train": 4, "test": 2, "val": 2}
    frame = pd.read_csv(processed_dir() / "oscd" / "index.csv")
    assert set(frame.loc[frame["split"] == "test", "id"]) == {"city6", "city7"}
    with rasterio.open(processed_dir() / "oscd" / "city0" / "before.tif") as src:
        assert src.descriptions == CANONICAL and src.read(9).max() == 900  # B8A in ninth place
    before, _, mask = RasterTiles("oscd", "test", BAND_SETS["rgb"], None)[0]
    assert before[:, 0, 0].tolist() == pytest.approx([0.04, 0.03, 0.02])
    assert mask.sum() == 100


def test_oscd_refuses_overlapping_split(oscd_raw):
    (oscd_raw / "test.txt").write_text("city0,city7")
    with pytest.raises(ValueError, match="both sides"):
        prepare_oscd()


def test_levir_pairs(workspace):
    for part in ("train", "val", "test"):
        for kind in ("A", "B", "label"):
            folder = raw_dir() / "levir_cd" / part / kind
            folder.mkdir(parents=True)
            shape = (32, 32) if kind == "label" else (32, 32, 3)
            Image.fromarray(np.full(shape, 255, np.uint8)).save(folder / f"{part}_1.png")
    assert prepare_levir() == {"pairs": 3}
    before, after, mask = RasterTiles("levir_cd", "val", BAND_SETS["rgb"], 16)[0]
    assert before.shape == after.shape == (3, 16, 16) and before.max() == 1
    assert mask.unique().tolist() == [1]


def test_zip_cannot_escape_its_folder(tmp_path):
    import zipfile

    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../evil.txt", "x")
    with pytest.raises(DownloadError, match="unsafe path"):
        safe_extract(archive, tmp_path / "out")
