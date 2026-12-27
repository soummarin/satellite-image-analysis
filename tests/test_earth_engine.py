"""Earth Engine calls against a stand-in server. The real service needs an account."""

import io

import numpy as np
import pytest
import rasterio
from synthetic import scene_grid

from terrascope.geospatial import earth_engine as eng
from terrascope.geospatial.raster import Grid, write_geotiff


class FakeImage:
    def __init__(self, image_id):
        self.id = image_id

    def select(self, bands):
        assert bands[7:9] == ["B8", "B8A"] and bands[-1] == "B12"
        return self

    def toUint16(self):  # noqa: N802 - Earth Engine's own name
        return self


class FakeEngine:
    """Answers computePixels from one big raster, honouring the requested grid."""

    def __init__(self, scene, grid, folder):
        self.scene, self.grid, self.folder, self.data = scene, grid, folder, self
        self.requests = 0

    Image = FakeImage

    def computePixels(self, request):  # noqa: N802
        self.requests += 1
        a, d = request["grid"]["affineTransform"], request["grid"]["dimensions"]
        col = round((a["translateX"] - self.grid.transform.c) / 10)
        row = round((self.grid.transform.f - a["translateY"]) / 10)
        part = self.scene[:, row : row + d["height"], col : col + d["width"]]
        path = write_geotiff(
            self.folder / "r.tif", part, Grid(None, rasterio.Affine.identity(), *part.shape[1:])
        )
        return io.BytesIO(path.read_bytes()).getvalue()


def test_scene_is_cut_on_the_requested_grid(tmp_path):
    grid = scene_grid(300)
    scene = np.random.default_rng(0).integers(1, 9000, (13, 300, 300)).astype(np.uint16)
    fake = FakeEngine(scene, grid, tmp_path)
    assert np.array_equal(eng.read_scene(fake, "x", grid, tile=128), scene)
    assert fake.requests == 9


def test_missing_project_is_explained(monkeypatch):
    monkeypatch.delenv("EE_PROJECT", raising=False)
    with pytest.raises(RuntimeError, match="Install Earth Engine|EE_PROJECT"):
        eng.connect()
