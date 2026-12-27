"""Small generated inputs. They check code paths only and never feed a reported result."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from affine import Affine
from pyproj import CRS

from terrascope.geospatial.raster import Grid

torch.set_num_threads(1)  # leaves a core free for a training run


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def utm_grid() -> Grid:
    """10 m grid near Tlemcen, Algeria (UTM zone 30N)."""
    return Grid(CRS.from_epsg(32630), Affine(10, 0, 650000, 0, -10, 3870000), 100, 120)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Send every write to a temporary folder."""
    for name in ("DATA", "RESULTS", "MODELS", "PREDICTIONS"):
        monkeypatch.setenv(f"TERRASCOPE_{name}", str(tmp_path / name.lower()))
    return tmp_path
