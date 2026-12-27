"""Checks on the actual EuroSAT download. Skipped until it is prepared."""

import numpy as np
import pandas as pd
import pytest
import torch

from terrascope.data import eurosat
from terrascope.data.splits import leakage_report
from terrascope.preprocessing.bands import BAND_SETS, CANONICAL
from terrascope.preprocessing.radiometry import ndvi, ndwi
from terrascope.utils.paths import processed_dir, splits_dir

pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not (processed_dir() / "eurosat_ms" / "index.csv").exists(),
        reason="EuroSAT is not prepared",
    ),
]


@pytest.fixture(scope="module")
def test_part():
    return eurosat.EuroSAT("spatial_v1", "test", BAND_SETS["all"])


def test_split_matches_the_committed_file_and_does_not_leak():
    index = pd.read_csv(processed_dir() / "eurosat_ms" / "index.csv")
    split = pd.read_csv(splits_dir() / "eurosat_spatial_v1.csv")
    assert (index["filename"] == split["filename"]).all() and len(index) == 27000
    report = leakage_report(index, split["split"])
    assert report["test"]["min_km"] >= 5 and report["test"]["touching_share"] == 0


def test_band_order_is_physically_right(test_part):
    """Forest must be green in NDVI, water in NDWI, and B8A must resemble B08."""
    x = test_part.load(np.arange(0, len(test_part), 5))
    y = test_part.labels[::5]
    band = {b: x[:, i] for i, b in enumerate(CANONICAL)}
    names = eurosat.CLASSES
    assert ndvi(band["B08"], band["B04"])[y == names.index("Forest")].mean() > 0.4
    assert ndwi(band["B03"], band["B08"])[y == names.index("SeaLake")].mean() > 0.3
    assert np.corrcoef(band["B08"].mean((1, 2)), band["B8A"].mean((1, 2)))[0, 1] > 0.98
    assert band["B10"].mean() < 0.005  # cirrus band: present and dark, as in Level-1C


def test_loading_keeps_requested_order(test_part):
    picks = np.array([40, 3, 17])
    x = test_part.load(picks)
    assert all(np.array_equal(x[i], test_part.load(picks[i : i + 1])[0]) for i in range(3))


def test_block_names_reload_without_pickle(test_part, tmp_path):
    from terrascope.data.splits import blocks
    from terrascope.training.engine import evaluate

    class Constant(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(len(x), 10)

    part = eurosat.EuroSAT("spatial_v1", "test", BAND_SETS["rgb"], limit=100)
    batch = [(torch.from_numpy(part.load(np.arange(len(part)))), torch.from_numpy(part.labels))]
    _, arrays = evaluate(
        Constant(), batch, part, lambda x: x, "classification", torch.device("cpu")
    )
    np.savez(tmp_path / "x.npz", **arrays)
    names = np.load(tmp_path / "x.npz")["groups"]
    assert set(names) == set(blocks(part.frame))
