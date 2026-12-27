import numpy as np
import pandas as pd
import pytest

from terrascope.data.splits import leakage_report, random_split, spatial_split


@pytest.fixture
def patches(rng):
    """Clusters of touching patches, like tiles cut from one scene."""
    centres = rng.uniform(0, 2_000_000, (120, 2))
    xy = np.concatenate(
        [c + 640 * np.stack(np.meshgrid(range(5), range(5)), -1).reshape(-1, 2) for c in centres]
    )
    return pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "label": rng.integers(0, 4, len(xy))})


def test_spatial_split_keeps_a_real_gap(patches):
    split = spatial_split(patches)
    report = leakage_report(patches, split)
    assert report["test"]["min_km"] >= 5 and report["val"]["min_km"] >= 5
    assert report["test"]["touching_share"] == 0
    assert 0.5 < (split == "train").mean() < 0.7
    assert 0.12 < (split == "test").mean() < 0.28


def test_random_split_is_shown_to_leak(patches):
    assert leakage_report(patches, random_split(patches))["test"]["touching_share"] > 0.9


def test_spatial_split_is_deterministic(patches):
    assert spatial_split(patches).equals(spatial_split(patches))
