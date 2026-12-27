import numpy as np
import pytest

from terrascope.preprocessing import bands, clouds, radiometry


def test_eurosat_file_order_puts_b8a_last():
    picked = bands.indices("all", bands.EUROSAT_FILE_ORDER)
    assert [bands.EUROSAT_FILE_ORDER[i] for i in picked] == list(bands.CANONICAL)
    assert picked[8] == 12  # B8A sits at the end of the file


def test_missing_and_unknown_bands_are_refused():
    with pytest.raises(ValueError, match="lacks bands"):
        bands.indices("ms", ("B02", "B03", "B04"))
    with pytest.raises(ValueError, match="unknown band set"):
        bands.resolve("infrared")


def test_offset_removed_only_when_needed():
    dn = np.array([0, 500, 1500, 3000], np.uint16)
    assert radiometry.remove_offset(dn, 4.0, False).tolist() == [0, 1, 500, 2000]
    assert radiometry.remove_offset(dn, 3.01, False).tolist() == dn.tolist()
    assert radiometry.remove_offset(dn, 5.1, True).tolist() == dn.tolist()


def test_indices_have_expected_sign():
    assert radiometry.ndvi(np.array([0.4]), np.array([0.05]))[0] > 0.7
    assert radiometry.ndwi(np.array([0.1]), np.array([0.02]))[0] > 0.6
    assert radiometry.ndvi(np.zeros(2), np.zeros(2)).tolist() == [0, 0]


@pytest.mark.parametrize("cover", [0, 0.05, 0.2, 0.4, 1])
def test_cloud_cover_is_exact(rng, cover):
    alpha = clouds.cloud_alpha(64, 64, cover, rng)
    assert (alpha > 0).mean() == pytest.approx(cover, abs=1 / 4096)


def test_clouds_leave_clear_pixels_unchanged(rng):
    image = np.full((3, 64, 64), 0.1, np.float32)
    cloudy, alpha = clouds.add_clouds(image, ("B04", "B03", "B02"), 0.3, rng)
    assert np.allclose(cloudy[:, alpha == 0], 0.1)
    assert (cloudy[:, alpha > 0] > 0.1).all()
