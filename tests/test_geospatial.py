import numpy as np
import pytest
import rasterio
from affine import Affine
from pyproj import CRS, Transformer
from shapely.geometry import box

from terrascope.geospatial.alignment import shift_test
from terrascope.geospatial.earth_engine import SITES, box_grid
from terrascope.geospatial.polygons import geodesic_area, mask_to_polygons
from terrascope.geospatial.raster import (
    AlignmentError,
    Grid,
    align_to,
    class_areas,
    misalignment,
    write_geotiff,
)

# Algerian wilaya-scale check: a 0.1 degree cell at 34.9 N has a closed-form area on WGS84.
A, F = 6378137.0, 1 / 298.257223563
E2 = F * (2 - F)


def ellipsoid_cell(south: float, north: float, width_deg: float) -> float:
    """Exact area between two parallels and two meridians."""
    e = np.sqrt(E2)

    def q(lat):
        s = np.sin(np.radians(lat))
        return (1 - E2) * (s / (1 - E2 * s * s) - np.log((1 - e * s) / (1 + e * s)) / (2 * e))

    return A**2 / 2 * (q(north) - q(south)) * np.radians(width_deg)


@pytest.mark.parametrize("epsg", [32630, 4326, 3857, 3035])
def test_area_matches_known_polygon_in_any_projection(epsg):
    """Tolerance 0.5%. Web Mercator would be about 48% too large if pixels were just counted."""
    west, south, east, north = -1.40, 34.80, -1.30, 34.90
    known = ellipsoid_cell(south, north, east - west)
    to = Transformer.from_crs(4326, epsg, always_xy=True)
    left, bottom, right, top = to.transform_bounds(west, south, east, north)
    size = (right - left) / 1000
    grid = Grid(
        CRS.from_epsg(epsg),
        Affine(size, 0, left, 0, -size, top),
        int(np.ceil((top - bottom) / size)),
        1000,
    )
    cols, rows = np.meshgrid(np.arange(grid.width) + 0.5, np.arange(grid.height) + 0.5)
    back = Transformer.from_crs(epsg, 4326, always_xy=True)
    lon, lat = back.transform(*(grid.transform @ (cols, rows)))
    mask = ((lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)).astype(np.uint8)
    assert class_areas(mask, grid, 2)[1] == pytest.approx(known, rel=0.005)
    assert geodesic_area(box(west, south, east, north)) == pytest.approx(known, rel=0.005)


def test_area_needs_coordinates():
    with pytest.raises(ValueError, match="coordinate reference system"):
        Grid(None, Affine.identity(), 4, 4).pixel_area_m2()


def test_polygons_agree_with_raster_area(utm_grid):
    mask = np.zeros((100, 120), np.uint8)
    mask[10:30, 20:60] = 1
    mask[70:72, 5:7] = 1
    frame = mask_to_polygons(mask, utm_grid, values=[1], score=np.full(mask.shape, 0.8))
    assert len(frame) == 2 and frame.crs.to_epsg() == 4326
    assert frame["area_m2"].sum() == pytest.approx(class_areas(mask, utm_grid, 2)[1], rel=1e-3)
    assert frame["mean_score"].tolist() == pytest.approx([0.8, 0.8])
    assert len(mask_to_polygons(mask, utm_grid, min_area_m2=1000, values=[1])) == 1
    assert mask_to_polygons(np.zeros_like(mask), utm_grid, values=[1]).empty


def test_geotiff_round_trip(tmp_path, utm_grid, rng):
    data = rng.random((2, 100, 120)).astype(np.float32)
    path = write_geotiff(
        tmp_path / "x.tif",
        data,
        utm_grid,
        nodata=-1,
        descriptions=["a", "b"],
        tags={"run_id": "r1"},
    )
    with rasterio.open(path) as src:
        assert np.array_equal(src.read(), data)
        assert Grid.of(src) == utm_grid
        assert src.descriptions == ("a", "b") and src.tags()["run_id"] == "r1"


def test_misalignment_reasons(utm_grid):
    assert misalignment(utm_grid, utm_grid) == []
    moved = Grid(utm_grid.crs, utm_grid.transform @ Affine.translation(1, 0), 100, 120)
    other = Grid(CRS.from_epsg(32631), utm_grid.transform, 100, 90)
    assert misalignment(utm_grid, moved) == ["different origin or pixel size"]
    assert len(misalignment(utm_grid, other)) == 2


def test_align_to_recovers_a_shifted_image(utm_grid, rng):
    image = rng.integers(1, 1000, (1, 100, 120)).astype(np.uint16)
    moved = Grid(utm_grid.crs, utm_grid.transform @ Affine.translation(10, 5), 60, 60)
    out = align_to(image, utm_grid, moved, categorical=True)
    assert np.array_equal(out[0], image[0, 5:65, 10:70])
    with pytest.raises(AlignmentError):
        align_to(image, Grid(None, Affine.identity(), 100, 120), moved)


def test_shift_test_accepts_a_match_and_rejects_a_moved_mask(rng):
    from terrascope.preprocessing.clouds import fractal_noise

    mask = (fractal_noise(200, 200, rng, 5) * 2).astype(np.uint8)
    image = np.stack([mask * g + rng.normal(0, 0.5, mask.shape) for g in (1.0, -0.5)]) + 10
    assert shift_test(image, mask)["status"] == "aligned"
    assert shift_test(image, np.roll(mask, 6, 1))["status"] == "suspect"


@pytest.mark.parametrize(("site", "epsg"), [("tlemcen", 32630), ("oran", 32630)])
def test_case_study_grids(site, epsg):
    grid = box_grid(SITES[site])
    assert grid.crs.to_epsg() == epsg
    west, south, east, north = grid.bounds_wgs84()
    assert west <= SITES[site][0] and north >= SITES[site][3]
    assert grid.resolution_m() == pytest.approx((10, 10), rel=0.002)
