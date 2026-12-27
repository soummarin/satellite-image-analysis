"""Sentinel-2 band order and band sets.

Every array in TerraScope uses ``CANONICAL`` order. Source files do not: EuroSAT stores B8A last.
Reading them in file order would silently feed the wrong wavelength to a model.
"""

from __future__ import annotations

from collections.abc import Sequence

CANONICAL = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
)
EUROSAT_FILE_ORDER = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B09",
    "B10",
    "B11",
    "B12",
    "B8A",
)
RESOLUTION_M = dict(
    B01=60,
    B02=10,
    B03=10,
    B04=10,
    B05=20,
    B06=20,
    B07=20,
    B08=10,
    B8A=20,
    B09=60,
    B10=60,
    B11=20,
    B12=20,
)
WAVELENGTH_NM = dict(
    B01=443,
    B02=490,
    B03=560,
    B04=665,
    B05=705,
    B06=740,
    B07=783,
    B08=842,
    B8A=865,
    B09=945,
    B10=1375,
    B11=1610,
    B12=2190,
)

BAND_SETS: dict[str, tuple[str, ...]] = {
    "rgb": ("B04", "B03", "B02"),
    # The 60 m bands describe the atmosphere more than the surface, so "ms" leaves them out.
    "ms": ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"),
    "all": CANONICAL,
}


def resolve(bands: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(bands, str):
        if bands not in BAND_SETS:
            raise ValueError(f"unknown band set {bands!r}; choose from {sorted(BAND_SETS)}")
        return BAND_SETS[bands]
    if unknown := set(bands) - set(CANONICAL):
        raise ValueError(f"unknown bands {sorted(unknown)}")
    return tuple(bands)


def indices(bands: str | Sequence[str], order: Sequence[str] = CANONICAL) -> list[int]:
    """Positions of the wanted bands inside an array stored in ``order``."""
    position = {name: i for i, name in enumerate(order)}
    wanted = resolve(bands)
    if missing := [b for b in wanted if b not in position]:
        raise ValueError(f"the image lacks bands {missing}")
    return [position[b] for b in wanted]
