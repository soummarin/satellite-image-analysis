"""Digital numbers to top-of-atmosphere reflectance, and spectral indices."""

from __future__ import annotations

from datetime import date

import numpy as np

QUANTIFICATION = 10_000.0
OFFSET_START = date(2022, 1, 25)  # processing baseline 04.00
OFFSET_DN = 1000


def remove_offset(dn: np.ndarray, baseline: float | None, already_harmonised: bool) -> np.ndarray:
    """Subtract the offset added from baseline 04.00, keeping 0 as no-data.

    Without this, a pair that straddles January 2022 differs by 0.1 reflectance everywhere,
    which a change detector reads as change.
    """
    if already_harmonised or baseline is None or baseline < 4.0:
        return dn
    signed = dn.astype(np.int32)
    return np.where(signed == 0, 0, np.clip(signed - OFFSET_DN, 1, None)).astype(dn.dtype)


def to_reflectance(dn: np.ndarray) -> np.ndarray:
    return dn.astype(np.float32) / QUANTIFICATION


def normalised_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float32), b.astype(np.float32)
    total = a + b
    return np.divide(a - b, total, out=np.zeros_like(total), where=np.abs(total) > 1e-6)


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """Vegetation index from B08 and B04."""
    return normalised_difference(nir, red)


def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Open-water index from B03 and B08 (McFeeters)."""
    return normalised_difference(green, nir)


# Typical clear-sky path reflectance of red, green and blue at the top of the atmosphere.
HAZE = np.array([0.02, 0.045, 0.065], np.float32)[:, None, None]


def display_rgb(reflectance: np.ndarray, span: float = 0.2) -> np.ndarray:
    """(3, H, W) red, green, blue reflectance to (H, W, 3) uint8.

    A fixed haze offset and stretch, so two dates stay visually comparable. Display only.
    """
    scaled = np.clip(np.moveaxis((reflectance - HAZE) / span, 0, -1), 0, 1)
    return (scaled**0.65 * 255).astype(np.uint8)
