"""Controlled synthetic cloud contamination.

Clouds are fractal noise thresholded to an exact cover, blended toward a bright, spectrally flat
reflectance. There are no shadows, no parallax and no adjacency effects, so results describe
sensitivity to occlusion, not performance under real clouds.
"""

from __future__ import annotations

import numpy as np

from terrascope.preprocessing.bands import CANONICAL

# Approximate top-of-atmosphere cloud reflectance. Lower in the shortwave infrared, where ice
# and water absorb, and in the water-vapour band. Illustrative, not measured.
CLOUD_REFLECTANCE = dict(
    zip(
        CANONICAL,
        (0.62, 0.60, 0.58, 0.60, 0.61, 0.62, 0.62, 0.61, 0.62, 0.30, 0.08, 0.38, 0.28),
        strict=True,
    )
)


def fractal_noise(height: int, width: int, rng: np.random.Generator, octaves: int = 4):
    from scipy.ndimage import zoom

    field = np.zeros((height, width), np.float32)
    for level in range(octaves):
        cells = 2 ** (level + 1) + 1
        coarse = rng.random((cells, cells), dtype=np.float32)
        layer = zoom(coarse, (height / cells, width / cells), order=1)
        field += layer[:height, :width] / 2**level
    return field


def cloud_alpha(
    height: int,
    width: int,
    cover: float,
    rng: np.random.Generator,
    opacity: float = 0.9,
    softness: float = 0.15,
) -> np.ndarray:
    """Opacity map whose non-zero share equals ``cover``."""
    if not 0 <= cover <= 1:
        raise ValueError("cover must lie between 0 and 1")
    if cover == 0:
        return np.zeros((height, width), np.float32)
    noise = fractal_noise(height, width, rng)
    order = np.argsort(-noise, axis=None)
    keep = max(1, round(cover * noise.size))
    edge = noise.flat[order[keep - 1]]
    alpha = np.zeros_like(noise)
    inside = order[:keep]
    alpha.flat[inside] = np.clip((noise.flat[inside] - edge) / softness, 0.15, 1) * opacity
    return alpha


def add_clouds(
    reflectance: np.ndarray, bands: tuple[str, ...], cover: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return the contaminated (C, H, W) reflectance and the opacity map."""
    alpha = cloud_alpha(*reflectance.shape[-2:], cover, rng)
    cloud = np.array([CLOUD_REFLECTANCE[b] for b in bands], np.float32)[:, None, None]
    return reflectance * (1 - alpha) + cloud * alpha, alpha
