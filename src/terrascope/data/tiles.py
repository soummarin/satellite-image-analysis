"""Image tiles with pixel masks, for segmentation and change detection.

Both tasks read ``processed/<dataset>/index.csv`` with the columns ``id, image, mask, split,
group`` and, for change detection, ``image_b``. Paths are relative to that folder. ``group`` is
the city or region used for resampling.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

from terrascope.preprocessing.bands import indices
from terrascope.preprocessing.radiometry import QUANTIFICATION
from terrascope.utils.paths import processed_dir

IGNORE = 255
DW_CLASSES = [
    "Water",
    "Trees",
    "Grass",
    "FloodedVegetation",
    "Crops",
    "ShrubScrub",
    "Built",
    "Bare",
    "SnowIce",
]


def dw_mask(raw: np.ndarray) -> np.ndarray:
    """Dynamic World markup (0 none, 1..9 classes, 10 cloud) to 0..8 with 255 ignored."""
    out = np.full(raw.shape, IGNORE, np.uint8)
    valid = (raw >= 1) & (raw <= 9)
    out[valid] = raw[valid] - 1
    return out


class RasterTiles(Dataset):
    """Random crops for training, whole images for evaluation."""

    def __init__(
        self,
        dataset: str,
        part: str,
        bands: tuple[str, ...],
        crop: int | None,
        crops_per_image: int = 1,
        limit: int | None = None,
        scale: float | None = None,
        hold_out: str | None = None,
    ):
        self.root = processed_dir() / dataset
        if not (self.root / "index.csv").exists():
            raise FileNotFoundError(f"Run: python scripts/prepare_data.py {dataset}")
        frame = pd.read_csv(self.root / "index.csv")
        if hold_out:  # train and validate elsewhere, test only inside the held-out region
            inside = frame["region"] == hold_out
            frame = frame[inside if part == "test" else ~inside]
        frame = frame[frame["split"] == part]
        if limit and limit < len(frame):
            frame = frame.sample(limit, random_state=0)
        if frame.empty:
            raise ValueError(f"{dataset} has no {part} images")
        self.frame = frame.reset_index(drop=True)
        self.pairs = "image_b" in frame.columns
        self.rgb = dataset == "levir_cd"
        self.bands = [0, 1, 2] if self.rgb else indices(bands)
        self.scale = scale or (255.0 if self.rgb else QUANTIFICATION)
        self.crop, self.repeat = crop, crops_per_image if crop else 1

    def __len__(self) -> int:
        return len(self.frame) * self.repeat

    def _read(self, path: str, window, channels: list[int] | None) -> np.ndarray:
        with rasterio.open(self.root / path) as src:
            return src.read(
                [c + 1 for c in channels] if channels else 1,
                window=window,
                boundless=window is not None,
                fill_value=0 if channels else IGNORE,
            )

    def __getitem__(self, item: int):
        row = self.frame.iloc[item % len(self.frame)]
        window = None
        if self.crop:
            with rasterio.open(self.root / row["mask"]) as src:
                height, width = src.shape
            top, left = (
                int(torch.randint(0, max(n - self.crop, 0) + 1, ())) for n in (height, width)
            )
            window = rasterio.windows.Window(left, top, self.crop, self.crop)
        images = [
            torch.from_numpy(self._read(row[c], window, self.bands).astype(np.float32) / self.scale)
            for c in (("image", "image_b") if self.pairs else ("image",))
        ]
        mask = torch.from_numpy(self._read(row["mask"], window, None).astype(np.int64))
        return (*images, mask)

    def statistics(self, sample: int = 40) -> tuple[list[float], list[float]]:
        """Per-band mean and spread over valid training pixels, both dates pooled."""
        picks = np.unique(
            np.linspace(0, len(self.frame) - 1, min(sample, len(self.frame))).astype(int)
        )
        columns = ("image", "image_b") if self.pairs else ("image",)
        pixels = (
            np.concatenate(
                [
                    self._read(self.frame.iloc[i][c], None, self.bands).reshape(
                        len(self.bands), -1
                    )[:, ::17]
                    for i in picks
                    for c in columns
                ],
                axis=1,
            ).astype(np.float64)
            / self.scale
        )
        pixels = pixels[:, pixels.any(0)]
        return pixels.mean(1).tolist(), pixels.std(1).tolist()
