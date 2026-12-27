"""Learned change detectors. Both share one encoder between dates and return two-class logits."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from terrascope.segmentation.mit import MixTransformer, MLPDecoder
from terrascope.segmentation.models import ResNetFeatures, UNetDecoder


class SiameseUNet(nn.Module):
    """U-Net fed with absolute feature differences (after FC-Siam-diff, Daudt et al., 2018)."""

    def __init__(self, bands: tuple[str, ...], dropout: float, init: str):
        super().__init__()
        self.encoder = ResNetFeatures(bands, init)
        self.decoder = UNetDecoder(classes=2, dropout=dropout)

    def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        both = self.encoder(torch.cat([before, after]))  # one pass keeps batch norm shared
        difference = [(b - a).abs() for a, b in (f.chunk(2) for f in both)]
        return self.decoder(difference, before.shape[-2:])


class CompactChangeFormer(nn.Module):
    """A small transformer inspired by ChangeFormer (Bandara and Patel, 2022).

    Written from the paper. It is about a tenth of the published size, with narrower stages and
    one difference module per scale, so its scores say nothing about the original model.
    """

    def __init__(self, channels: int, dropout: float):
        super().__init__()
        dims = (32, 64, 128, 192)
        self.encoder = MixTransformer(channels, dims=dims, heads=(1, 2, 4, 6))
        self.difference = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(2 * d, d, 3, padding=1, bias=False),
                nn.BatchNorm2d(d),
                nn.ReLU(inplace=True),
            )
            for d in dims
        )
        self.decoder = MLPDecoder(dims, 2, dropout=dropout)

    def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        both = self.encoder(torch.cat([before, after]))
        merged = [d(torch.cat(f.chunk(2), 1)) for d, f in zip(self.difference, both, strict=True)]
        return F.interpolate(
            self.decoder(merged), before.shape[-2:], mode="bilinear", align_corners=False
        )


def build_change_detector(
    arch: str, bands: tuple[str, ...], classes: int = 2, dropout: float = 0.2, init: str = "scratch"
) -> nn.Module:
    if classes != 2:
        raise ValueError("change detection is binary")
    if arch == "siamese_unet":
        return SiameseUNet(bands, dropout, init)
    if arch == "compact_changeformer":
        if init != "scratch":
            raise ValueError("compact_changeformer has no pretrained weights")
        return CompactChangeFormer(len(bands), dropout)
    raise ValueError(f"unknown change detector {arch!r}")
