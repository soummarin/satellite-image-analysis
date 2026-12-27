"""Mix Transformer B0 encoder and SegFormer decoder, written from the paper (Xie et al., 2021).

The published weights are licensed for non-commercial use, so none are loaded.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Attention(nn.Module):
    """Self-attention whose keys and values are spatially reduced."""

    def __init__(self, dim: int, heads: int, reduction: int):
        super().__init__()
        self.heads = heads
        self.q, self.kv, self.out = (
            nn.Linear(dim, dim),
            nn.Linear(dim, dim * 2),
            nn.Linear(dim, dim),
        )
        self.reduce = nn.Conv2d(dim, dim, reduction, reduction) if reduction > 1 else None
        self.norm = nn.LayerNorm(dim) if reduction > 1 else None

    def forward(self, x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        b, n, c = x.shape
        source = x
        if self.reduce is not None:
            source = self.reduce(x.transpose(1, 2).reshape(b, c, *size))
            source = self.norm(source.flatten(2).transpose(1, 2))
        q = self.q(x).reshape(b, n, self.heads, -1).transpose(1, 2)
        k, v = self.kv(source).reshape(b, -1, 2, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        return self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))


class MixFFN(nn.Module):
    """Feed-forward layer with a depthwise convolution in place of position embeddings."""

    def __init__(self, dim: int, ratio: int = 4):
        super().__init__()
        self.up = nn.Linear(dim, dim * ratio)
        self.depthwise = nn.Conv2d(dim * ratio, dim * ratio, 3, padding=1, groups=dim * ratio)
        self.down = nn.Linear(dim * ratio, dim)

    def forward(self, x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        x = self.up(x)
        x = self.depthwise(x.transpose(1, 2).reshape(x.shape[0], -1, *size))
        return self.down(F.gelu(x.flatten(2).transpose(1, 2)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, reduction: int):
        super().__init__()
        self.norm1, self.attention = nn.LayerNorm(dim), Attention(dim, heads, reduction)
        self.norm2, self.ffn = nn.LayerNorm(dim), MixFFN(dim)

    def forward(self, x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), size)
        return x + self.ffn(self.norm2(x), size)


class MixTransformer(nn.Module):
    """Four stages at 1/4, 1/8, 1/16 and 1/32 resolution."""

    def __init__(
        self,
        channels: int,
        dims=(32, 64, 160, 256),
        depths=(2, 2, 2, 2),
        heads=(1, 2, 5, 8),
        reductions=(8, 4, 2, 1),
    ):
        super().__init__()
        self.dims = dims
        previous = (channels, *dims[:-1])
        self.patches = nn.ModuleList(
            nn.Conv2d(p, d, 7 if i == 0 else 3, 4 if i == 0 else 2, 3 if i == 0 else 1)
            for i, (p, d) in enumerate(zip(previous, dims, strict=True))
        )
        self.patch_norms = nn.ModuleList(nn.LayerNorm(d) for d in dims)
        self.blocks = nn.ModuleList(
            nn.ModuleList(Block(d, h, r) for _ in range(n))
            for d, n, h, r in zip(dims, depths, heads, reductions, strict=True)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(d) for d in dims)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = []
        for patch, patch_norm, blocks, norm in zip(
            self.patches, self.patch_norms, self.blocks, self.norms, strict=True
        ):
            x = patch(x)
            size = x.shape[-2:]
            tokens = patch_norm(x.flatten(2).transpose(1, 2))
            for block in blocks:
                tokens = block(tokens, size)
            x = norm(tokens).transpose(1, 2).reshape(x.shape[0], -1, *size)
            features.append(x)
        return features


class MLPDecoder(nn.Module):
    """Project all stages to one width, resize to 1/4 resolution and fuse."""

    def __init__(self, dims, classes: int, width: int = 128, dropout: float = 0.1):
        super().__init__()
        self.project = nn.ModuleList(nn.Conv2d(d, width, 1) for d in dims)
        self.fuse = nn.Sequential(
            nn.Conv2d(width * len(dims), width, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(width, classes, 1),
        )

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        size = features[0].shape[-2:]
        maps = [
            F.interpolate(p(f), size, mode="bilinear", align_corners=False)
            for p, f in zip(self.project, features, strict=True)
        ]
        return self.fuse(torch.cat(maps, 1))


class SegFormer(nn.Module):
    def __init__(self, channels: int, classes: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = MixTransformer(channels)
        self.decoder = MLPDecoder(self.encoder.dims, classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            self.decoder(self.encoder(x)), x.shape[-2:], mode="bilinear", align_corners=False
        )
