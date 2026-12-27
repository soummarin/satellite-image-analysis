"""U-Net and DeepLabV3+ on a ResNet18 encoder, and SegFormer-B0."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from terrascope.classification.models import resnet18_encoder
from terrascope.segmentation.mit import SegFormer


def conv_block(inputs: int, outputs: int, kernel: int = 3, dilation: int = 1) -> nn.Sequential:
    padding = dilation * (kernel // 2)
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, padding=padding, dilation=dilation, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class ResNetFeatures(nn.Module):
    """ResNet18 feature maps at 1/2, 1/4, 1/8, 1/16 and 1/32 resolution."""

    widths = (64, 64, 128, 256, 512)

    def __init__(self, bands: tuple[str, ...], init: str):
        super().__init__()
        net = resnet18_encoder(bands, init)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = [self.stem(x)]
        x = self.pool(features[0])
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class UNetDecoder(nn.Module):
    """Upsampling path with skip connections. Shared by U-Net and the Siamese U-Net."""

    def __init__(
        self,
        encoder=ResNetFeatures.widths,
        decoder=(256, 128, 64, 32, 16),
        classes: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        skips = (*encoder[-2::-1], 0)
        inputs = (encoder[-1], *decoder[:-1])
        self.blocks = nn.ModuleList(
            nn.Sequential(conv_block(i + s, o), conv_block(o, o))
            for i, s, o in zip(inputs, skips, decoder, strict=True)
        )
        self.head = nn.Sequential(nn.Dropout2d(dropout), nn.Conv2d(decoder[-1], classes, 1))

    def forward(self, features: list[torch.Tensor], size: tuple[int, int]) -> torch.Tensor:
        x = features[-1]
        targets = [*features[-2::-1], None]
        for block, skip in zip(self.blocks, targets, strict=True):
            shape = skip.shape[-2:] if skip is not None else size
            x = F.interpolate(x, shape, mode="bilinear", align_corners=False)
            x = block(x if skip is None else torch.cat([x, skip], 1))
        return self.head(x)


class UNet(nn.Module):
    def __init__(self, bands: tuple[str, ...], classes: int, dropout: float, init: str):
        super().__init__()
        self.encoder = ResNetFeatures(bands, init)
        self.decoder = UNetDecoder(classes=classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x), x.shape[-2:])


class ASPP(nn.Module):
    """Parallel dilated convolutions plus image-level context."""

    def __init__(self, inputs: int, outputs: int = 128, rates=(6, 12, 18), dropout: float = 0.2):
        super().__init__()
        self.branches = nn.ModuleList(
            [conv_block(inputs, outputs, 1), *(conv_block(inputs, outputs, 3, r) for r in rates)]
        )
        self.context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(inputs, outputs, 1), nn.ReLU(inplace=True)
        )
        self.project = nn.Sequential(
            conv_block(outputs * (len(rates) + 2), outputs, 1), nn.Dropout2d(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        context = self.context(x).expand(-1, -1, *x.shape[-2:])
        return self.project(torch.cat([*(b(x) for b in self.branches), context], 1))


class DeepLabV3Plus(nn.Module):
    """ASPP on 1/16 features, refined with 1/4 features."""

    def __init__(self, bands: tuple[str, ...], classes: int, dropout: float, init: str):
        super().__init__()
        self.encoder = ResNetFeatures(bands, init)
        # Trade the last stride for dilation, which keeps the output at 1/16 resolution.
        last = self.encoder.stages[3]
        for module in last.modules():
            if isinstance(module, nn.Conv2d):
                module.stride = (1, 1)
        for conv in (last[0].conv2, last[1].conv1, last[1].conv2):
            conv.dilation, conv.padding = (2, 2), (2, 2)
        self.aspp = ASPP(512, dropout=dropout)
        self.low = conv_block(64, 48, 1)
        self.head = nn.Sequential(
            conv_block(128 + 48, 128),
            conv_block(128, 128),
            nn.Dropout2d(dropout),
            nn.Conv2d(128, classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        low = self.low(features[1])
        deep = F.interpolate(
            self.aspp(features[-1]), low.shape[-2:], mode="bilinear", align_corners=False
        )
        return F.interpolate(
            self.head(torch.cat([deep, low], 1)), x.shape[-2:], mode="bilinear", align_corners=False
        )


def build_segmenter(
    arch: str, bands: tuple[str, ...], classes: int, dropout: float = 0.2, init: str = "scratch"
) -> nn.Module:
    if arch == "unet":
        return UNet(bands, classes, dropout, init)
    if arch == "deeplabv3plus":
        return DeepLabV3Plus(bands, classes, dropout, init)
    if arch == "segformer_b0":
        if init != "scratch":
            raise ValueError("segformer_b0 is trained from scratch: its weights are non-commercial")
        return SegFormer(len(bands), classes, dropout)
    raise ValueError(f"unknown segmentation model {arch!r}")
