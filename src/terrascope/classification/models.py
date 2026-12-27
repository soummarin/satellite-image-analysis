"""Patch classifiers: a small CNN, ResNet18 and EfficientNet-B0, for any number of bands."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import efficientnet_b0, resnet18

from terrascope.preprocessing.bands import CANONICAL, indices


class SmallCNN(nn.Module):
    """Four convolution blocks, about 0.4 million parameters: the learned baseline."""

    def __init__(self, channels: int, classes: int, dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        width_in = channels
        for width in (32, 64, 128, 256):
            layers += [
                nn.Conv2d(width_in, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            width_in = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def adapt_first_conv(conv: nn.Conv2d, channels: int, bands: tuple[str, ...], init: str):
    """Rebuild the first convolution for another channel count.

    ``ssl4eo`` copies the filters of the matching bands. ``imagenet`` copies RGB filters where a
    band is red, green or blue and uses their mean elsewhere, rescaled to keep activation size.
    """
    new = nn.Conv2d(
        channels,
        conv.out_channels,
        conv.kernel_size,
        conv.stride,
        conv.padding,
        bias=conv.bias is not None,
    )
    if init == "imagenet":
        rgb = {"B04": 0, "B03": 1, "B02": 2}
        mean = conv.weight.data.mean(1)
        for i, band in enumerate(bands):
            new.weight.data[:, i] = conv.weight.data[:, rgb[band]] if band in rgb else mean
        new.weight.data *= 3 / channels
    return new


def load_ssl4eo(model: nn.Module, state: dict, bands: tuple[str, ...]) -> None:
    """Load a ResNet encoder pretrained on 13-band Sentinel-2 Level-1C (SSL4EO-S12)."""
    state = {k: v for k, v in state.items() if not k.startswith("fc.")}
    first = state["conv1.weight"]
    if first.shape[1] == 13:
        state["conv1.weight"] = first[:, indices(bands, CANONICAL)]
    elif first.shape[1] != len(bands):
        raise ValueError(f"checkpoint has {first.shape[1]} input bands, model has {len(bands)}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith("fc.") for k in missing):
        raise ValueError(f"checkpoint does not fit: missing {missing}, unexpected {unexpected}")


# Weights published by TorchGeo on Hugging Face, CC BY 4.0.
SSL4EO_RESNET18 = (
    "https://huggingface.co/torchgeo/resnet18_sentinel2_all_moco/resolve/main/"
    "resnet18_sentinel2_all_moco-59bfdff9.pth"
)


def resnet18_encoder(bands: tuple[str, ...], init: str) -> nn.Module:
    net = resnet18(weights="IMAGENET1K_V1" if init == "imagenet" else None)
    net.conv1 = adapt_first_conv(net.conv1, len(bands), bands, init)
    if init == "ssl4eo":
        state = torch.hub.load_state_dict_from_url(
            SSL4EO_RESNET18, map_location="cpu", check_hash=True, weights_only=True
        )
        load_ssl4eo(net, state, bands)
    return net


def build_classifier(
    arch: str, bands: tuple[str, ...], classes: int, dropout: float = 0.2, init: str = "scratch"
) -> nn.Module:
    if init not in ("scratch", "imagenet", "ssl4eo"):
        raise ValueError(f"unknown initialisation {init!r}")
    if arch == "small_cnn":
        if init != "scratch":
            raise ValueError("small_cnn has no pretrained weights")
        return SmallCNN(len(bands), classes, dropout)
    if arch == "resnet18":
        net = resnet18_encoder(bands, init)
        net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, classes))
        return net
    if arch == "efficientnet_b0":
        if init == "ssl4eo":
            raise ValueError("SSL4EO-S12 weights exist for ResNet18, not EfficientNet-B0")
        net = efficientnet_b0(weights="IMAGENET1K_V1" if init == "imagenet" else None)
        net.features[0][0] = adapt_first_conv(net.features[0][0], len(bands), bands, init)
        net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(1280, classes))
        return net
    raise ValueError(f"unknown classifier {arch!r}")


def gradcam_layer(arch: str, model: nn.Module) -> nn.Module:
    """Last convolutional stage, the usual Grad-CAM target."""
    return {
        "small_cnn": lambda: model.features[-2],
        "resnet18": lambda: model.layer4[-1],
        "efficientnet_b0": lambda: model.features[-1],
    }[arch]()
