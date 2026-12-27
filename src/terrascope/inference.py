"""Prediction from trained checkpoints, used by the API, scripts and notebooks alike."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from terrascope.classification.models import gradcam_layer
from terrascope.explainability.gradcam import grad_cam
from terrascope.training.engine import Normaliser, forward_padded, load_checkpoint
from terrascope.uncertainty.estimators import enable_dropout, entropy, mutual_information
from terrascope.utils.runtime import pick_device


class IncompatibleImageError(ValueError):
    """The image cannot be used with this model. The message says why."""


def check_input(spec: dict, bands: list[str], resolution_m: float | None) -> list[str]:
    """Refuse missing bands and wrong resolution. Return warnings for what cannot be checked."""
    if missing := [b for b in spec["bands"] if b not in bands]:
        raise IncompatibleImageError(
            f"This model needs bands {', '.join(missing)}, which the image does not have."
        )
    if resolution_m is None:
        return [f"The image has no coordinates, so its {spec['gsd_m']} m resolution is assumed."]
    if not 0.75 <= resolution_m / spec["gsd_m"] <= 1.33:
        raise IncompatibleImageError(
            f"This model was trained at {spec['gsd_m']} m per pixel; "
            f"the image is {resolution_m:.2f} m."
        )
    return []


@dataclass
class Prediction:
    probabilities: np.ndarray  # (C,) or (C, H, W)
    entropy: np.ndarray
    disagreement: np.ndarray
    method: str


class Predictor:
    """One model, or several of the same kind used as an ensemble."""

    def __init__(self, checkpoints: list[Path], device: str = "auto"):
        self.device = pick_device(device)
        loaded = [load_checkpoint(p, self.device) for p in checkpoints]
        self.models, self.specs = [m for m, _ in loaded], [s for _, s in loaded]
        self.spec = self.specs[0]
        for spec in self.specs[1:]:
            if (spec["task"], spec["bands"]) != (self.spec["task"], self.spec["bands"]):
                raise ValueError("ensemble members must share task and bands")

    def _inputs(self, spec: dict, images: list[np.ndarray]) -> list[torch.Tensor]:
        norm = Normaliser(spec["mean"], spec["std"], self.device)
        tensors = [
            norm(torch.from_numpy(x.astype(np.float32))[None].to(self.device)) for x in images
        ]
        if spec["task"] == "classification" and spec["image_size"] != images[0].shape[-1]:
            size = (spec["image_size"],) * 2
            tensors = [torch.nn.functional.interpolate(t, size, mode="bilinear") for t in tensors]
        return tensors

    @torch.inference_mode()
    def _members(self, images: list[np.ndarray], passes: int) -> tuple[np.ndarray, str]:
        """(members, 1, C, ...) probabilities from an ensemble or from dropout passes."""
        if len(self.models) > 1:
            out = [
                forward_padded(m, self._inputs(s, images)).softmax(1)
                for m, s in zip(self.models, self.specs, strict=True)
            ]
            return torch.stack(out).cpu().numpy(), f"ensemble of {len(self.models)}"
        model, inputs = self.models[0], self._inputs(self.spec, images)
        active = enable_dropout(model)
        out = [forward_padded(model, inputs).softmax(1) for _ in range(passes if active else 1)]
        model.eval()
        return torch.stack(out).cpu().numpy(), f"Monte Carlo dropout, {passes} passes"

    def predict(self, *images: np.ndarray, passes: int = 12) -> Prediction:
        members, method = self._members(list(images), passes)
        mean = members.mean(0)
        return Prediction(mean[0], entropy(mean)[0], mutual_information(members)[0], method)

    def predict_large(
        self, *images: np.ndarray, window: int = 256, overlap: int = 32, passes: int = 12
    ) -> Prediction:
        """Tile a big image and blend overlapping windows with a tapered weight."""
        height, width = images[0].shape[-2:]
        if max(height, width) <= window:
            return self.predict(*images, passes=passes)
        ramp = np.minimum(np.arange(1, window + 1), np.arange(window, 0, -1)).astype(np.float32)
        ramp = np.minimum(ramp / overlap, 1)
        classes = len(self.spec["classes"])
        total = np.zeros((classes + 1, height, width), np.float32)
        weight = np.zeros((height, width), np.float32)

        def starts(size: int) -> list[int]:
            last = max(size - window, 0)
            return sorted({*range(0, last, window - overlap), last})

        method = ""
        for top in starts(height):
            for left in starts(width):
                part = (slice(top, top + window), slice(left, left + window))
                members, method = self._members([x[:, *part] for x in images], passes)
                h, w = members.shape[-2:]
                taper = np.outer(ramp[:h], ramp[:w])
                total[:classes, *part] += members.mean(0)[0] * taper
                total[classes, *part] += mutual_information(members)[0] * taper
                weight[part] += taper
        total /= weight
        return Prediction(
            total[:classes], entropy(total[None, :classes])[0], total[classes], method
        )

    def explain(self, image: np.ndarray, target: int | None = None) -> tuple[np.ndarray, int]:
        """Grad-CAM for a patch classifier, at the patch's own resolution."""
        if self.spec["task"] != "classification":
            raise ValueError("Grad-CAM applies to classification models")
        layer = gradcam_layer(self.spec["arch"], self.models[0])
        cam, chosen = grad_cam(self.models[0], layer, self._inputs(self.spec, [image])[0], target)
        cam = torch.nn.functional.interpolate(cam[:, None], image.shape[-2:], mode="bilinear")
        return cam[0, 0].cpu().numpy(), int(chosen[0])
