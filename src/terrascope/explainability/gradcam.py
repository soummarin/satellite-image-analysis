"""Grad-CAM (Selvaraju et al., 2017)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def grad_cam(model: nn.Module, layer: nn.Module, x: torch.Tensor, target: int | None = None):
    """Heat maps in 0..1 at input resolution, with the class each one explains."""
    kept: dict[str, torch.Tensor] = {}
    model.eval()

    def keep(_module, _inputs, output):
        kept["value"] = output
        output.register_hook(lambda grad: kept.__setitem__("grad", grad))

    handle = layer.register_forward_hook(keep)
    try:
        with torch.enable_grad():
            logits = model(x.detach().requires_grad_(True))
            chosen = (
                logits.argmax(1)
                if target is None
                else torch.full((len(x),), target, device=x.device)
            )
            model.zero_grad(set_to_none=True)
            logits.gather(1, chosen[:, None]).sum().backward()
    finally:
        handle.remove()
    weights = kept["grad"].mean((2, 3), keepdim=True)
    cam = F.relu((weights * kept["value"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, x.shape[-2:], mode="bilinear", align_corners=False)[:, 0].detach()
    return cam / cam.amax((1, 2), keepdim=True).clamp_min(1e-8), chosen
