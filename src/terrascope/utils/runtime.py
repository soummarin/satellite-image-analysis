"""Device choice, mixed precision, seeding and hardware description."""

from __future__ import annotations

import contextlib
import functools
import os
import platform
import random
import subprocess

import numpy as np
import torch


@functools.cache
def _mps_works() -> bool:
    """Recent PyTorch builds report MPS on older macOS, where every operation then fails."""
    if not torch.backends.mps.is_available():
        return False
    try:
        x = torch.ones(1, 1, 4, 4).to("mps")
        torch.nn.functional.conv2d(x, x[..., :2, :2]).cpu()
    except RuntimeError:
        return False
    return True


def pick_device(requested: str = "auto") -> torch.device:
    """CUDA, then a working Apple MPS, then CPU, unless a device is named."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if _mps_works():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device, enabled: bool = True):
    """Mixed precision on CUDA only. MPS and CPU run in float32 for stable results."""
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def hardware(device: torch.device) -> dict:
    info = {
        "device": device.type,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["gpu_memory_gb"] = round(
            torch.cuda.get_device_properties(device).total_memory / 1e9, 1
        )
    return info


def git_commit() -> str | None:
    try:
        out = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
