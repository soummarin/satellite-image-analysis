"""Time classifiers on an otherwise idle machine. Random input: speed does not depend on content."""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from terrascope.classification.models import build_classifier
from terrascope.preprocessing.bands import BAND_SETS
from terrascope.utils.paths import results_dir
from terrascope.utils.runtime import hardware, pick_device


def rate(step, batch: int, device: torch.device, repeats: int = 12) -> float:
    """Median patches per second after a warm-up."""
    times = []
    for i in range(repeats + 3):
        start = time.perf_counter()
        step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= 3:
            times.append(time.perf_counter() - start)
    return round(batch / float(np.median(times)), 1)


if __name__ == "__main__":
    device, batch, rows = pick_device(), 64, []
    for arch in ("small_cnn", "resnet18", "efficientnet_b0"):
        for bands in ("rgb", "ms"):
            model = build_classifier(arch, BAND_SETS[bands], 10).to(device)
            optimiser = torch.optim.AdamW(model.parameters())
            x = torch.randn(batch, len(BAND_SETS[bands]), 64, 64, device=device)
            y = torch.randint(0, 10, (batch,), device=device)

            def learn(model=model, optimiser=optimiser, x=x, y=y):
                optimiser.zero_grad()
                torch.nn.functional.cross_entropy(model(x), y).backward()
                optimiser.step()

            @torch.inference_mode()
            def infer(model=model, x=x):
                model(x)[0, 0].item()

            training = rate(learn, batch, device)
            model.eval()
            rows.append(
                {
                    "arch": arch,
                    "bands": bands,
                    "train_per_second": training,
                    "infer_per_second": rate(infer, batch, device),
                    "parameters": sum(p.numel() for p in model.parameters()),
                }
            )
            print(rows[-1])
    out = results_dir().parent / "summaries" / "speed.json"
    out.write_text(
        json.dumps({"hardware": hardware(device), "batch": batch, "rows": rows}, indent=2)
    )
