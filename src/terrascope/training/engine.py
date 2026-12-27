"""One training loop for the three tasks, with checkpoints after every epoch and exact resume."""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from terrascope.change_detection.models import build_change_detector
from terrascope.classification.models import build_classifier
from terrascope.data import eurosat
from terrascope.data.splits import blocks
from terrascope.data.tiles import DW_CLASSES, IGNORE, RasterTiles
from terrascope.evaluation.metrics import change_scores, confusion, scores
from terrascope.preprocessing.bands import resolve
from terrascope.segmentation.models import build_segmenter
from terrascope.training.registry import Run, now
from terrascope.utils.runtime import autocast, git_commit, hardware, pick_device, seed_everything

BUILDERS = {
    "classification": build_classifier,
    "segmentation": build_segmenter,
    "change_detection": build_change_detector,
}
CLASS_NAMES = {
    "classification": eurosat.CLASSES,
    "segmentation": DW_CLASSES,
    "change_detection": ["NoChange", "Change"],
}
SELECT_BY = {"classification": "macro_f1", "segmentation": "miou", "change_detection": "change_f1"}


def build_model(spec: dict) -> nn.Module:
    """Model from the description stored in a config or checkpoint."""
    return BUILDERS[spec["task"]](
        spec["arch"],
        tuple(spec["bands"]),
        classes=len(spec["classes"]),
        dropout=spec["dropout"],
        init=spec.get("init", "scratch"),
    )


class PatchLoader:
    """Batches of EuroSAT patches, shuffled by the global torch generator."""

    def __init__(self, data: eurosat.EuroSAT, batch: int, shuffle: bool):
        self.data, self.batch, self.shuffle = data, batch, shuffle

    def __len__(self) -> int:
        return math.ceil(len(self.data) / self.batch)

    def __iter__(self):
        n = len(self.data)
        order = (torch.randperm(n) if self.shuffle else torch.arange(n)).numpy()
        for start in range(0, n, self.batch):
            pick = order[start : start + self.batch]
            yield torch.from_numpy(self.data.load(pick)), torch.from_numpy(self.data.labels[pick])


def make_data(config: dict, part: str):
    """Return (loader, dataset) for one split."""
    train = config["train"]
    bands = resolve(config["bands"])
    limit = {"train": train["limit"], "val": train["val_limit"]}.get(part)  # test is never cut
    if config["task"] == "classification":
        data = eurosat.EuroSAT(config["split"], part, bands, limit)
        return PatchLoader(data, train["batch_size"], part == "train"), data
    data = RasterTiles(
        config["dataset"],
        part,
        bands,
        crop=train["crop"] if part == "train" else None,
        crops_per_image=train["crops_per_image"],
        limit=limit,
        hold_out=config.get("hold_out"),
    )
    # Whole images differ in size, so evaluation goes one at a time.
    loader = DataLoader(
        data,
        batch_size=train["batch_size"] if part == "train" else 1,
        shuffle=part == "train",
        num_workers=train["num_workers"],
        drop_last=part == "train" and len(data) > train["batch_size"],
    )
    return loader, data


def augment(images: list[torch.Tensor], mask: torch.Tensor | None):
    """Random flips and quarter turns, identical for both dates and the mask."""
    turns, flip = int(torch.randint(4, ())), bool(torch.randint(2, ()))

    def apply(x: torch.Tensor) -> torch.Tensor:
        x = torch.rot90(x, turns, (-2, -1))
        return x.flip(-1) if flip else x

    return [apply(x) for x in images], None if mask is None else apply(mask)


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Soft Dice averaged over classes present in the batch."""
    valid = target != IGNORE
    probs = logits.float().softmax(1) * valid[:, None]
    onehot = (
        F.one_hot(target.masked_fill(~valid, 0), logits.shape[1]).movedim(-1, 1) * valid[:, None]
    )
    hit = (probs * onehot).sum((0, 2, 3))
    size = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    present = onehot.sum((0, 2, 3)) > 0
    return 1 - ((2 * hit + 1) / (size + 1))[present].mean() if present.any() else probs.sum() * 0


def class_weights(config: dict, data) -> torch.Tensor | None:
    """Inverse-square-root frequency weights, averaging one."""
    if not config["train"]["class_weights"]:
        return None
    if config["task"] == "classification":
        count = np.bincount(data.labels, minlength=len(eurosat.CLASSES))
    else:
        names = CLASS_NAMES[config["task"]]
        count = np.zeros(len(names))
        for i in np.unique(np.linspace(0, len(data.frame) - 1, 200).astype(int)):
            mask = data._read(data.frame.iloc[i]["mask"], None, None)
            count += np.bincount(mask[mask != IGNORE].ravel(), minlength=len(names))
    weight = 1 / np.sqrt(np.maximum(count, 1) / count.sum())
    weight[count == 0] = 0
    return torch.tensor(weight / weight[count > 0].mean(), dtype=torch.float32)


class Normaliser:
    """Standardises reflectance with training statistics, stored in the checkpoint."""

    def __init__(self, mean: list[float], std: list[float], device: torch.device):
        self.mean = torch.tensor(mean, device=device, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, device=device, dtype=torch.float32)[:, None, None]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


def forward_padded(model: nn.Module, inputs: list[torch.Tensor], multiple: int = 32):
    """Run on sizes that are not multiples of the network stride, then crop back."""
    height, width = inputs[0].shape[-2:]
    pad = (0, -width % multiple, 0, -height % multiple)
    if any(pad):
        inputs = [F.pad(x, pad, mode="reflect") for x in inputs]
    out = model(*inputs)
    return out[..., :height, :width] if out.ndim == 4 else out


@torch.inference_mode()
def evaluate(model: nn.Module, loader, data, norm: Normaliser, task: str, device: torch.device):
    """Scores, a confusion matrix per geographic group and, for patches, raw logits."""
    model.eval()
    names = CLASS_NAMES[task]
    if task == "classification":
        logits, labels = [], []
        for x, y in loader:
            logits.append(model(norm(x.to(device))).float().cpu().numpy())
            labels.append(y.numpy())
        logits, labels = np.concatenate(logits), np.concatenate(labels)
        predicted = logits.argmax(1)
        keys = blocks(data.frame)
        groups = np.unique(keys)
        per_group = np.stack(
            [confusion(labels[keys == g], predicted[keys == g], len(names)) for g in groups]
        )
        extra = {"logits": logits.astype(np.float32), "labels": labels}
    else:
        table: dict[str, np.ndarray] = {}
        for i, (*images, mask) in enumerate(loader):
            out = forward_padded(model, [norm(x.to(device)) for x in images])
            matrix = confusion(mask.numpy(), out.argmax(1).cpu().numpy(), len(names))
            group = str(data.frame.iloc[i]["group"])
            table[group] = table.get(group, 0) + matrix
        groups, per_group, extra = np.array(list(table)), np.stack(list(table.values())), {}
    total = per_group.sum(0)
    result = scores(total, names)
    if task == "change_detection":
        result |= change_scores(total)
    return result, {"groups": np.asarray(groups, dtype=str), "per_group": per_group, **extra}


def train(config: dict, log=print) -> Run:
    """Train one configuration. Completed runs are skipped and interrupted ones continue."""
    run = Run.create(config)
    if run.completed:
        log(f"{run.id}: already completed")
        return run
    options, task = config["train"], config["task"]
    device = pick_device(config["device"])
    seed_everything(config["seed"])
    loader, data = make_data(config, "train")
    val_loader, val_data = make_data(config, "val")
    mean, std = data.statistics()
    norm = Normaliser(mean, std, device)
    spec = {
        "task": task,
        "arch": config["model"]["arch"],
        "bands": list(resolve(config["bands"])),
        "classes": CLASS_NAMES[task],
        "dropout": config["model"]["dropout"],
        "init": config["model"]["init"],
        "mean": mean,
        "std": std,
        "dataset": config["dataset"],
        "image_size": config["image_size"],
        "gsd_m": config["gsd_m"],
        "level": config["level"],
        "run_id": run.id,
    }
    model = build_model(spec).to(device)
    spec["init"] = "scratch"  # a checkpoint already holds its weights; never fetch others
    optimiser = torch.optim.AdamW(
        model.parameters(), options["lr"], weight_decay=options["weight_decay"]
    )
    accumulate = options["accumulate"]
    steps = max(1, math.ceil(len(loader) / accumulate)) * options["epochs"]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, options["lr"], total_steps=steps, pct_start=0.2
    )
    use_amp = options["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    weight = class_weights(config, data)
    weight = weight.to(device) if weight is not None else None
    history, start_epoch, best, spent, sessions = [], 0, -1.0, 0.0, 1
    last = run.models / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, start_epoch, best = state["history"], state["epoch"] + 1, state["best"]
        spent, sessions = state["spent"], state["sessions"] + 1
        torch.set_rng_state(state["rng"].cpu())
        log(f"{run.id}: resuming at epoch {start_epoch + 1}")
    info = {
        "status": "running",
        "started": now(),
        "git_commit": git_commit(),
        "hardware": hardware(device),
        "train_samples": len(data),
        "val_samples": len(val_data),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    run.write("run", info)
    for epoch in range(start_epoch, options["epochs"]):
        tick, load_time, total = time.perf_counter(), 0.0, 0.0
        model.train()
        optimiser.zero_grad(set_to_none=True)
        waiting = time.perf_counter()
        for step, (*images, target) in enumerate(loader):
            load_time += time.perf_counter() - waiting
            images = [norm(x.to(device, non_blocking=True)) for x in images]
            target = target.to(device, non_blocking=True)
            if options["augment"]:
                images, moved = augment(images, target if target.ndim == 3 else None)
                target = target if moved is None else moved
            if task == "classification" and config["image_size"] != images[0].shape[-1]:
                images = [
                    F.interpolate(x, config["image_size"], mode="bilinear", align_corners=False)
                    for x in images
                ]
            with autocast(device, use_amp):
                logits = model(*images)
                loss = F.cross_entropy(logits, target, weight, ignore_index=IGNORE)
                if options["dice"] and target.ndim == 3:
                    loss = loss + options["dice"] * dice_loss(logits, target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss became {loss.item()} at epoch {epoch + 1}")
            scaler.scale(loss / accumulate).backward()
            if (step + 1) % accumulate == 0 or step + 1 == len(loader):
                scaler.step(optimiser)
                scaler.update()
                optimiser.zero_grad(set_to_none=True)
                scheduler.step()
            total += loss.item()
            waiting = time.perf_counter()
        train_time = time.perf_counter() - tick
        result, _ = evaluate(_resized(model, config), val_loader, val_data, norm, task, device)
        value = result[SELECT_BY[task]]
        epoch_time = time.perf_counter() - tick
        spent += epoch_time
        history.append(
            {
                "epoch": epoch + 1,
                "loss": total / len(loader),
                f"val_{SELECT_BY[task]}": value,
                "val_accuracy": result["accuracy"],
                "train_seconds": train_time,
                "load_seconds": load_time,
                "val_seconds": epoch_time - train_time,
            }
        )
        if value > best:
            best = value
            torch.save(
                {"model": model.state_dict(), "spec": spec, "epoch": epoch + 1}, run.checkpoint
            )
            run.write("val", {"epoch": epoch + 1, "scores": result})
        temporary = last.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimiser": optimiser.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "epoch": epoch,
                "best": best,
                "spent": spent,
                "sessions": sessions,
                "rng": torch.get_rng_state(),
            },
            temporary,
        )
        temporary.replace(last)  # a crash while saving cannot damage the previous checkpoint
        run.write("history", {"epochs": history})
        log(
            f"{run.id} {epoch + 1}/{options['epochs']} loss {total / len(loader):.3f} "
            f"{SELECT_BY[task]} {value:.3f} ({epoch_time:.0f}s)"
        )
    info |= {
        "status": "completed",
        "finished": now(),
        "train_seconds": round(spent, 1),
        "sessions": sessions,
        "checkpoint": f"{run.id}/best.pt",
        "checkpoint_mb": round(run.checkpoint.stat().st_size / 1e6, 1),
    }
    if device.type == "cuda":
        info["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
    run.write("run", info)
    last.unlink(missing_ok=True)
    return run


def _resized(model: nn.Module, config: dict) -> nn.Module:
    """Evaluate patch classifiers at the resolution they were trained on."""
    if config["task"] != "classification" or config["image_size"] == eurosat.SHAPE[-1]:
        return model
    return nn.Sequential(nn.Upsample(size=(config["image_size"],) * 2, mode="bilinear"), model)


def load_checkpoint(path, device: torch.device) -> tuple[nn.Module, dict]:
    state = torch.load(path, map_location=device, weights_only=True)
    model = build_model(state["spec"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state["spec"]


def test(run: Run, force: bool = False) -> dict:
    """Score the best checkpoint on the test split, once, and keep per-group results."""
    if (done := run.read("test")) and not force:
        return done
    if not run.completed:
        raise RuntimeError(f"{run.id} has not finished training")
    config = run.config
    device = pick_device(config["device"])
    model, spec = load_checkpoint(run.checkpoint, device)
    loader, data = make_data(config, "test")
    norm = Normaliser(spec["mean"], spec["std"], device)
    result, arrays = evaluate(_resized(model, config), loader, data, norm, config["task"], device)
    np.savez_compressed(run.folder / "test_arrays.npz", **arrays)
    payload = {
        "opened": now(),
        "samples": len(data),
        "groups": len(arrays["groups"]),
        "scores": result,
    }
    run.write("test", payload)
    return payload
