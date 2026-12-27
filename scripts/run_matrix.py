"""Run a study file. Finished runs are skipped, interrupted ones resume, one failure stops nothing.

python scripts/run_matrix.py configs/experiments.yaml --benchmark     time one epoch per model
python scripts/run_matrix.py configs/experiments.yaml --max-hours 11  one Kaggle session
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback

import yaml

from terrascope.training.engine import test, train
from terrascope.training.matrix import expand
from terrascope.training.registry import Run, run_id
from terrascope.utils.config import apply_overrides
from terrascope.utils.paths import results_dir


def benchmark(jobs: list[dict], budget: float) -> None:
    """Time one short epoch per architecture and dataset, then project the whole matrix."""
    timed: dict[tuple, dict] = {}
    for config in jobs:
        key = (config["dataset"], config["model"]["arch"], config["image_size"])
        if key in timed:
            continue
        trial = apply_overrides(config, ["train.epochs=1", "tag=benchmark"])
        try:
            run = train(trial)
        except FileNotFoundError as err:
            print(f"{key}: skipped, {err}")
            continue
        epoch, info = run.read("history")["epochs"][0], run.read("run")
        timed[key] = {
            "epoch_s": epoch["train_seconds"] + epoch["val_seconds"],
            "load_share": round(epoch["load_seconds"] / epoch["train_seconds"], 2),
            "peak_gpu_gb": info.get("peak_gpu_memory_gb"),
            "checkpoint_mb": info["checkpoint_mb"],
        }
        print(key, timed[key])
    hours = 0.0
    for config in jobs:
        key = (config["dataset"], config["model"]["arch"], config["image_size"])
        if key in timed:
            hours += timed[key]["epoch_s"] * config["train"]["epochs"] / 3600
    print(f"Projected total: {hours:.1f} h for the timed datasets; budget {budget} GPU hours")
    if budget and hours > budget:
        print("Over budget. Drop studies from the highest priority number down, using --tags.")
    (results_dir() / "benchmark.json").write_text(
        json.dumps({" ".join(map(str, k)): v for k, v in timed.items()}, indent=2)
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("plan")
    parser.add_argument("--tags", nargs="*")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--no-test", action="store_true", help="leave the test split closed")
    parser.add_argument("--max-hours", type=float, help="start no new run after this long")
    args = parser.parse_args()
    jobs = expand(args.plan, args.tags)
    if args.list:
        for config in jobs:
            name = run_id(config)
            print("done" if Run(name).completed else "todo", config["tag"], name)
        print(len(jobs), "runs")
        return 0
    if args.benchmark:
        with open(args.plan) as handle:
            benchmark(jobs, yaml.safe_load(handle)["budget_gpu_hours"])
        return 0
    started, failed = time.time(), 0
    for config in jobs:
        if args.max_hours and time.time() - started > args.max_hours * 3600:
            print("Time limit reached. Run the same command again to continue.")
            break
        try:
            run = train(config, log=lambda m: print(m, flush=True))
            if not args.no_test:
                test(run)
        except Exception:  # noqa: BLE001 - report and move on to the next run
            failed += 1
            traceback.print_exc()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
