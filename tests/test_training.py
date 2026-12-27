import json

import numpy as np
import pytest
import torch
from synthetic import write_change, write_segmentation

from terrascope.training import engine
from terrascope.training.matrix import expand
from terrascope.training.registry import Run, run_id, table
from terrascope.utils.config import apply_overrides, load_config
from terrascope.utils.paths import project_root

CONFIGS = project_root() / "configs"
QUICK = [
    "train.epochs=6",
    "train.batch_size=4",
    "train.num_workers=0",
    "device=cpu",
    "train.crop=64",
    "train.crops_per_image=4",
    "train.lr=0.003",
]


def test_segmentation_learns_and_reports_by_group(workspace):
    write_segmentation()
    run = engine.train(load_config(CONFIGS / "segmentation.yaml", QUICK), log=lambda _: None)
    result = engine.test(run)
    assert result["scores"]["miou"] > 0.8 and result["groups"] == 3
    stored = np.load(run.folder / "test_arrays.npz")  # must open without pickle
    assert len(stored["groups"]) == len(stored["per_group"]) == 3
    info = run.read("run")
    assert info["status"] == "completed" and info["hardware"]["device"] == "cpu"
    assert (run.folder / "config.yaml").exists() and run.checkpoint.exists()
    row = table().iloc[0]
    assert row["run_id"] == run.id and row["test_miou"] == result["scores"]["miou"]
    assert engine.test(run)["opened"] == result["opened"]  # the test set is not scored twice


@pytest.mark.parametrize("arch", ["siamese_unet", "compact_changeformer"])
def test_change_detection_learns(workspace, arch):
    write_change()
    config = load_config(
        CONFIGS / "change_detection.yaml",
        [*QUICK, f"model.arch={arch}", "train.epochs=10", "train.lr=0.002"],
    )
    run = engine.train(config, log=lambda _: None)
    assert engine.test(run)["scores"]["change_f1"] > 0.6


def test_interrupted_run_resumes_to_the_same_result(workspace, monkeypatch):
    """Stop after epoch 2, resume, and match an uninterrupted run exactly."""
    write_segmentation()
    config = load_config(CONFIGS / "segmentation.yaml", [*QUICK, "train.epochs=4"])
    whole = engine.train(config, log=lambda _: None)
    expected = torch.load(whole.checkpoint, weights_only=True)["model"]
    reference = whole.read("history")["epochs"]
    for path in whole.folder.iterdir():
        path.unlink()

    def stop(message: str):
        if " 2/4 " in message:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        engine.train(config, log=stop)
    assert not whole.completed
    resumed = engine.train(config, log=lambda _: None)
    assert resumed.read("run")["sessions"] == 2
    losses = [[e["loss"] for e in h] for h in (reference, resumed.read("history")["epochs"])]
    assert losses[0] == pytest.approx(losses[1], rel=1e-5)
    found = torch.load(resumed.checkpoint, weights_only=True)["model"]
    assert all(torch.allclose(found[k].float(), v.float(), atol=1e-5) for k, v in expected.items())


def test_holdout_region_never_reaches_training(workspace):
    from terrascope.data.tiles import RasterTiles

    write_segmentation(24)
    parts = {
        p: RasterTiles("dynamic_world_train", p, ("B04",), None, hold_out="eastern_1").frame
        for p in ("train", "val", "test")
    }
    assert set(parts["test"]["region"]) == {"eastern_1"}
    assert "eastern_1" not in {*parts["train"]["region"], *parts["val"]["region"]}


def test_full_matrix_is_unique_and_within_plan():
    jobs = expand(CONFIGS / "experiments.yaml")
    assert len(jobs) == 77 == len({run_id(c) for c in jobs})


def test_overrides_reject_typos():
    config = load_config(CONFIGS / "classification.yaml")
    with pytest.raises(KeyError):
        apply_overrides(config, ["train.learning_rate=1"])
    assert run_id(config) == run_id(apply_overrides(config, ["device=cpu"]))
    assert run_id(config) != run_id(apply_overrides(config, ["seed=1"]))


def test_dynamic_world_labels_are_remapped():
    from terrascope.data.tiles import dw_mask

    assert dw_mask(np.array([[0, 1, 9, 10]])).tolist() == [[255, 0, 8, 255]]


def test_results_folder_is_plain_json(workspace):
    run = Run("x")
    run.folder.mkdir(parents=True)
    run.write("run", {"status": "running"})
    assert json.loads((run.folder / "run.json").read_text()) == {"status": "running"}
