"""The analysis command, run as the README gives it."""

import importlib.util
import json
import subprocess
import sys

import pytest

from terrascope.utils.paths import processed_dir, project_root

ROOT = project_root()
SUMMARIES = ROOT / "experiments" / "summaries"


def run(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "scripts/analyse.py", *arguments], cwd=ROOT, capture_output=True, text=True
    )


def test_one_study_reproduces_the_stored_summary(tmp_path):
    """Needs only files in the repository, so it also holds in a fresh clone."""
    done = run("classification", "--out", str(tmp_path))
    assert done.returncode == 0, done.stderr
    fresh = json.loads((tmp_path / "classification.json").read_text())
    assert fresh == json.loads((SUMMARIES / "classification.json").read_text())


def test_no_arguments_means_every_study(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("analyse", ROOT / "scripts" / "analyse.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def missing(_):
        raise FileNotFoundError("no data")

    monkeypatch.setattr(module, "STUDIES", {"a": lambda _: {"x": 1}, "b": missing})
    assert module.main(["--out", str(tmp_path)]) == 0
    assert "b: skipped" in capsys.readouterr().out
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]
    assert module.main(["b", "--out", str(tmp_path)]) == 1


def test_unknown_study_is_explained():
    done = run("nonsense")
    assert done.returncode == 2 and "choose from classification" in done.stderr


@pytest.mark.realdata
@pytest.mark.skipif(
    not (processed_dir() / "eurosat_ms" / "index.csv").exists(), reason="EuroSAT is not prepared"
)
def test_shared_patch_summary_is_reproducible(tmp_path):
    assert run("leakage_shared_patches", "--out", str(tmp_path)).returncode == 0
    name = "leakage_shared_patches.json"
    assert json.loads((tmp_path / name).read_text()) == json.loads((SUMMARIES / name).read_text())
