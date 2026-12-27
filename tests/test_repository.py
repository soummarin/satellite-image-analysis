"""Checks on what the repository ships."""

import json

import pytest

from terrascope.utils.paths import project_root

ROOT = project_root()
NOTEBOOKS = sorted((ROOT / "notebooks").glob("[0-9]*.ipynb"))


def test_there_are_ten_notebooks():
    assert len(NOTEBOOKS) == 10


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem[:2])
def test_notebook_was_run_top_to_bottom(path):
    """Editing a notebook without running it again must not go unnoticed."""
    cells = [c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
    assert [c["execution_count"] for c in cells] == list(range(1, len(cells) + 1))
    outputs = [o for c in cells for o in c["outputs"]]
    assert outputs and not any(o["output_type"] == "error" for o in outputs)


def test_example_patches_carry_their_licence():
    text = (ROOT / "data" / "examples" / "LICENSE").read_text()
    assert "Copyright (c) 2023 Patrick Helber" in text and "MIT License" in text
