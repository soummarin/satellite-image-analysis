"""Automatic device choice."""

import pytest
import torch

from terrascope.utils import runtime


@pytest.fixture(autouse=True)
def fresh_probe():
    runtime._mps_works.cache_clear()
    yield
    runtime._mps_works.cache_clear()


def test_automatic_device_can_run_a_model():
    device = runtime.pick_device()
    assert torch.nn.Linear(2, 1).to(device)(torch.ones(1, 2, device=device)).shape == (1, 1)


def test_broken_mps_falls_back_to_cpu(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("incompatible with this OS")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.nn.functional, "conv2d", fail)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)
    assert runtime.pick_device().type == "cpu"


def test_named_device_is_respected():
    assert runtime.pick_device("cpu").type == "cpu"
