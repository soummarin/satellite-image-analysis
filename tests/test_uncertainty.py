import numpy as np
import pytest
import torch
from scipy.special import softmax

from terrascope.classification.models import build_classifier
from terrascope.uncertainty import estimators as u


def test_entropy_bounds():
    probs = np.array([[1, 0, 0, 0], [0.25] * 4])
    assert u.entropy(probs) == pytest.approx([0, 1], abs=1e-6)


def test_disagreement_is_zero_when_members_agree():
    same = np.tile([[0.6, 0.4]], (5, 1, 1))
    split = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
    assert u.mutual_information(same) == pytest.approx([0], abs=1e-9)
    assert u.mutual_information(split) == pytest.approx([1], abs=1e-6)


def test_ece_of_calibrated_and_overconfident(rng):
    confidence = rng.uniform(0.5, 1, 50_000)
    assert u.reliability(confidence, rng.random(50_000) < confidence)["ece"] < 0.02
    assert u.reliability(np.full(1000, 0.99), rng.random(1000) < 0.6)["ece"] > 0.3


def test_risk_coverage_rewards_useful_uncertainty(rng):
    correct = rng.random(5000) < 0.8
    useful = np.where(correct, 0.2, 0.8) + rng.normal(0, 0.1, 5000)
    noise = rng.random(5000)
    assert u.risk_coverage(useful, correct)["aurc"] < u.risk_coverage(noise, correct)["aurc"]
    assert u.error_auroc(useful, correct) > 0.95
    assert u.error_auroc(noise, correct) == pytest.approx(0.5, abs=0.05)
    assert u.risk_coverage(noise, correct)["risk"][-1] == pytest.approx(1 - correct.mean())


def test_temperature_recovers_known_scale(rng):
    logits = rng.normal(0, 2, (20_000, 5))
    labels = np.array([rng.choice(5, p=p) for p in softmax(logits, 1)])
    assert u.fit_temperature(logits * 3, labels) == pytest.approx(3, rel=0.05)


def test_mc_dropout_varies_and_restores_eval():
    model = build_classifier("small_cnn", ("B04", "B03", "B02"), 4, dropout=0.5)
    samples = u.mc_dropout(model, (torch.randn(2, 3, 64, 64),), 8)
    assert samples.shape == (8, 2, 4) and samples.std(0).max() > 0
    assert not model.training
    with pytest.raises(ValueError, match="no active dropout"):
        u.mc_dropout(
            build_classifier("small_cnn", ("B04",), 4, dropout=0), (torch.randn(1, 1, 64, 64),)
        )
