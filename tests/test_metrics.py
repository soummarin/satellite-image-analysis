import numpy as np
import pytest
from sklearn import metrics as sk

from terrascope.evaluation.metrics import (
    boundary_mask,
    change_scores,
    confusion,
    majority_baseline,
    scores,
)
from terrascope.evaluation.stats import bootstrap, grouped_confusions, paired_bootstrap


def test_scores_match_scikit_learn(rng):
    truth, pred = rng.integers(0, 5, 2000), rng.integers(0, 5, 2000)
    mine = scores(confusion(truth, pred, 5))
    assert mine["accuracy"] == pytest.approx(sk.accuracy_score(truth, pred))
    assert mine["macro_f1"] == pytest.approx(sk.f1_score(truth, pred, average="macro"))
    assert mine["weighted_f1"] == pytest.approx(sk.f1_score(truth, pred, average="weighted"))
    assert mine["miou"] == pytest.approx(sk.jaccard_score(truth, pred, average="macro"))


def test_ignored_pixels_do_not_count():
    assert confusion(np.array([0, 1, 255]), np.array([0, 0, 1]), 2).tolist() == [[1, 0], [1, 0]]


def test_change_scores_by_hand():
    out = change_scores(np.array([[80, 10], [5, 5]]))
    assert out["change_precision"] == pytest.approx(5 / 15)
    assert out["change_recall"] == pytest.approx(0.5)
    assert out["change_iou"] == pytest.approx(5 / 20)
    assert out["false_positive_rate"] == pytest.approx(10 / 90)


def test_majority_baseline_iou():
    base = majority_baseline(np.array([[60, 0], [0, 40]]))
    assert base["miou"] == pytest.approx(0.3)


def test_boundary_mask_surrounds_edges():
    truth = np.zeros((20, 20), int)
    truth[:, 10:] = 1
    near = boundary_mask(truth, 2)
    assert near[:, 8:12].all() and not near[:, :8].any() and not near[:, 12:].any()


def accuracy(matrix):
    return float(np.trace(matrix) / matrix.sum())


def test_paired_bootstrap_detects_only_real_differences(rng):
    truth, groups = rng.integers(0, 3, 3000), np.repeat(np.arange(30), 100)

    def noisy(p):
        return np.where(rng.random(3000) < p, truth, (truth + 1) % 3)

    def stack(p):
        return np.stack([grouped_confusions(truth, noisy(p), groups, 3) for _ in range(3)])

    better = paired_bootstrap(stack(0.7), stack(0.85), accuracy, repeats=300)
    same = paired_bootstrap(stack(0.8), stack(0.8), accuracy, repeats=300)
    assert better["conclusive"] and better["low"] > 0
    assert not same["conclusive"]
    single = bootstrap(stack(0.8)[0], accuracy, repeats=300)
    assert single["low"] < single["value"] < single["high"]
