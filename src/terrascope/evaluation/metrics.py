"""Metrics computed from confusion matrices, so patch and pixel tasks share one definition."""

from __future__ import annotations

import numpy as np


def confusion(truth: np.ndarray, pred: np.ndarray, classes: int, ignore: int = 255) -> np.ndarray:
    """Rows are truth, columns are predictions."""
    truth, pred = np.asarray(truth).ravel(), np.asarray(pred).ravel()
    keep = truth != ignore
    flat = truth[keep].astype(np.int64) * classes + pred[keep].astype(np.int64)
    return np.bincount(flat, minlength=classes**2).reshape(classes, classes)


def _ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    return np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 0)


def scores(matrix: np.ndarray, names: list[str] | None = None) -> dict:
    """Accuracy, F1 and IoU. Averages cover only classes that occur in the truth."""
    matrix = np.asarray(matrix, float)
    tp, support, called = np.diag(matrix), matrix.sum(1), matrix.sum(0)
    precision, recall = _ratio(tp, called), _ratio(tp, support)
    f1 = _ratio(2 * tp, support + called)
    iou = _ratio(tp, support + called - tp)
    seen = support > 0
    names = names or [str(i) for i in range(len(tp))]

    def mean(values: np.ndarray) -> float:
        return float(values[seen].mean()) if seen.any() else float("nan")

    return {
        "accuracy": float(tp.sum() / max(matrix.sum(), 1)),
        "macro_precision": mean(precision),
        "macro_recall": mean(recall),
        "macro_f1": mean(f1),
        "weighted_f1": float((f1 * support).sum() / max(support.sum(), 1)),
        "miou": mean(iou),
        "dice": mean(f1),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "iou": float(iou[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(names)
        },
    }


def change_scores(matrix: np.ndarray) -> dict:
    """Binary scores for the change class (index 1)."""
    (tn, fp), (fn, tp) = np.asarray(matrix, float)
    return {
        "change_precision": float(_ratio(tp, tp + fp)),
        "change_recall": float(_ratio(tp, tp + fn)),
        "change_f1": float(_ratio(2 * tp, 2 * tp + fp + fn)),
        "change_iou": float(_ratio(tp, tp + fp + fn)),
        "accuracy": float(_ratio(tp + tn, tp + tn + fp + fn)),
        "false_positive_rate": float(_ratio(fp, fp + tn)),
        "false_negative_rate": float(_ratio(fn, fn + tp)),
    }


def majority_baseline(matrix: np.ndarray) -> dict:
    """Scores of always predicting the commonest class, the floor a model has to beat."""
    support = np.asarray(matrix).sum(1)
    constant = np.zeros_like(matrix)
    constant[:, int(support.argmax())] = support
    return scores(constant)


def boundary_mask(truth: np.ndarray, width: int = 3) -> np.ndarray:
    """Pixels within ``width`` of a class border."""
    from scipy.ndimage import maximum_filter, minimum_filter

    size = 2 * width + 1
    return maximum_filter(truth, size) != minimum_filter(truth, size)
