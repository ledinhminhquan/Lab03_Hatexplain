"""Classification performance metrics with percentile bootstrap confidence intervals."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

# The test CIs of a run (spec section 5.5): 95% percentile intervals from 1,000 seeded resamples.
CI_METRICS = ("acc", "macro_f1", "auroc")
CI_RESAMPLES = 1000
CI_SEED = 0


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Row-wise numerically stable softmax."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def performance(y_true: Sequence[int], probs: np.ndarray, num_classes: int) -> dict:
    """Accuracy, macro F1/precision/recall, AUROC and confusion matrix.

    AUROC is one-vs-one macro for 3 classes and binary (positive column) for 2.
    """
    y = np.asarray(y_true)
    probs = np.asarray(probs, dtype=np.float64)
    pred = probs.argmax(axis=1)
    labels = list(range(num_classes))
    if num_classes == 2:
        auroc = roc_auc_score(y, probs[:, 1])
    else:
        auroc = roc_auc_score(y, probs, multi_class="ovo", average="macro", labels=labels)
    return {
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "precision_macro": float(precision_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "auroc": float(auroc),
        "confusion": confusion_matrix(y, pred, labels=labels),
    }


def bootstrap_ci(y_true, probs, metric: str, n: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of a scalar metric from `performance` (see `bootstrap_cis`).

    Resamples that do not contain every class are skipped (AUROC undefined).
    Returns (nan, nan) if no valid resample exists.
    """
    return bootstrap_cis(y_true, probs, (metric,), n, seed, alpha)[metric]


def bootstrap_cis(y_true, probs, metrics: Sequence[str], n: int = 1000, seed: int = 0,
                  alpha: float = 0.05) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CIs of several scalar metrics from `performance`, all from the same resamples.

    Each of the ``n`` resamples (drawn with a generator seeded with ``seed``) is scored once; resamples
    that do not contain every class are skipped (AUROC undefined), and a metric's CI is (nan, nan) if no
    valid resample exists. A metric's CI equals `bootstrap_ci` of that metric alone.
    """
    y = np.asarray(y_true)
    probs = np.asarray(probs, dtype=np.float64)
    num_classes = probs.shape[1]
    rng = np.random.default_rng(seed)
    vals: dict[str, list[float]] = {metric: [] for metric in metrics}
    for _ in range(n):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) < num_classes:
            continue
        scores = performance(y[idx], probs[idx], num_classes)
        for metric in metrics:
            vals[metric].append(scores[metric])
    cis = {}
    for metric, values in vals.items():
        if values:
            lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            cis[metric] = (float(lo), float(hi))
        else:
            cis[metric] = (float("nan"), float("nan"))
    return cis


def performance_ci(y_true, probs) -> dict:
    """95% bootstrap CIs of accuracy, macro-F1 and AUROC (`CI_METRICS`), from `CI_RESAMPLES` resamples
    drawn with `CI_SEED` (`bootstrap_cis`), as a run's ``result.json["test_ci"]`` holds them:
    ``{"acc": [lo, hi], "macro_f1": [lo, hi], "auroc": [lo, hi], "n_boot": ..., "seed": ...}``."""
    cis = bootstrap_cis(y_true, probs, CI_METRICS, n=CI_RESAMPLES, seed=CI_SEED)
    return {**{metric: [lo, hi] for metric, (lo, hi) in cis.items()}, "n_boot": CI_RESAMPLES, "seed": CI_SEED}
