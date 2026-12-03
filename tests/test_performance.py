import numpy as np
import pytest
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

import hxrepro.evaluate.performance as perf
from hxrepro.evaluate.performance import bootstrap_ci, bootstrap_cis, performance, softmax_np

Y3 = [0, 1, 2, 1, 0, 2, 1, 1, 2, 0, 1, 2]
P3 = np.array([
    [0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.3, 0.5, 0.2],
    [0.4, 0.4, 0.2], [0.1, 0.3, 0.6], [0.2, 0.7, 0.1], [0.5, 0.3, 0.2],
    [0.1, 0.2, 0.7], [0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.2, 0.5, 0.3],
])
Y2 = [0, 1, 1, 0, 1, 0, 1, 0]
P2 = np.array([[0.8, 0.2], [0.3, 0.7], [0.4, 0.6], [0.6, 0.4],
               [0.45, 0.55], [0.7, 0.3], [0.2, 0.8], [0.35, 0.65]])


def test_performance_three_classes_matches_sklearn():
    out = performance(Y3, P3, 3)
    pred = P3.argmax(1)
    assert set(out) == {"acc", "macro_f1", "precision_macro", "recall_macro", "auroc", "confusion"}
    assert out["acc"] == pytest.approx(accuracy_score(Y3, pred))
    assert out["macro_f1"] == pytest.approx(f1_score(Y3, pred, average="macro"))
    assert out["precision_macro"] == pytest.approx(precision_score(Y3, pred, average="macro"))
    assert out["recall_macro"] == pytest.approx(recall_score(Y3, pred, average="macro"))
    assert out["auroc"] == pytest.approx(roc_auc_score(Y3, P3, multi_class="ovo", average="macro"))
    assert np.array_equal(out["confusion"], confusion_matrix(Y3, pred, labels=[0, 1, 2]))


def test_performance_two_classes_matches_sklearn():
    out = performance(Y2, P2, 2)
    pred = P2.argmax(1)
    assert out["auroc"] == pytest.approx(roc_auc_score(Y2, P2[:, 1]))
    assert out["macro_f1"] == pytest.approx(f1_score(Y2, pred, average="macro"))
    assert np.array(out["confusion"]).shape == (2, 2)


def test_softmax_rows_sum_to_one_and_stable():
    z = np.array([[1000.0, 1001.0, 999.0], [0.0, 0.0, 0.0]])
    s = softmax_np(z)
    assert np.isfinite(s).all()
    assert np.allclose(s.sum(1), 1.0)
    assert np.allclose(s[1], 1 / 3)


@pytest.mark.parametrize("metric", ["acc", "macro_f1", "auroc"])
def test_bootstrap_ci_brackets_point(metric):
    lo, hi = bootstrap_ci(Y3, P3, metric, n=200, seed=0)
    point = performance(Y3, P3, 3)[metric]
    assert lo <= point <= hi


def test_bootstrap_ci_deterministic_and_small_sample_no_error():
    assert bootstrap_ci(Y3, P3, "macro_f1", n=50, seed=1) == bootstrap_ci(Y3, P3, "macro_f1", n=50, seed=1)
    lo, hi = bootstrap_ci([0, 1, 2], P3[:3], "acc", n=20, seed=0)
    assert isinstance(lo, float) and isinstance(hi, float)


def _single_metric_bootstraps(y, probs, metrics, n, seed):
    """Each metric's own percentile bootstrap (resamples missing a class are skipped, 95% interval), by metric. A
    resample does not depend on the metric, so each is drawn and scored once and every metric reads its score."""
    y, rng, values = np.asarray(y), np.random.default_rng(seed), {metric: [] for metric in metrics}
    for _ in range(n):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) == probs.shape[1]:
            scores = performance(y[idx], probs[idx], probs.shape[1])
            for metric in metrics:
                values[metric].append(scores[metric])
    return {metric: tuple(float(v) for v in np.percentile(values[metric], [2.5, 97.5])) for metric in metrics}


@pytest.mark.parametrize("y, probs", [(Y3, P3), (Y2, P2)])
def test_bootstrap_cis_score_every_metric_on_the_same_resamples(y, probs):
    cis = bootstrap_cis(y, probs, ("acc", "macro_f1", "auroc"), n=300, seed=3)
    assert cis == _single_metric_bootstraps(y, probs, ("acc", "macro_f1", "auroc"), 300, 3)
    assert bootstrap_ci(y, probs, "auroc", n=300, seed=3) == cis["auroc"]


def test_bootstrap_cis_without_a_valid_resample_are_nan():
    lo, hi = bootstrap_cis([0, 0, 0], P2[:3], ("acc", "auroc"), n=20, seed=0)["auroc"]  # never both classes
    assert np.isnan(lo) and np.isnan(hi)


def test_performance_ci_is_the_95_percent_interval_of_1000_seeded_resamples(monkeypatch):
    assert (perf.CI_RESAMPLES, perf.CI_SEED, perf.CI_METRICS) == (1000, 0, ("acc", "macro_f1", "auroc"))
    monkeypatch.setattr(perf, "CI_RESAMPLES", 200)  # the same computation with fewer resamples, for speed
    reference = _single_metric_bootstraps(Y3, P3, perf.CI_METRICS, 200, 0)
    assert perf.performance_ci(Y3, P3) == {**{m: list(reference[m]) for m in perf.CI_METRICS}, "n_boot": 200,
                                           "seed": 0}
