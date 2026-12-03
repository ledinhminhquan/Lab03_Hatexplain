import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from hxrepro.data.dataset import Post
from hxrepro.evaluate.bias import _fast_auc, bias_report, gmb, p_toxic, split_ids

COMMUNITIES = ["African", "Islam", "Jewish"]
METHODS = ["subgroup", "bpsn", "bnsp"]


def _fake(n=40, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"p{i}" for i in range(n)]
    labels2 = {i: ("toxic" if rng.random() < 0.5 else "non-toxic") for i in ids}
    cmap = {}
    for i in ids:
        k = rng.integers(0, 5)  # 0,1 -> None ; else subset of communities
        if k < 2:
            cmap[i] = None
        else:
            cmap[i] = [c for c in COMMUNITIES if rng.random() < 0.5] or [COMMUNITIES[0]]
    probs = {i: float(rng.random()) for i in ids}
    return ids, labels2, cmap, probs


def _post(pid, targets):
    return Post(pid, ("x",), ("normal",) * 3, tuple(tuple(t) for t in targets), ())


def _posts_from_cmap(cmap):
    # two annotators agree on the communities -> majority target = cmap value
    return {pid: _post(pid, [c or [], c or [], []]) for pid, c in cmap.items()}


def test_gmb_values():
    assert gmb([0.5, 1.0]) == pytest.approx(0.5708, abs=1e-4)
    assert gmb([0.31] + [1.0] * 9) == pytest.approx(0.4889, abs=1e-4)
    assert gmb([0.7] * 10) == pytest.approx(0.7)


def test_fast_auc_matches_sklearn():
    # the bootstrap's AUC: resampled (duplicated) posts and tied scores, with 0/1 or boolean labels
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(300):
        n = int(rng.integers(2, 60))
        y, s = rng.integers(0, 2, n), np.round(rng.random(n), 1)
        idx = rng.integers(0, n, n)
        y, s = y[idx], s[idx]
        if y.min() == y.max():
            continue
        want = roc_auc_score(y, s)
        assert _fast_auc(y, s) == pytest.approx(want, abs=1e-12)
        assert _fast_auc(y.astype(bool), s) == pytest.approx(want, abs=1e-12)
        checked += 1
    assert checked > 250
    for one_class in (np.ones(4, dtype=int), np.zeros(4, dtype=bool)):
        assert math.isnan(_fast_auc(one_class, np.arange(4.0)))


def test_p_toxic():
    assert p_toxic([0.25, 0.75]) == 0.75


def test_split_ids_match_notebook():
    from _original.bias_notebook import bias_evaluation_metric

    ids, labels2, cmap, _ = _fake()
    df = pd.DataFrame({
        "post_id": ids,
        "final_label": [labels2[i] for i in ids],
        "final_target_category": [cmap[i] for i in ids],
    })
    for method in METHODS:
        for community in COMMUNITIES:
            ref = bias_evaluation_metric(df, method, community)
            pos, neg = split_ids(labels2, cmap, method, community)
            assert pos == ref["positiveID"]
            assert neg == ref["negativeID"]


def _write_preds(path: Path, ids, labels2, probs):
    with open(path, "w", encoding="utf8") as fh:
        for i in ids:
            p = probs[i]
            fh.write(json.dumps({"post_id": i, "label": int(labels2[i] == "toxic"),
                                 "probs": [1 - p, p]}) + "\n")


def test_report_matches_notebook(tmp_path):
    from _original.bias_notebook import original_bias_aucs, original_gmb

    ids, labels2, cmap, probs = _fake()
    pred = tmp_path / "test_predictions.jsonl"
    _write_preds(pred, ids, labels2, probs)
    posts = _posts_from_cmap(cmap)
    rep = bias_report(pred, posts, {"test": ids}, communities=COMMUNITIES, n_boot=20)

    df = pd.DataFrame({
        "post_id": ids,
        "final_label": [labels2[i] for i in ids],
        "final_target_category": [cmap[i] for i in ids],
    })
    total = {}
    for i in ids:
        p = probs[i]
        total[i] = {"ground_truth": labels2[i],
                    "classification": "toxic" if p >= 0.5 else "non-toxic",
                    "classification_scores": {"non-toxic": 1 - p, "toxic": p}}
    ref = original_bias_aucs(total, df, COMMUNITIES)
    ref_gmb = original_gmb(ref, COMMUNITIES)
    for m in METHODS:
        for c in COMMUNITIES:
            assert rep["per_community"][m][c] == pytest.approx(ref[m][c], abs=1e-12)
        assert rep["gmb"][m] == pytest.approx(ref_gmb[m], abs=1e-12)
        lo, hi = rep["ci"][m]
        assert lo <= hi
        assert 0 < rep["ci"]["n_valid"][m] <= 20
    assert rep["ci"]["n_boot"] == 20
    saved = json.loads((tmp_path / "bias_scores.json").read_text(encoding="utf8"))
    assert saved["gmb"] == rep["gmb"]


def test_bootstrap_survives_single_class(tmp_path):
    ids = ["a", "b", "c", "d"]
    labels2 = {"a": "toxic", "b": "non-toxic", "c": "toxic", "d": "non-toxic"}
    cmap = {"a": ["African"], "b": ["African"], "c": None, "d": None}
    probs = {"a": 0.9, "b": 0.2, "c": 0.8, "d": 0.1}
    pred = tmp_path / "test_predictions.jsonl"
    _write_preds(pred, ids, labels2, probs)
    rep = bias_report(pred, _posts_from_cmap(cmap), {"test": ids},
                      communities=["African"], n_boot=50)
    # c and d have no top community: the BPSN and BNSP sets of African lack a class, the subgroup has both
    per_community = rep["per_community"]
    assert per_community["subgroup"]["African"] == 1.0
    assert math.isnan(per_community["bpsn"]["African"]) and math.isnan(per_community["bnsp"]["African"])
    # a resample counts for every method whose AUCs it defines, whatever the other methods give
    rng = np.random.default_rng(0)  # bias_report's generator: one draw of the 4 test posts per resample
    n_with_a_and_b = sum({0, 1} <= set(rng.integers(0, 4, size=4).tolist()) for _ in range(50))
    assert 0 < n_with_a_and_b < 50
    assert rep["ci"]["n_valid"] == {"subgroup": n_with_a_and_b, "bpsn": 0, "bnsp": 0} and rep["ci"]["n_boot"] == 50
    assert rep["ci"]["subgroup"] == (1.0, 1.0)
    assert all(math.isnan(v) for m in ("bpsn", "bnsp") for v in rep["ci"][m])
    saved = json.loads((tmp_path / "bias_scores.json").read_text(encoding="utf8"))
    assert saved["ci"]["n_valid"] == rep["ci"]["n_valid"] and saved["ci"]["subgroup"] == [1.0, 1.0]


def test_bias_scores_use_lf(tmp_path):
    ids, labels2, cmap, probs = _fake()
    pred = tmp_path / "test_predictions.jsonl"
    _write_preds(pred, ids, labels2, probs)
    bias_report(pred, _posts_from_cmap(cmap), {"test": ids}, communities=COMMUNITIES, n_boot=5)
    raw = (tmp_path / "bias_scores.json").read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw  # "\n" on Windows too
