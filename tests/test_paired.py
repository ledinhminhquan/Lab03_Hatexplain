"""The paired bootstrap over test posts (spec section 4.4) and the per-post ERASER scores it resamples.

Every post, record and prediction here is made up (words ``w<k>``, ids ``p<k>``); the scorer of the comparisons is the
vendored, unmodified ERASER ``metrics.py``. The ``data`` test reads the archived R1 and R0 runs of ``results/`` (read
only), which every copy of the repository holds.
"""
import gzip
import itertools
import json
import shutil
import warnings

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, auc, f1_score, precision_recall_curve

from hxrepro import paths
from hxrepro.data import align
from hxrepro.data.align import AlignedPost
from hxrepro.data.batching import LABELS
from hxrepro.evaluate import crossdata, eraser, paired


def _per_post(values, key="token_f1"):
    return {f"p{i}": {key: float(v)} for i, v in enumerate(values)}


def _predictions(rng, n, num_classes=3, accuracy=0.6):
    """``n`` made-up predictions: labels of every class, probabilities whose argmax is the label about ``accuracy`` of
    the time."""
    labels = rng.integers(0, num_classes, n)
    out = {}
    for i, label in enumerate(labels):
        probs = rng.dirichlet(np.ones(num_classes))
        if rng.uniform() < accuracy:
            probs[label] += 1.0
        out[f"p{i}"] = {"label": int(label), "probs": (probs / probs.sum()).tolist()}
    return out


# --- paired_bootstrap ------------------------------------------------------------------------------

def test_a_model_against_itself_differs_by_zero_with_a_zero_interval():
    rng = np.random.default_rng(0)
    seeds = [_per_post(rng.uniform(size=50)) for _ in range(3)]
    assert paired.paired_bootstrap(seeds, seeds, "token_f1") == {"diff": 0.0, "lo": 0.0, "hi": 0.0}
    predictions = [_predictions(rng, 60) for _ in range(3)]
    for metric in ("macro_f1", "acc"):
        assert paired.paired_bootstrap(predictions, predictions, metric) == {"diff": 0.0, "lo": 0.0, "hi": 0.0}


def test_a_side_better_by_a_constant_on_every_post_differs_by_that_constant():
    rng = np.random.default_rng(1)
    a = [_per_post(rng.uniform(0, 0.8, size=40)) for _ in range(3)]
    b = [{post: {"token_f1": scores["token_f1"] + 0.125} for post, scores in seed.items()} for seed in a]
    result = paired.paired_bootstrap(a, b, "token_f1")
    assert result == pytest.approx({"diff": 0.125, "lo": 0.125, "hi": 0.125}, abs=1e-12)
    reverse = paired.paired_bootstrap(b, a, "token_f1")  # b - a, whichever side is better
    assert reverse == pytest.approx({"diff": -0.125, "lo": -0.125, "hi": -0.125}, abs=1e-12)


def test_the_difference_is_of_the_seed_means_and_the_interval_brackets_it():
    rng = np.random.default_rng(2)
    a = [_predictions(rng, 80, accuracy=0.5) for _ in range(3)]
    b = [_predictions(rng, 80, accuracy=0.8) for _ in range(2)]  # another number of seeds: the posts are paired
    b = [{post: seed[post] for post in a[0]} for seed in b]  # same posts, another order: matched by post id
    result = paired.paired_bootstrap(a, b, "macro_f1", n=300, seed=7)

    def sklearn_macro_f1(seed):
        labels = [seed[post]["label"] for post in sorted(seed)]
        predicted = [int(np.argmax(seed[post]["probs"])) for post in sorted(seed)]
        return f1_score(labels, predicted, average="macro", labels=[0, 1, 2], zero_division=0)

    expected = np.mean([sklearn_macro_f1(seed) for seed in b]) - np.mean([sklearn_macro_f1(seed) for seed in a])
    assert result["diff"] == pytest.approx(expected, abs=1e-12)
    assert result["lo"] < result["diff"] < result["hi"]
    assert paired.paired_bootstrap(a, b, "macro_f1", n=300, seed=7) == result  # seeded: the same draws again
    assert paired.paired_bootstrap(a, b, "macro_f1", n=300, seed=8) != result


@pytest.mark.parametrize("num_classes", [3, 2])
def test_macro_f1_and_accuracy_of_every_draw_are_sklearn_s(num_classes):
    rng = np.random.default_rng(3)
    seeds = [_predictions(rng, 30, num_classes) for _ in range(2)]
    ids = sorted(seeds[0])
    draws = [rng.integers(0, len(ids), len(ids)) for _ in range(5)] + [np.zeros(len(ids), dtype=int)]  # one post only
    weights = np.array([np.bincount(draw, minlength=len(ids)) for draw in draws], dtype=float)
    for metric, score in (("macro_f1", lambda y, p: f1_score(y, p, average="macro", labels=list(range(num_classes)),
                                                             zero_division=0)),
                          ("acc", accuracy_score)):
        ours = paired._side_scores(seeds, ids, metric, weights)
        expected = [np.mean([score([seed[ids[i]]["label"] for i in draw],
                                   [int(np.argmax(seed[ids[i]]["probs"])) for i in draw]) for seed in seeds])
                    for draw in draws]
        np.testing.assert_allclose(ours, expected, rtol=0, atol=1e-12)


def test_both_sides_must_hold_the_same_posts():
    a = [_per_post([0.1, 0.2, 0.3]) for _ in range(3)]
    fewer = [_per_post([0.1, 0.2, 0.3]) for _ in range(2)] + [_per_post([0.1, 0.2])]
    with pytest.raises(ValueError, match="same posts") as missing:
        paired.paired_bootstrap(a, fewer, "token_f1")  # a post that one side lacks is an error, never skipped
    assert "p2" in str(missing.value)
    other = [{"q0": {"token_f1": 0.1}, "p1": {"token_f1": 0.2}, "p2": {"token_f1": 0.3}}] * 3
    with pytest.raises(ValueError, match="same posts"):
        paired.paired_bootstrap(a, other, "token_f1")
    with pytest.raises(ValueError, match="same posts"):  # the seeds of one side too
        paired.paired_bootstrap([a[0], fewer[2]], a, "token_f1")
    with pytest.raises(ValueError, match="seed"):
        paired.paired_bootstrap([], a, "token_f1")


def test_a_contrast_of_four_arms_gives_the_effects_of_the_2x2_design():
    rng = np.random.default_rng(4)
    base = rng.uniform(0, 0.5, size=60)
    gains = {"as_run": 0.0, "b1_only": 0.02, "b2_only": 0.1, "proposed": 0.12}  # additive: no interaction
    arms = {arm: [_per_post(base + gain + rng.normal(0, 0.01, size=60)) for _ in range(3)]
            for arm, gain in gains.items()}
    interaction = paired.bootstrap_contrast([(1.0, arms["proposed"]), (-1.0, arms["b1_only"]),
                                             (-1.0, arms["b2_only"]), (1.0, arms["as_run"])], "token_f1")
    assert abs(interaction["diff"]) < 0.01 and interaction["lo"] < 0 < interaction["hi"]
    b2 = paired.bootstrap_contrast([(0.5, arms["b2_only"]), (0.5, arms["proposed"]), (-0.5, arms["as_run"]),
                                    (-0.5, arms["b1_only"])], "token_f1")
    assert b2["diff"] == pytest.approx(0.1, abs=0.01) and b2["lo"] > 0
    # a two-term contrast is the paired bootstrap of b - a
    assert paired.bootstrap_contrast([(-1.0, arms["as_run"]), (1.0, arms["proposed"])], "token_f1") == \
        paired.paired_bootstrap(arms["as_run"], arms["proposed"], "token_f1")


# --- the decision rule of section 4.4 ----------------------------------------------------------------

def _ci(diff, lo, hi):
    return {"diff": diff, "lo": lo, "hi": hi}


UP, DOWN = _ci(0.05, 0.02, 0.08), _ci(-0.05, -0.08, -0.02)  # a paired interval entirely above 0, entirely below 0
NEITHER = _ci(0.01, -0.02, 0.04)  # an interval that holds 0
TOUCHES_ABOVE, TOUCHES_BELOW = _ci(0.03, 0.0, 0.06), _ci(-0.03, -0.06, 0.0)  # an interval that ends at 0


@pytest.mark.parametrize("macro_f1, token_f1, auprc, expected", [
    # cải thiện, the one label section 4.4 registers: token F1 up, AUPRC up, macro-F1 non-inferior (lower end > -0.01)
    (_ci(0.0, -0.009, 0.01), UP, UP, "cải thiện"),
    # đánh đổi: token F1 and AUPRC up, macro-F1 not non-inferior and surely lower (its upper end below 0, ruling
    # R-P39); the old mirror rule called the first case xấu đi
    (_ci(-0.05, -0.07, -0.03), UP, UP, "đánh đổi"),  # macro-F1 surely down by more than 0.01
    (_ci(-0.029, -0.042, -0.015), UP, UP, "đánh đổi"),
    (_ci(-0.02, -0.04, -0.005), UP, UP, "đánh đổi"),
    # token F1 and AUPRC up, macro-F1 not non-inferior but not surely lower either: no trade-off is shown (R-P39)
    (_ci(0.002, -0.012, 0.016), UP, UP, "không đủ bằng chứng"),
    (_ci(0.0, -0.010, 0.01), UP, UP, "không đủ bằng chứng"),  # a lower end of exactly -0.01 is not above it
    (_ci(-0.02, -0.04, 0.0), UP, UP, "không đủ bằng chứng"),  # an upper end of exactly 0 is not below it
    # xấu đi: token F1 and AUPRC both down, or macro-F1 surely down by more than 0.01 while they are not both up
    (_ci(0.0, -0.005, 0.01), DOWN, DOWN, "xấu đi"),
    (_ci(-0.05, -0.07, -0.03), DOWN, DOWN, "xấu đi"),
    (_ci(-0.05, -0.07, -0.03), NEITHER, UP, "xấu đi"),
    (_ci(-0.05, -0.07, -0.03), UP, DOWN, "xấu đi"),
    (_ci(-0.03, -0.05, -0.010), NEITHER, NEITHER, "không đủ bằng chứng"),  # the boundary: an upper end of exactly -0.01
    # không đủ bằng chứng: everything else
    (_ci(0.0, -0.005, 0.01), NEITHER, UP, "không đủ bằng chứng"),  # token F1's interval holds 0
    (_ci(0.0, -0.005, 0.01), UP, DOWN, "không đủ bằng chứng"),  # one up, one down
    (_ci(0.0, -0.005, 0.01), DOWN, NEITHER, "không đủ bằng chứng"),
    (_ci(0.0, -0.005, 0.01), NEITHER, NEITHER, "không đủ bằng chứng"),
    # an interval that touches 0 is neither up nor down
    (_ci(0.0, -0.005, 0.01), TOUCHES_ABOVE, UP, "không đủ bằng chứng"),
    (_ci(-0.05, -0.07, -0.03), UP, TOUCHES_ABOVE, "xấu đi"),  # so token F1 and AUPRC are not both up
    (_ci(0.0, -0.005, 0.01), TOUCHES_BELOW, DOWN, "không đủ bằng chứng"),
])
def test_the_decision_rule_of_section_4_4(macro_f1, token_f1, auprc, expected):
    assert paired.verdict({"macro_f1": macro_f1, "token_f1": token_f1, "auprc": auprc}) == expected


@pytest.mark.parametrize("macro_f1, token_f1, auprc, expected", [
    (_ci(0.0, -0.009, 0.01), UP, UP, "đạt §4.4"),
    (_ci(0.0, -0.010, 0.01), UP, UP, "không đạt §4.4 vì cận dưới CI của Macro F1 ≤ −0,01"),
    (_ci(0.002, -0.012, 0.016), UP, UP, "không đạt §4.4 vì cận dưới CI của Macro F1 ≤ −0,01"),  # whatever its label
    (_ci(-0.029, -0.042, -0.015), UP, UP, "không đạt §4.4 vì cận dưới CI của Macro F1 ≤ −0,01"),
    (_ci(0.0, -0.005, 0.01), DOWN, DOWN,
     "không đạt §4.4 vì Token F1 không tăng với CI trên 0; AUPRC không tăng với CI trên 0"),
    (_ci(-0.05, -0.07, -0.03), TOUCHES_ABOVE, UP,
     "không đạt §4.4 vì Token F1 không tăng với CI trên 0; cận dưới CI của Macro F1 ≤ −0,01"),
])
def test_the_reason_gives_the_registered_outcome_and_the_conditions_that_fail(macro_f1, token_f1, auprc, expected):
    assert paired.reason({"macro_f1": macro_f1, "token_f1": token_f1, "auprc": auprc}) == expected


def test_only_the_registered_label_meets_section_4_4():
    f1s = [_ci(0.0, -0.009, 0.01), _ci(0.0, -0.01, 0.01), _ci(-0.03, -0.05, -0.01), _ci(-0.05, -0.07, -0.03)]
    plausibility = [UP, DOWN, NEITHER, TOUCHES_ABOVE, TOUCHES_BELOW]
    seen = set()
    for f1, token, auprc in itertools.product(f1s, plausibility, plausibility):
        results = {"macro_f1": f1, "token_f1": token, "auprc": auprc}
        label, why = paired.verdict(results), paired.reason(results)
        seen.add(label)
        assert (why == paired.MET) == (label == paired.IMPROVED), (results, label, why)
        assert why == paired.MET or why.startswith(f"{paired.NOT_MET} vì "), why
    assert seen == set(paired.VERDICTS) == {"cải thiện", "đánh đổi", "xấu đi", "không đủ bằng chứng"}
    assert (paired.MET, paired.NOT_MET) == ("đạt §4.4", "không đạt §4.4")


def test_the_decision_rule_gives_its_four_labels_on_made_up_runs():
    rng = np.random.default_rng(5)
    n = 200
    predictions = [_predictions(rng, n) for _ in range(3)]
    worse_predictions = [{post: {"label": p["label"], "probs": np.roll(p["probs"], 1).tolist()}  # mostly wrong now
                          for post, p in seed.items()} for seed in predictions]
    plausibility = [{f"p{i}": {"token_f1": float(t), "auprc": float(a)}
                     for i, (t, a) in enumerate(zip(rng.uniform(0.3, 0.6, n), rng.uniform(0.6, 0.9, n)))}
                    for _ in range(3)]

    def shifted(by_seed, token, auprc):
        return [{post: {"token_f1": s["token_f1"] + token(i), "auprc": s["auprc"] + auprc(i)}
                 for i, (post, s) in enumerate(seed.items())} for seed in by_seed]

    def decide(b_plausibility, b_predictions):
        results = {metric: paired.paired_bootstrap(plausibility, b_plausibility, metric)
                   for metric in ("token_f1", "auprc")}
        results["macro_f1"] = paired.paired_bootstrap(predictions, b_predictions, "macro_f1")
        return paired.verdict(results)

    assert decide(shifted(plausibility, lambda i: 0.05, lambda i: 0.02), predictions) == "cải thiện"
    noise = lambda i: 0.05 * (-1) ** i  # noqa: E731 - a gain of exactly 0 on average
    assert decide(shifted(plausibility, noise, noise), predictions) == "không đủ bằng chứng"
    assert decide(shifted(plausibility, lambda i: -0.05, lambda i: -0.02), predictions) == "xấu đi"
    # plausibility surely up while macro-F1 surely falls: a trade-off (the old mirror rule called it xấu đi)
    assert decide(shifted(plausibility, lambda i: 0.05, lambda i: 0.02), worse_predictions) == "đánh đổi"
    assert decide(shifted(plausibility, noise, noise), worse_predictions) == "xấu đi"  # and plausibility not up


def test_the_decision_rule_needs_finite_intervals():
    for decide in (paired.verdict, paired.reason):
        with pytest.raises(ValueError, match="finite"):
            decide({"macro_f1": _ci(0.0, float("nan"), 0.0), "token_f1": _ci(0.1, 0.05, 0.2),
                    "auprc": _ci(0.1, 0.05, 0.2)})


# --- per-post ERASER scores ------------------------------------------------------------------------

def _post(post_id, label3, tokens, positions, rationales=3):
    """A test post whose human rationale (the union of the masks) is ``positions``."""
    mask = tuple(int(i in positions) for i in range(len(tokens)))
    masks = (mask,) * rationales + ((0,) * len(tokens),) * (3 - rationales)
    return AlignedPost(post_id, "test", label3, "toxic", tuple(tokens), masks, rationales)


def _record(post_id, classification, scores, soft, top, comprehensiveness, sufficiency):
    return {
        "annotation_id": post_id,
        "classification": classification,
        "classification_scores": dict(zip(LABELS[3], scores)),
        "rationales": [{"docid": post_id,
                        "hard_rationale_predictions": [{"end_token": i + 1, "start_token": i} for i in top],
                        "soft_rationale_predictions": soft, "truth": 0}],
        "sufficiency_classification_scores": dict(zip(LABELS[3], sufficiency)),
        "comprehensiveness_classification_scores": dict(zip(LABELS[3], comprehensiveness)),
    }


def _made_up_explanations(rng, n=40, bert=False):
    """Toxic test posts of 1 to 14 tokens (BERT: ids within [CLS] ... [SEP]) with random rationales, one of them
    without any, and explanation records whose top 5 are the highest of random (sometimes tied) soft scores."""
    posts, records = [], []
    for i in range(n):
        length = int(rng.integers(1, 15))
        if bert:
            tokens = ["101", *(str(t) for t in rng.integers(1000, 3000, length)), "102"]
        else:
            tokens = [f"w{t}" for t in rng.integers(0, 9, length)]
        positions = [] if i == 3 else [int(j) for j in np.flatnonzero(rng.uniform(size=len(tokens)) < 0.4)]
        posts.append(_post(f"p{i}", ("hatespeech", "offensive")[i % 2], tokens, positions, rationales=2 + i % 2))
        soft = np.round(rng.dirichlet(np.ones(len(tokens))), 2 if i % 5 == 0 else 6).tolist()  # ties now and then
        top = sorted(range(len(soft)), key=lambda j: soft[j])[-5:]
        scores, comp, suff = (rng.dirichlet(np.ones(3)).tolist() for _ in range(3))
        records.append(_record(f"p{i}", LABELS[3][int(np.argmax(scores))], scores, soft, top, comp, suff))
    return posts, records


def _scored_by_metrics_py(tmp_path, posts, records, empty=()):
    """Ground truth of ``posts`` and ``records`` scored by metrics.py into ``tmp_path/run``: returns the run's
    explanation file and its ERASER scores (``empty``: the posts whose contrast input is empty)."""
    eraser.write_ground_truth(posts, tmp_path / "gt")
    stats = {"n_posts": len(records), "n_empty_contrast": len(empty), "empty_post_ids": list(empty),
             "n_nan_guarded": 0, "nan_guarded_post_ids": []}
    scores = eraser.score_explanations(records, stats, tmp_path / "gt", tmp_path / "run")
    return tmp_path / "run" / eraser.EXPLANATIONS_FILE, scores


@pytest.mark.parametrize("bert", [False, True])
def test_per_post_plausibility_averages_to_what_metrics_py_reports(tmp_path, bert):
    posts, records = _made_up_explanations(np.random.default_rng(6), bert=bert)
    explanations, scores = _scored_by_metrics_py(tmp_path, posts, records)
    per_post = paired.per_post_plausibility(explanations, tmp_path / "gt")
    assert list(per_post) == [record["annotation_id"] for record in records]  # in the order of the records
    assert all(set(values) == {"token_f1", "auprc"} for values in per_post.values())
    # metrics.py's token_prf.instance_macro.f1 and token_soft_metrics.auprc are the plain means over the posts
    assert abs(paired.mean_score(per_post, "token_f1") - scores["summary"]["token_f1"]) <= 1e-9
    assert abs(paired.mean_score(per_post, "auprc") - scores["summary"]["auprc"]) <= 1e-9
    # a post without rationale: no rationale token can be predicted, so its token F1 is 0; and its soft scores have no
    # positive to recall, so its AUPRC is what sklearn gives that curve (sklearn 1.5 sets the recall to 1 and warns)
    assert per_post["p3"]["token_f1"] == 0.0
    soft = records[3]["rationales"][0]["soft_rationale_predictions"]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="No positive class found in y_true", category=UserWarning)
        precision, recall, _ = precision_recall_curve([0] * len(soft), soft)
    assert per_post["p3"]["auprc"] == auc(recall, precision)


def test_per_post_plausibility_of_a_post_by_hand(tmp_path):
    posts = [_post("a", "offensive", ["w0", "w1", "w2", "w3", "w4", "w5", "w6"], [1, 2, 6]),
             _post("b", "hatespeech", ["w0", "w1"], [0])]
    records = [_record("a", "offensive", [0.1, 0.2, 0.7], [0.30, 0.25, 0.05, 0.10, 0.02, 0.08, 0.20], [5, 3, 6, 1, 0],
                       [0.2, 0.5, 0.3], [0.1, 0.1, 0.8]),
               _record("b", "hatespeech", [0.6, 0.2, 0.2], [0.4, 0.6], [0, 1], [0.3, 0.4, 0.3], [0.5, 0.2, 0.3])]
    _, scores = _scored_by_metrics_py(tmp_path, posts, records)
    per_post = paired.per_post_plausibility(tmp_path / "run" / eraser.EXPLANATIONS_FILE, tmp_path / "gt")
    # a: 2 of the 5 predicted tokens (1, 6) are among the 3 rationale tokens: P 2/5, R 2/3, F1 = 2PR / (P + R) = 1/2
    assert per_post["a"]["token_f1"] == pytest.approx(0.5)
    # b: both tokens predicted, one in the rationale: P 1/2, R 1; and the rationale token scores below the other
    assert per_post["b"]["token_f1"] == pytest.approx(2 / 3)
    assert (per_post["a"]["token_f1"] + per_post["b"]["token_f1"]) / 2 == pytest.approx(scores["summary"]["token_f1"])


def _unscored(tmp_path, posts, records, empty=()):
    """Ground truth of ``posts`` and a run folder holding ``records`` and the explanation statistics of an
    ``eraser_scores.json`` (``empty``: the posts whose contrast input is empty), without running metrics.py."""
    eraser.write_ground_truth(posts, tmp_path / "gt")
    run = tmp_path / "run"
    run.mkdir()
    (run / eraser.EXPLANATIONS_FILE).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")
    stats = {"n_posts": len(records), "n_empty_contrast": len(empty), "empty_post_ids": list(empty)}
    (run / eraser.SCORES_FILE).write_text(json.dumps({"explanation_stats": stats}), encoding="utf8")
    return run / eraser.EXPLANATIONS_FILE


def test_per_post_plausibility_refuses_records_that_metrics_py_could_not_score(tmp_path):
    posts, records = _made_up_explanations(np.random.default_rng(7), n=6)
    _unscored(tmp_path, posts, records)
    for edit, reason in ((lambda rs: rs[:-1], "1 missing"),
                         (lambda rs: [*rs[:-1], {**rs[-1], "rationales": [{**rs[-1]["rationales"][0],
                                                                         "soft_rationale_predictions": [0.5]}]}],
                          "soft scores")):
        broken = tmp_path / "broken.jsonl"
        broken.write_text("".join(json.dumps(r) + "\n" for r in edit(records)), encoding="utf8")
        with pytest.raises(ValueError, match=reason):
            paired.per_post_plausibility(broken, tmp_path / "gt")


def test_per_post_faithfulness_is_each_post_s_drop_and_can_leave_out_the_empty_posts(tmp_path):
    posts, records = _made_up_explanations(np.random.default_rng(8))
    empty = ["p1", "p4"]
    explanations, scores = _scored_by_metrics_py(tmp_path, posts, records, empty=empty)
    per_post = paired.per_post_faithfulness(explanations)
    assert per_post == {record["annotation_id"]: crossdata.faithfulness_drops(record) for record in records}
    for name in ("comprehensiveness", "sufficiency"):  # the means are metrics.py's
        assert abs(paired.mean_score(per_post, name) - scores["summary"][name]) <= 1e-12, name
    # the empty posts are those that eraser_scores.json beside the explanations names
    kept = paired.per_post_faithfulness(explanations, drop_empty=True)
    assert list(kept) == [post for post in per_post if post not in empty]
    assert {name: paired.mean_score(kept, name) for name in ("comprehensiveness", "sufficiency")} == pytest.approx(
        crossdata.without_empty(records, empty))


def test_the_per_post_files_may_be_the_gzip_archives_that_results_keeps(tmp_path):
    posts, records = _made_up_explanations(np.random.default_rng(9), n=12)
    explanations = _unscored(tmp_path, posts, records, empty=["p2"])
    archive = tmp_path / "archive"
    archive.mkdir()
    shutil.copy(tmp_path / "run" / eraser.SCORES_FILE, archive / eraser.SCORES_FILE)
    with gzip.open(archive / f"{eraser.EXPLANATIONS_FILE}.gz", "wb") as fh:
        fh.write(explanations.read_bytes())
    gz = archive / f"{eraser.EXPLANATIONS_FILE}.gz"
    gt = tmp_path / "gt"
    assert paired.per_post_plausibility(gz, gt) == paired.per_post_plausibility(explanations, gt)
    assert paired.per_post_faithfulness(gz, True) == paired.per_post_faithfulness(explanations, drop_empty=True)
    lines = [{"post_id": "p0", "label": 2, "probs": [0.1, 0.2, 0.7]},
             {"post_id": "p1", "label": 0, "probs": [0.5, 0.3, 0.2]}]
    with gzip.open(archive / "test_predictions.jsonl.gz", "wt", encoding="utf8") as fh:
        fh.write("".join(json.dumps(line) + "\n" for line in lines))
    assert paired.per_post_predictions(archive / "test_predictions.jsonl.gz") == {
        line["post_id"]: {"label": line["label"], "probs": line["probs"]} for line in lines}


def test_per_post_predictions_refuse_a_post_listed_twice(tmp_path):
    path = tmp_path / "test_predictions.jsonl"
    path.write_text("".join(json.dumps({"post_id": "p0", "label": 1, "probs": [0.5, 0.5]}) + "\n" for _ in range(2)),
                    encoding="utf8")
    with pytest.raises(ValueError, match="p0"):
        paired.per_post_predictions(path)


#: An R1 run and R0 as the archive keeps them (read only): the bytes of the runs that the reproduction left in runs/,
#: the explanations gzipped.
R1_RUN = paths.results_dir() / "r1" / "birnn_hatexplain_3c_lam100_s42"
R0_RUN = paths.results_dir() / "r0"


@pytest.mark.parametrize("run, mode", [
    pytest.param(R1_RUN, "word", marks=pytest.mark.data("word_cache")),
    pytest.param(R0_RUN, "bert", marks=pytest.mark.data("bert_cache")),
])
def test_per_post_scores_reproduce_the_eraser_scores_of_a_real_run(tmp_path, run, mode):
    test = [post for post in align.load_cache(mode).values() if post.split == "test"]
    eraser.write_ground_truth(test, tmp_path / "gt")
    summary = json.loads((run / eraser.SCORES_FILE).read_text(encoding="utf8"))["summary"]
    explanations = run / f"{eraser.EXPLANATIONS_FILE}.gz"
    plausibility = paired.per_post_plausibility(explanations, tmp_path / "gt")
    faithfulness = paired.per_post_faithfulness(explanations)
    assert len(plausibility) == len(faithfulness) == 1142  # the toxic test posts
    for per_post, metric in ((plausibility, "token_f1"), (plausibility, "auprc"),
                             (faithfulness, "comprehensiveness"), (faithfulness, "sufficiency")):
        assert abs(paired.mean_score(per_post, metric) - summary[metric]) <= 1e-9, metric
