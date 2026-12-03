"""The paired bootstrap of spec section 4.4 and the per-post scores it resamples.

Two models are compared on the same test posts. ``paired_bootstrap`` draws posts with replacement, the same draw for
both sides; on each draw it scores the run of every seed of a side, averages the seeds of that side and takes the
difference b - a. Its interval holds the 2.5th to 97.5th percentiles of that difference over ``N_RESAMPLES`` draws,
made by a generator seeded with ``SEED``. ``bootstrap_contrast`` does the same for any weighted sum of sides, such as
the effects of the 2x2 design. A post that one run lacks is an error, never left out: the two sides are compared on
one set of posts, matched by post id.

The per-post scores are those of the ERASER ``metrics.py`` that scored the runs (``third_party/HateXplain/
eraserbenchmark``, unmodified):

- ``per_post_plausibility``: each post's token F1 and AUPRC;
- ``per_post_faithfulness``: its comprehensiveness and sufficiency;
- ``mean_score``: their average, as metrics.py takes it.

``per_post_predictions`` reads a predictions file. On each draw, macro-F1 and accuracy are computed from its
confusion counts, with the definitions of ``performance.performance``: the predicted class is the argmax of the
probabilities, and each class's F1 is 0 when the class is neither true nor predicted.

``verdict`` labels the paired intervals of proposed - as_run by the decision rule of spec section 4.4 (rulings R-P36
and R-P39): only ``IMPROVED`` is registered; the other labels are descriptive and say which part of the rule failed,
``TRADE_OFF`` only for a macro-F1 that is surely lower (its interval entirely below 0). ``reason`` gives the registered
outcome in words, with the conditions of the rule that fail.
"""
from __future__ import annotations

import gzip
import json
import math
import warnings
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from sklearn.metrics import auc, precision_recall_curve

from hxrepro.evaluate import eraser
from hxrepro.evaluate.crossdata import faithfulness_drops

#: Spec section 4.4: 1,000 resamples of the test posts. The seed makes a comparison repeatable.
N_RESAMPLES = 1000
SEED = 0
CONFIDENCE = 0.95
#: The metrics computed on each draw from per-post ``label`` and ``probs``; any other metric is a per-post value.
CLASSIFICATION_METRICS = ("acc", "macro_f1")
#: The decision of spec section 4.4 and its labels (rulings R-P36 and R-P39). Only IMPROVED is registered: it is
#: section 4.4's rule met. The others are descriptive.
DECISION_METRICS = ("macro_f1", "token_f1", "auprc")
IMPROVED, TRADE_OFF, WORSE, INCONCLUSIVE = "cải thiện", "đánh đổi", "xấu đi", "không đủ bằng chứng"
VERDICTS = (IMPROVED, TRADE_OFF, WORSE, INCONCLUSIVE)
#: The registered outcome, in words: section 4.4 met (IMPROVED) or not (every other label).
MET, NOT_MET = "đạt §4.4", "không đạt §4.4"
#: Macro-F1 is non-inferior when the lower end of its interval is above -MARGIN.
MARGIN = 0.01
_MARGIN_TEXT = f"−{MARGIN:g}".replace(".", ",")  # as the tables write it: −0,01


def read_jsonl(path: Path) -> list[dict]:
    """The JSON lines of ``path``: a ``.jsonl`` file, or its gzip archive ``.jsonl.gz`` (as ``results/`` keeps them)."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _documents(gt_dir: Path) -> dict[str, tuple[int, set[int]]]:
    """Per post of the test split of the ERASER ground truth in ``gt_dir``: the number of tokens of its document, as
    ``load_flattened_documents`` reads it (lines stripped, empty lines and empty tokens dropped), and the positions of
    its human rationale (the tokens of its evidence spans)."""
    truth = {}
    for annotation in read_jsonl(Path(gt_dir) / "test.jsonl"):
        post_id = annotation["annotation_id"]
        positions = {t for group in annotation["evidences"] for evidence in group
                     for t in range(evidence["start_token"], evidence["end_token"])}
        with open(Path(gt_dir) / "docs" / post_id, "r", encoding="utf8") as fh:
            lines = [line.strip() for line in fh.readlines()]
        length = sum(len([token for token in line.split(" ") if token]) for line in lines if line)
        truth[post_id] = (length, positions)
    return truth


def _f1(precision: float, recall: float) -> float:
    """``metrics.py``'s ``_f1``: 0 when either is 0, else their harmonic mean."""
    if precision == 0 or recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def per_post_plausibility(explanations_jsonl: Path, gt_dir: Path) -> dict[str, dict[str, float]]:
    """Token F1 and AUPRC of each explained post, as the ERASER ``metrics.py`` computes them before it averages.

    ``explanations_jsonl`` holds a run's explanation records (``explanations_top5.jsonl``, or its ``.gz``). ``gt_dir``
    holds the ground truth they are scored against (``eraser.write_ground_truth``: ``test.jsonl`` and ``docs/``), whose
    test split must list exactly the explained posts. Per post, as metrics.py computes it:

    - ``token_f1`` is the instance F1 of ``score_hard_rationale_predictions`` on token-level rationales. Precision
      |T ∩ P| / |P| and recall |T ∩ P| / |T| compare the predicted tokens P (the hard rationale, the run's top 5) with
      the tokens T of the human rationale (the union of the annotators'). Each is 0 when its denominator is, and the F1
      is 0 when either is;
    - ``auprc`` is ``sklearn.metrics.auc`` of the ``precision_recall_curve`` of the soft scores against T
      (``_auprc``). For a post without rationale token, sklearn's curve sets recall to 1 (and says so in a warning,
      which is muted here as it is in no way an error of the run).

    metrics.py reports ``token_prf.instance_macro.f1`` and ``token_soft_metrics.auprc``: the plain means of these
    scores over the posts (``mean_score``), i.e. macro averages over instances, not micro ones; the means agree up
    to the order of summation. Returns the scores keyed by post id, in the order of the records. Raises
    ``ValueError`` when the records are not the posts of the ground truth's test split, when a record's soft scores do
    not cover its document, or when a record has neither a predicted nor a rationale token (metrics.py would leave it
    out of token F1, and could not give it an AUPRC).
    """
    records = read_jsonl(explanations_jsonl)
    eraser._check_same_posts(records, Path(gt_dir) / "test.jsonl")
    documents = _documents(gt_dir)
    scores = {}
    for record in records:
        post_id = record["annotation_id"]
        if len(record["rationales"]) != 1:
            raise ValueError(f"{post_id}: an explanation record holds one rationale, got {len(record['rationales'])}")
        rationale = record["rationales"][0]
        length, truth = documents[post_id]
        soft = rationale["soft_rationale_predictions"]
        if len(soft) != length:
            raise ValueError(f"{post_id}: {len(soft)} soft scores for a document of {length} tokens")
        predicted = {t for span in rationale["hard_rationale_predictions"]
                     for t in range(span["start_token"], span["end_token"])}
        if not predicted and not truth:
            raise ValueError(f"{post_id}: no predicted token and no rationale token, which metrics.py cannot score")
        hits = len(predicted & truth)
        f1 = _f1(hits / len(predicted) if predicted else 0, hits / len(truth) if truth else 0)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No positive class found in y_true", category=UserWarning)
            precision, recall, _ = precision_recall_curve([int(i in truth) for i in range(length)], soft)
        scores[post_id] = {"token_f1": float(f1), "auprc": float(auc(recall, precision))}
    return scores


def per_post_faithfulness(explanations_jsonl: Path, drop_empty: bool = False) -> dict[str, dict[str, float]]:
    """Comprehensiveness and sufficiency of each explained post, as ``metrics.py`` computes them before it averages
    (``crossdata.faithfulness_drops``): the probability of the predicted class on the post minus that class's
    probability without the top 5 tokens, and on those tokens alone.

    ``explanations_jsonl`` holds a run's explanation records (``explanations_top5.jsonl``, or its ``.gz``). With
    ``drop_empty``, the posts whose comprehensiveness or sufficiency input was empty are left out
    (``empty_post_ids``). Returns the scores keyed by post id, in the order of the records; ``mean_score`` gives
    metrics.py's means. Raises ``FileNotFoundError`` or ``ValueError`` when ``drop_empty`` finds no such statistics.
    """
    path = Path(explanations_jsonl)
    empty = empty_post_ids(path) if drop_empty else set()
    return {record["annotation_id"]: faithfulness_drops(record)
            for record in read_jsonl(path) if record["annotation_id"] not in empty}


def empty_post_ids(explanations_jsonl: Path) -> set[str]:
    """The explained posts whose comprehensiveness or sufficiency input was empty: those that the
    ``explanation_stats`` of the ``eraser_scores.json`` beside ``explanations_jsonl`` list. Raises
    ``FileNotFoundError`` without that file and ``ValueError`` when it lists no ``empty_post_ids``."""
    scores_path = Path(explanations_jsonl).parent / eraser.SCORES_FILE
    stats = json.loads(scores_path.read_text(encoding="utf8")).get("explanation_stats")
    if not isinstance(stats, dict) or not isinstance(stats.get("empty_post_ids"), list):
        raise ValueError(f"{scores_path} lists no empty_post_ids in its explanation_stats")
    return set(stats["empty_post_ids"])


def per_post_predictions(predictions_jsonl: Path) -> dict[str, dict]:
    """``label`` (the class index) and ``probs`` of each post of a predictions file (``test_predictions.jsonl``,
    ``test_predictions_davidson.jsonl``, or their ``.gz``), keyed by post id in file order, for the classification
    metrics of ``paired_bootstrap``. Raises ``ValueError`` for a post listed twice."""
    predictions: dict[str, dict] = {}
    for line in read_jsonl(predictions_jsonl):
        if line["post_id"] in predictions:
            raise ValueError(f"{predictions_jsonl} lists post {line['post_id']} twice")
        predictions[line["post_id"]] = {"label": int(line["label"]), "probs": [float(p) for p in line["probs"]]}
    return predictions


def mean_score(per_post: Mapping[str, Mapping[str, float]], metric: str) -> float:
    """The mean of ``metric`` over the posts of ``per_post`` in its order (``np.average``), as ``metrics.py`` averages
    its per-post scores. Raises ``ValueError`` when there is no post."""
    if not per_post:
        raise ValueError("no post to average")
    return float(np.average([scores[metric] for scores in per_post.values()]))


def _common_posts(sides: Sequence[tuple[float, Sequence[Mapping]]]) -> list[str]:
    """The post ids that every seed of every side holds, sorted; ``ValueError`` unless they all hold the same."""
    first: set[str] | None = None
    for side, (_, by_seed) in enumerate(sides, 1):
        if not by_seed:
            raise ValueError(f"side {side} of the paired bootstrap has no seed")
        for seed, per_post in enumerate(by_seed, 1):
            posts = set(per_post)
            if first is None:
                first = posts
            elif posts != first:
                missing, extra = sorted(first - posts), sorted(posts - first)
                raise ValueError(f"the paired bootstrap needs the same posts on every side and seed: side {side}, seed "
                                 f"{seed} lacks {len(missing)} and adds {len(extra)} of the {len(first)} posts of side "
                                 f"1, seed 1 (e.g. {(missing + extra)[:5]})")
    if not first:
        raise ValueError("the paired bootstrap has no post to resample")
    return sorted(first)


def _resample_weights(n_posts: int, n: int, seed: int) -> np.ndarray:
    """``[n, n_posts]``: how often each post is drawn in each of ``n`` resamples of ``n_posts`` draws."""
    draws = np.random.default_rng(seed).integers(0, n_posts, size=(n, n_posts))
    flat = (np.arange(n)[:, None] * n_posts + draws).ravel()
    return np.bincount(flat, minlength=n * n_posts).reshape(n, n_posts).astype(np.float64)


def _classification(counts: np.ndarray, num_classes: int, metric: str) -> np.ndarray:
    """Accuracy or macro-F1 of each row of confusion ``counts`` ``[k, C * C]`` (row-major, true by predicted)."""
    matrix = counts.reshape(len(counts), num_classes, num_classes)
    hits = np.einsum("kii->ki", matrix)
    if metric == "acc":
        return hits.sum(axis=1) / matrix.sum(axis=(1, 2))
    denominator = matrix.sum(axis=2) + matrix.sum(axis=1)  # 2 TP + FN + FP, as sklearn's F1
    f1 = np.divide(2 * hits, denominator, out=np.zeros_like(hits), where=denominator > 0)
    return f1.mean(axis=1)


def _scores(per_post: Mapping[str, Mapping], ids: Sequence[str], metric: str, weights: np.ndarray) -> np.ndarray:
    """``metric`` of one run on each resample, a row of ``weights`` (``[k, len(ids)]``) giving how often each post of
    ``ids`` is drawn."""
    if metric in CLASSIFICATION_METRICS:
        probs = np.array([per_post[post]["probs"] for post in ids], dtype=np.float64)
        labels = np.array([per_post[post]["label"] for post in ids])
        num_classes = probs.shape[1]
        if labels.min() < 0 or labels.max() >= num_classes:
            raise ValueError(f"labels must be class indices below {num_classes}")
        cells = np.zeros((len(ids), num_classes * num_classes))
        cells[np.arange(len(ids)), labels * num_classes + probs.argmax(axis=1)] = 1.0
        return _classification(weights @ cells, num_classes, metric)
    values = np.array([per_post[post][metric] for post in ids], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{metric} is not finite for every post")
    return weights @ values / weights.sum(axis=1)


def _side_scores(by_seed: Sequence[Mapping[str, Mapping]], ids: Sequence[str], metric: str,
                 weights: np.ndarray) -> np.ndarray:
    """``metric`` of a side on each resample (a row of ``weights``): the mean over its seeds."""
    return np.mean([_scores(per_post, ids, metric, weights) for per_post in by_seed], axis=0)


def bootstrap_contrast(terms: Sequence[tuple[float, Sequence[Mapping[str, Mapping]]]], metric: str,
                       n: int = N_RESAMPLES, seed: int = SEED) -> dict[str, float]:
    """Paired bootstrap of the weighted sum Σ w · m(side) over ``terms`` ``(w, by_seed)``.

    ``by_seed`` lists the side's runs, one mapping per seed from post id to that post's values: the value of
    ``metric`` for a per-post metric (``token_f1``, ``auprc``, ``comprehensiveness``, ...), or ``label`` and ``probs``
    for a metric of ``CLASSIFICATION_METRICS`` (``per_post_predictions``). m(side) is the mean over its seeds of the
    metric of each run: the mean of the per-post values, or the metric of the predictions. Each of the ``n`` resamples
    draws the posts with replacement, the same draw for every side and seed, from a generator seeded with ``seed``.
    Returns ``diff``, the sum on the posts as they are, and ``lo`` and ``hi``, the percentiles of the sum over the
    resamples that bound a ``CONFIDENCE`` interval. Raises ``ValueError`` unless every seed of every side holds the
    same posts.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    ids = _common_posts(terms)
    resamples = _resample_weights(len(ids), n, seed)
    observed, boot = 0.0, np.zeros(n)
    for weight, by_seed in terms:
        observed = observed + weight * float(_side_scores(by_seed, ids, metric, np.ones((1, len(ids))))[0])
        boot = boot + weight * _side_scores(by_seed, ids, metric, resamples)
    tail = 100 * (1 - CONFIDENCE) / 2
    lo, hi = np.percentile(boot, [tail, 100 - tail])
    return {"diff": float(observed), "lo": float(lo), "hi": float(hi)}


def paired_bootstrap(a_by_seed: Sequence[Mapping[str, Mapping]], b_by_seed: Sequence[Mapping[str, Mapping]],
                     metric: str, n: int = N_RESAMPLES, seed: int = SEED) -> dict[str, float]:
    """Paired bootstrap of m(b) - m(a) over the test posts (``bootstrap_contrast`` with weights -1 and +1): each
    resample draws posts with replacement, the same draw for both sides, computes ``metric`` for each seed, averages
    the seeds of a side and takes b - a. ``a_by_seed`` and ``b_by_seed`` list one mapping per seed from post id to the
    post's values: the per-post metric (``per_post_plausibility``, ``per_post_faithfulness``), or ``label`` and
    ``probs`` for macro-F1 and accuracy (``per_post_predictions``). Returns ``diff``, ``lo`` and ``hi``. Raises
    ``ValueError`` unless both sides hold the same posts."""
    return bootstrap_contrast([(-1.0, a_by_seed), (1.0, b_by_seed)], metric, n, seed)


def _decision_intervals(results: Mapping[str, Mapping[str, float]]) -> tuple[Mapping[str, float], ...]:
    """The intervals of ``DECISION_METRICS`` in ``results``; ``ValueError`` unless each is finite."""
    intervals = tuple(results[metric] for metric in DECISION_METRICS)
    if not all(math.isfinite(result[key]) for result in intervals for key in ("diff", "lo", "hi")):
        raise ValueError("the decision rule needs a finite difference and interval for "
                         + ", ".join(DECISION_METRICS))
    return intervals


def _up(result: Mapping[str, float]) -> bool:
    """The difference is positive and its interval lies entirely above 0 (one that touches 0 does not)."""
    return result["diff"] > 0 and result["lo"] > 0


def _down(result: Mapping[str, float]) -> bool:
    """The difference is negative and its interval lies entirely below 0 (one that touches 0 does not)."""
    return result["diff"] < 0 and result["hi"] < 0


def verdict(results: Mapping[str, Mapping[str, float]]) -> str:
    """The label of spec section 4.4's decision (rulings R-P36 and R-P39) on the paired intervals of proposed - as_run
    (``paired_bootstrap``) of ``DECISION_METRICS``.

    A metric is up when its interval lies entirely above 0 and its difference is positive (section 4.4: it rises, and
    its interval does not hold 0), down when the interval lies entirely below 0 and the difference is negative; an
    interval that touches 0 is neither. Macro-F1 is non-inferior when the lower end of its interval is above
    -``MARGIN``.

    - ``IMPROVED``: token F1 up, AUPRC up and macro-F1 non-inferior. This is section 4.4's rule, and the only label
      it registers.
    - ``TRADE_OFF``: token F1 and AUPRC up, but macro-F1 not non-inferior (the lower end at or below -``MARGIN``) and
      surely lower: the upper end of its interval below 0, a significant loss.
    - ``WORSE``: token F1 and AUPRC both down; or macro-F1 surely worse than the margin (the upper end of its interval
      below -``MARGIN``) while token F1 and AUPRC are not both up.
    - ``INCONCLUSIVE``: everything else; among it, token F1 and AUPRC up with a macro-F1 interval that is not
      non-inferior but reaches 0 or above (R-P39: no loss is shown, so no trade-off either).

    The last three are descriptive: each says which part of the rule failed. Raises ``ValueError`` when an interval is
    not finite.
    """
    f1, token, auprc = _decision_intervals(results)
    if _up(token) and _up(auprc):
        if f1["lo"] > -MARGIN:
            return IMPROVED
        return TRADE_OFF if f1["hi"] < 0 else INCONCLUSIVE
    if (_down(token) and _down(auprc)) or f1["hi"] < -MARGIN:
        return WORSE
    return INCONCLUSIVE


def reason(results: Mapping[str, Mapping[str, float]]) -> str:
    """The registered outcome of ``verdict(results)`` in words: ``MET`` when section 4.4's rule holds (``IMPROVED``),
    else ``NOT_MET`` followed by the conditions of the rule that fail, in its order: token F1 up, AUPRC up, macro-F1
    non-inferior (e.g. ``không đạt §4.4 vì cận dưới CI của Macro F1 ≤ −0,01``). Raises ``ValueError`` when an interval
    is not finite."""
    f1, token, auprc = _decision_intervals(results)
    failed = [f"{name} không tăng với CI trên 0" for name, result in (("Token F1", token), ("AUPRC", auprc))
              if not _up(result)]
    if not f1["lo"] > -MARGIN:
        failed.append(f"cận dưới CI của Macro F1 ≤ {_MARGIN_TEXT}")
    return MET if not failed else f"{NOT_MET} vì {'; '.join(failed)}"
