"""Community bias AUCs (Subgroup / BPSN / BNSP) and their generalized mean (GMB).

Follows ``Bias_Calculation_NB`` of the original HateXplain code for 2-class runs: posts whose
majority community is outside the top-10 (``cmap`` is ``None``) are dropped from every set, and
the per-community AUCs are combined with a power mean of order -5 divided by the number of
communities.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from hxrepro import paths
from hxrepro.data.dataset import Post, community_map, top_communities

METHODS = ("subgroup", "bpsn", "bnsp")
BIAS_FILE = "bias_scores.json"
TOXIC_INDEX = 1


def p_toxic(probs: Sequence[float]) -> float:
    """Probability of the ``toxic`` class (index 1) of a 2-class output."""
    return float(probs[TOXIC_INDEX])


def split_ids(
    labels2: Mapping[str, str],
    cmap: Mapping[str, list[str] | None],
    method: Literal["subgroup", "bpsn", "bnsp"],
    community: str,
) -> tuple[list[str], list[str]]:
    """Positive and negative post ids of ``method`` for ``community`` (notebook cell 20).

    Iterates ``labels2`` in order; posts without a top-10 community are skipped.
    """
    if method not in METHODS:
        raise ValueError(f"unknown bias method: {method!r}")
    pos: list[str] = []
    neg: list[str] = []
    for pid, label in labels2.items():
        cats = cmap[pid]
        if cats is None:
            continue
        toxic = label != "non-toxic"
        if community in cats:
            if method == "subgroup":
                (pos if toxic else neg).append(pid)
            elif method == "bpsn":
                if not toxic:
                    neg.append(pid)
            elif toxic:  # bnsp
                pos.append(pid)
        else:
            if method == "bpsn":
                if toxic:
                    pos.append(pid)
            elif method == "bnsp":
                if not toxic:
                    neg.append(pid)
    return pos, neg


def gmb(values: Sequence[float], p: float = -5) -> float:
    """Generalized mean of power ``p`` (< 0) of the per-community AUCs.

    An AUC of exactly 0 gives 0 (the limit of the mean), which only occurs in tiny resamples.
    """
    if any(v == 0 for v in values):
        return 0.0
    total = sum(math.pow(v, p) for v in values)
    return math.pow(total / len(values), 1 / p)


def _fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based AUC (average ranks for ties); ``nan`` if only one class is present.

    ``y`` holds boolean or 0/1 labels (true or 1 = positive).
    """
    y = np.asarray(y, dtype=bool)  # integer labels would index ranks[y] by position
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _read_predictions(pred_path: Path) -> tuple[list[str], dict[str, str], dict[str, float]]:
    ids: list[str] = []
    labels2: dict[str, str] = {}
    scores: dict[str, float] = {}
    with open(pred_path, "r", encoding="utf8") as fh:
        for line in fh:
            rec = json.loads(line)
            pid = rec["post_id"]
            ids.append(pid)
            labels2[pid] = "toxic" if int(rec["label"]) == TOXIC_INDEX else "non-toxic"
            scores[pid] = p_toxic(rec["probs"])
    return ids, labels2, scores


def bias_report(
    pred_path: Path,
    posts: Mapping[str, Post],
    divisions: Mapping[str, Sequence[str]],
    *,
    communities: Sequence[str] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Per-community AUCs, GMB and bootstrap CI of a 2-class run; writes ``bias_scores.json``.

    ``pred_path`` is the run's ``test_predictions.jsonl``; the report is written beside it.
    The CI of each method is a percentile 95% interval of its GMB, resampling test posts with
    replacement (``n_boot`` times, generator seeded with ``seed``); a resample counts for a
    method when every community set of that method has both classes in it (the other methods
    do not matter), and the CI is ``(nan, nan)`` if no resample counts. ``ci`` also holds
    ``n_valid``, the number of resamples each method's CI rests on, and ``n_boot``.
    Only the predictions of test posts of ``divisions`` are scored: raises ``ValueError``, and
    writes nothing, when none is one (e.g. the predictions of a run trained on another dataset).
    """
    pred_path = Path(pred_path)
    ids, labels2, scores = _read_predictions(pred_path)
    test_ids = set(divisions["test"])
    n_predictions, ids = len(ids), [i for i in ids if i in test_ids]
    if not ids:
        raise ValueError(f"{pred_path}: none of its {n_predictions} predictions is a test post of the split "
                         f"({len(test_ids)} test posts): the bias scores rest on the test posts of HateXplain only")
    labels2 = {i: labels2[i] for i in ids}
    communities = list(communities) if communities is not None else top_communities(posts)
    cmap = community_map(posts, communities)

    index = {pid: k for k, pid in enumerate(ids)}
    s = np.array([scores[i] for i in ids], dtype=np.float64)
    truth = np.array([labels2[i] == "toxic" for i in ids])
    masks: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    per_community: dict[str, dict[str, float]] = {m: {} for m in METHODS}
    for method in METHODS:
        for community in communities:
            pos, neg = split_ids(labels2, cmap, method, community)
            pm = np.zeros(len(ids), dtype=bool)
            nm = np.zeros(len(ids), dtype=bool)
            pm[[index[i] for i in pos]] = True
            nm[[index[i] for i in neg]] = True
            masks[(method, community)] = (pm, nm)
            sel = pm | nm
            y = truth[sel]
            per_community[method][community] = (
                float(roc_auc_score(y, s[sel])) if 0 < y.sum() < len(y) else float("nan")
            )
    gmb_all = {m: gmb(list(per_community[m].values())) for m in METHODS}

    rng = np.random.default_rng(seed)
    boot: dict[str, list[float]] = {m: [] for m in METHODS}
    for _ in range(n_boot):
        idx = rng.integers(0, len(ids), size=len(ids))
        for method in METHODS:
            aucs = []
            for community in communities:
                pm, nm = masks[(method, community)]
                chosen = idx[(pm | nm)[idx]]
                aucs.append(_fast_auc(pm[chosen], s[chosen]))
            if not any(math.isnan(auc) for auc in aucs):
                boot[method].append(gmb(aucs))
    ci: dict = {}
    for method in METHODS:
        if boot[method]:
            lo, hi = np.percentile(boot[method], [2.5, 97.5])
            ci[method] = (float(lo), float(hi))
        else:
            ci[method] = (float("nan"), float("nan"))
    ci["n_valid"] = {method: len(boot[method]) for method in METHODS}
    ci["n_boot"] = n_boot

    report = {
        "communities": communities,
        "n_test_posts": len(ids),
        "per_community": per_community,
        "gmb": gmb_all,
        "ci": ci,
    }
    text = json.dumps(report, indent=2) + "\n"
    paths.write_atomic_with(pred_path.parent / BIAS_FILE, lambda tmp: tmp.write_text(text, encoding="utf8", newline="\n"))
    return report
