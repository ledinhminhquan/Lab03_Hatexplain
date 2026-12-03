"""Error analysis of the finished runs (plan Task 10): per-class scores, confusions, community AUCs and post length.

``error_analysis(results_dirs, out_dir)`` reads the finished runs under ``results_dirs`` (one root or several, as the
``--runs`` of ``hx table``) as ``hxrepro.analysis_tables.collect`` reads them, each run filed under its planned group,
and writes into ``out_dir``:

- ``error_analysis.md`` (``ERROR_FILE``), in Vietnamese like the tables of ``hx table``;
- ``per_class.csv`` (``PER_CLASS_FILE``): every number of it, in long format (``COLUMNS``).

Per group, on each test split (``TEST_SETS``) it is scored on: HateXplain's for the groups trained on it, Davidson's for
every group with its cross-dataset evaluation (``hx crosseval``), the models trained on Davidson included:

1. precision, recall, F1 and support of each class (``per_class_scores``), and the confusion matrix, each a mean over
   the group's runs (its seeds);
2. the most frequent confusions (``confusion_pairs``), read off the mean matrix;
3. on HateXplain's test split, for a 2-class group: the AUC of each target community (Subgroup, BPSN, BNSP) with the
   number of toxic and of non-toxic test posts of the community, since a community of few posts of one kind has an
   unstable AUC;
4. on HateXplain's test split: accuracy and macro-F1 of the posts of at most ``SHORT`` words and of the longer ones,
   and for an explained 3-class run the plausibility and faithfulness of their toxic posts (for a word model a post
   of at most ``SHORT`` words loses every word with its top 5, so that its comprehensiveness input is empty; BERT
   explains WordPieces, which the words do not count, so its short posts may keep tokens).

Where the numbers come from: the confusion matrices the runs record (``result.json``'s ``test``,
``davidson_eval.json``), which give the per-class scores; the community AUCs of ``bias_scores.json``; the community
counts from HateXplain's ``dataset.json`` and official split (its decided test posts, as the runs score them); the post
length from the word cache (the ekphrasis words the BiRNN models see). A per-post file is used only once its aggregate
gives the run's summary (``analysis_tables``'s checks), and a recorded confusion matrix only when the run's predictions
give it, else ``ValueError``; a run whose evaluation records no confusion matrix gets a note that names it. A run kept
without its per-post files (``results/r1``) still gives everything but the post-length section; a missing dataset or
cache leaves out what needs it, with a note. Nothing of a post's text is written or printed: only post counts.

As ``hx table`` keeps its tables, the files in ``out_dir`` are kept row by row (``analysis_tables.lost_rows``): unless
``--force``, a build is refused, and nothing is written, when a row of the ``per_class.csv`` there that holds a value
(its key: every column before ``value``) would be missing from the new one, lack its value, or rest on fewer runs; and
at once, before the analysis, when that file cannot be read, or holds a key in more than one row. A new
``per_class.csv`` that holds a key in more than one row is a fault of this code, not of a file in ``out_dir``: it is
refused whatever ``--force`` is, and nothing is written (``analysis_tables.check_one_row_per_key``).

``per_class.csv`` columns: ``section`` (``per_class``, ``confusion``, ``community``, ``length``); the group of the row,
``variant``, ``arm``, ``att_lambda``, ``num_classes`` and ``trained_on`` (``analysis_tables.GROUP_COLUMNS``; empty on a
community count, which belongs to no group); ``test_set`` (``TEST_SETS``); ``part``, what the row is about: the class
scored (``per_class``), the true class of a row of the matrix (``confusion``), the community (``community``) or the
length (``length``: ``LENGTHS``); ``metric``: ``precision``, ``recall``, ``f1``, ``support`` (``per_class``), the
predicted class (``confusion``), ``subgroup``, ``bpsn``, ``bnsp`` or the counts ``n_toxic`` and ``n_non_toxic``
(``community``), ``LENGTH_METRICS`` (``length``); ``value``, the mean over the group's runs (a count, for a count);
``std``, the sample standard deviation over them (ddof=1); ``n``, the runs the value rests on.

Usage: ``python scripts/error_analysis.py [--runs runs] [--out results] [--force]``.
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from hxrepro import analysis_tables, paths, report
from hxrepro.analysis_tables import DASH, NOT_RUN, Group, Run
from hxrepro.cli import tolerant_console
from hxrepro.data import align, dataset
from hxrepro.data.batching import LABELS
from hxrepro.evaluate import bias, crossdata, explain

ERROR_FILE = "error_analysis.md"
PER_CLASS_FILE = "per_class.csv"
COLUMNS = ("section", "variant", "arm", "att_lambda", "num_classes", "trained_on", "test_set", "part", "metric",
           "value", "std", "n")
#: The test splits a group is scored on: its own (HateXplain's) and Davidson's (``hx crosseval``).
TEST_SETS = {"hatexplain": "HateXplain-test", "davidson": "Davidson-test"}
SCORES = ("precision", "recall", "f1", "support")
#: A word model's post of at most SHORT words loses every word with its top 5 (``explain.TOPK``).
SHORT = explain.TOPK
LENGTHS = (f"<={SHORT}", f">{SHORT}")
LENGTH_METRICS = ("n_posts", "acc", "macro_f1", "n_toxic", "token_f1", "auprc", "comprehensiveness", "sufficiency")
N_PAIRS = 3  # confusions named per group
METHOD_NAMES = {"subgroup": "Subgroup", "bpsn": "BPSN", "bnsp": "BNSP"}


# --- scores of a confusion matrix ------------------------------------------------------------------

def per_class_scores(confusion: np.ndarray) -> dict[str, np.ndarray]:
    """Precision, recall, F1 and support of each class of ``confusion`` (rows: the true class, columns: the predicted
    one), as ``sklearn.metrics.precision_recall_fscore_support`` gives them with ``zero_division=0``: a ratio whose
    denominator is 0 is 0, and F1 = 2 TP / (2 TP + FP + FN). Their mean F1 is ``performance``'s macro-F1."""
    matrix = np.asarray(confusion, dtype=np.float64)
    hits = np.diag(matrix)
    predicted, actual = matrix.sum(axis=0), matrix.sum(axis=1)

    def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)

    return {"precision": ratio(hits, predicted), "recall": ratio(hits, actual),
            "f1": ratio(2 * hits, predicted + actual), "support": actual}


def confusion_pairs(confusion: np.ndarray, names: Sequence[str]) -> list[tuple[str, str, float, float]]:
    """The off-diagonal cells of ``confusion`` (true class by predicted class, e.g. a mean over seeds), the most
    frequent first, a tie in the order of the classes: ``(true class, predicted class, posts, share of the true
    class)``."""
    matrix = np.asarray(confusion, dtype=np.float64)
    actual = matrix.sum(axis=1)
    cells = [(names[i], names[j], float(matrix[i, j]), float(matrix[i, j] / actual[i]) if actual[i] else 0.0)
             for i in range(len(names)) for j in range(len(names)) if i != j]
    return sorted(cells, key=lambda cell: -cell[2])


def _matrix_of(lines: Sequence[tuple[int, Sequence[float]]], num_classes: int) -> np.ndarray:
    """The confusion matrix of per-post ``(label, probs)``: the predicted class is the argmax of the probabilities."""
    labels = np.array([label for label, _ in lines], dtype=np.int64)
    predicted = np.array([np.argmax(probs) for _, probs in lines], dtype=np.int64)
    return np.bincount(labels * num_classes + predicted, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def _scores(lines: Sequence[tuple[int, Sequence[float]]], num_classes: int) -> dict[str, float]:
    """Accuracy and macro-F1 of per-post ``(label, probs)``, with the definitions of ``performance``."""
    matrix = _matrix_of(lines, num_classes)
    return {"acc": float(np.trace(matrix) / matrix.sum()), "macro_f1": float(per_class_scores(matrix)["f1"].mean())}


# --- what the runs record --------------------------------------------------------------------------

def _recorded_confusion(ctx: analysis_tables._Context, run: Run,
                        test_set: str) -> tuple[np.ndarray | None, Path | None]:
    """The confusion matrix that ``run`` records on ``test_set``, checked against the run's per-post predictions when
    it has them (raises ``ValueError`` when they do not give it), and the file it is recorded in: ``(None, file)`` when
    that file records no matrix, ``(None, None)`` when the run has no evaluation on ``test_set``."""
    num_classes = run.cfg.num_classes
    if test_set == "hatexplain":
        recorded, source = run.result["test"].get("confusion"), run.path / report.RESULT_FILE
        per_post = analysis_tables._per_post(ctx, run, "predictions")  # checked against result.json
        lines = None if per_post is None else [(p["label"], p["probs"]) for p in per_post.values()]
    else:
        scores = run.json(crossdata.CROSS_FILE)
        if scores is None:
            return None, None
        block = scores.get("three_class" if num_classes == 3 else "binary")
        recorded = ((block or {}).get("performance") or {}).get("confusion")
        source = run.path / crossdata.CROSS_FILE
        lines = None
        if analysis_tables._davidson_metrics(ctx, run, "all") is not None:  # checked against davidson_eval.json
            lines = [(int(line["label"]), line["probs"]) for line in analysis_tables._davidson_lines(run)]
    if recorded is None:
        return None, source
    matrix = np.asarray(recorded, dtype=np.int64)
    if matrix.shape != (num_classes, num_classes):
        raise ValueError(f"{source} records a confusion matrix of shape {matrix.shape} for a {num_classes}-class run")
    if lines is not None:
        ours = _matrix_of(lines, num_classes)
        if not np.array_equal(ours, matrix):
            raise ValueError(f"{source} records the confusion matrix {matrix.tolist()}, but the per-post predictions "
                             f"beside it give {ours.tolist()}: the files of the run do not belong together; evaluate "
                             "the run again")
    return matrix, source


class _BiasScores(NamedTuple):
    """A run's ``bias_scores.json`` (``scores``) and where it is (``path``)."""

    path: Path
    scores: dict


def _bias_records(runs: Sequence[Run]) -> list[_BiasScores]:
    """The ``bias_scores.json`` of each of ``runs`` that has one; ``ValueError`` for one without per-community AUCs."""
    records = []
    for run in runs:
        scores = run.json(bias.BIAS_FILE)
        if scores is None:
            continue
        if not isinstance(scores.get("per_community"), dict) or not isinstance(scores.get("communities"), list):
            raise ValueError(f"{run.path / bias.BIAS_FILE} holds no per_community AUCs: score the run's bias again "
                             "(hx bias)")
        records.append(_BiasScores(run.path / bias.BIAS_FILE, scores))
    return records


# --- rows and cells --------------------------------------------------------------------------------

def _number(value: object) -> float | None:
    """``value`` as a float, None when it is missing or not finite (numpy's numbers included)."""
    return float(value) if isinstance(value, (int, float, np.number)) and math.isfinite(value) else None


def _row(section: str, group: Group | None, test_set: str, part: str, metric: str,
         values: Sequence[float | None]) -> dict:
    """A row of ``per_class.csv``: the mean, std and count of ``values`` over the runs (a missing value left out)."""
    mean, std, n = analysis_tables._stats([_number(v) for v in values])
    names = dict(zip(analysis_tables.GROUP_COLUMNS, (None,) * 5)) if group is None else {
        "variant": group.variant, "arm": group.arm or None, "att_lambda": group.att_lambda,
        "num_classes": group.num_classes, "trained_on": group.dataset}
    return {"section": section, **names, "test_set": test_set, "part": part, "metric": metric, "value": mean,
            "std": std, "n": n}


def _count_row(test_set: str, part: str, metric: str, count: int) -> dict:
    return {**_row("community", None, test_set, part, metric, [count]), "std": math.nan, "n": None}


def _cell(values: Sequence[float | None], runs: int) -> str:
    """``mean ± std`` over the ``runs`` of a group (``analysis_tables._cell``), ``–`` where no run has the value."""
    found = [_number(v) for v in values]
    return analysis_tables._cell(found, runs) if any(v is not None for v in found) else DASH


def _posts(value: float) -> str:
    """A mean number of posts, as the confusion cells show it."""
    return f"{value:.1f}"


def _count_cell(values: Sequence[float | None]) -> str:
    """A count that every run of a group shares (the posts of a length), ``–`` where no run has it."""
    found = [v for v in values if v is not None]
    return f"{np.mean(found):g}" if found else DASH


def _frame(rows: Sequence[dict]) -> pd.DataFrame:
    """``rows`` as ``per_class.csv`` holds them: its number columns typed as ``analysis_tables.NUMBER_COLUMNS`` types
    them, the types that ``kept_per_class`` reads them back with."""
    types = {column: kind for column, kind in analysis_tables.NUMBER_COLUMNS.items() if column in COLUMNS}
    return pd.DataFrame(list(rows), columns=list(COLUMNS)).astype(types)


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return [*analysis_tables._header(header), *(analysis_tables._row(row) for row in rows)]


# --- the analysis ----------------------------------------------------------------------------------

class _Analysis:
    """The sections of the analysis of the runs of ``ctx``, in the order of the tables (``analysis_tables``)."""

    def __init__(self, ctx: analysis_tables._Context):
        self.ctx = ctx
        self.groups = [group for group in analysis_tables._davidson_groups(ctx) if ctx.runs.get(group)]
        self.notes: list[str] = []
        self.rows: list[dict] = []

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def matrices(self, test_set: str) -> dict[Group, list[np.ndarray]]:
        """Per group scored on ``test_set``, the confusion matrix of each of its runs that records one; a run whose
        evaluation records none gets a note that names it."""
        found = {}
        for group in self.groups:
            if test_set == "hatexplain" and group.dataset != "hatexplain":
                continue  # a model trained on Davidson is never scored on HateXplain (spec section 2)
            matrices = []
            for run in self.ctx.runs[group]:
                matrix, source = _recorded_confusion(self.ctx, run, test_set)
                if matrix is not None:
                    matrices.append(matrix)
                elif source is not None:
                    self.note(f"`{run.cfg.run_id}` không ghi ma trận nhầm lẫn trên {TEST_SETS[test_set]} "
                              f"(`{source.name}` ở {run.path}): lượt này không có trong P/R/F1 từng lớp, các cặp nhầm "
                              f"và ma trận nhầm lẫn của {TEST_SETS[test_set]}.")
            if matrices:
                found[group] = matrices
        return found

    def per_class(self, test_set: str, matrices: Mapping[Group, list[np.ndarray]], level: str = "###") -> list[str]:
        """The per-class scores of each group of ``matrices``, a table per number of classes under a heading of
        ``level``; their rows go to ``per_class.csv``."""
        lines = []
        for num_classes in (3, 2):
            groups = [group for group in matrices if group.num_classes == num_classes]
            if not groups:
                continue
            names = LABELS[num_classes]
            header = ["Nhóm", "seed", *(f"{score} {name}" for name in names for score in ("P", "R", "F1")),
                      f"Số bài ({'/'.join(names)})"]
            table = []
            for group in groups:
                scores = [per_class_scores(matrix) for matrix in matrices[group]]
                cells = []
                for i, name in enumerate(names):
                    for score in SCORES:
                        values = [s[score][i] for s in scores]
                        self.rows.append(_row("per_class", group, test_set, name, score, values))
                        if score != "support":
                            cells.append(_cell(values, len(scores)))
                support = "/".join(f"{np.mean([s['support'][i] for s in scores]):g}" for i in range(len(names)))
                table.append([group.label, str(len(scores)), *cells, support])
            lines += ["", f"{level} {num_classes} lớp", "", *_table(header, table)]
        return lines

    def pairs(self, matrices: Mapping[Group, list[np.ndarray]]) -> list[str]:
        header = ["Nhóm", "Lớp", "seed", *(f"Thứ {k}" for k in range(1, N_PAIRS + 1))]
        table = []
        for group, found in matrices.items():
            pairs = confusion_pairs(np.mean(found, axis=0), LABELS[group.num_classes])[:N_PAIRS]
            cells = [f"{true} → {predicted}: {_posts(count)} ({100 * share:.1f}%)"
                     for true, predicted, count, share in pairs]
            table.append([group.label, str(group.num_classes), str(len(found)),
                          *cells, *[DASH] * (N_PAIRS - len(cells))])
        return _table(header, table)

    def confusions(self, test_set: str, matrices: Mapping[Group, list[np.ndarray]], level: str = "###") -> list[str]:
        """The mean confusion matrix of each group of ``matrices``, as ``per_class``."""
        lines = []
        for num_classes in (3, 2):
            groups = [group for group in matrices if group.num_classes == num_classes]
            if not groups:
                continue
            names = LABELS[num_classes]
            header = ["Nhóm", "seed", *(f"{true} → {predicted}" for true in names for predicted in names)]
            table = []
            for group in groups:
                found = matrices[group]
                cells = []
                for i, true in enumerate(names):
                    for j, predicted in enumerate(names):
                        values = [matrix[i, j] for matrix in found]
                        self.rows.append(_row("confusion", group, test_set, true, predicted, values))
                        cells.append(_posts(float(np.mean(values))))
                table.append([group.label, str(len(found)), *cells])
            lines += ["", f"{level} {num_classes} lớp", "", *_table(header, table)]
        return lines

    def community(self) -> list[str]:
        groups = [group for group in self.groups if group.num_classes == 2 and group.dataset == "hatexplain"]
        records = {group: found for group in groups if (found := _bias_records(self.ctx.runs[group]))}
        if not records:
            return [f"{NOT_RUN}: không lượt 2 lớp nào có `{bias.BIAS_FILE}`."]
        communities = None
        for found in records.values():
            for record in found:
                if communities is None:
                    communities = list(record.scores["communities"])
                elif list(record.scores["communities"]) != communities:
                    raise ValueError(f"{record.path} scores the communities {record.scores['communities']}, another "
                                     f"run {communities}: score every run's bias with the same communities")
        counts = self.community_counts(communities, records)
        lines = ["AUC từ `bias_scores.json` của từng lượt (trung bình ± std qua seed). Subgroup: bài toxic so với bài "
                 "non-toxic của cộng đồng; BPSN: bài non-toxic của cộng đồng so với bài toxic không thuộc cộng đồng; "
                 "BNSP: bài toxic của cộng đồng so với bài non-toxic không thuộc cộng đồng (chỉ các bài có cộng đồng "
                 "trong top 10). AUC của một cộng đồng có ít bài một loại thì kém ổn định."]
        if counts is not None:
            fewest = min(communities, key=lambda c: (min(counts[c]), communities.index(c)))
            lines += ["", "Số bài test theo cộng đồng (nhãn 2 lớp theo đa số, như các lượt chấm). Cộng đồng có ít bài "
                          f"của một loại nhất là {fewest}: {counts[fewest][0]} bài toxic, {counts[fewest][1]} bài "
                          "non-toxic.", "",
                      *_table(["Số bài test", *communities],
                              [["toxic", *(str(counts[c][0]) for c in communities)],
                               ["non-toxic", *(str(counts[c][1]) for c in communities)]])]
            for c in communities:
                self.rows += [_count_row("hatexplain", c, "n_toxic", counts[c][0]),
                              _count_row("hatexplain", c, "n_non_toxic", counts[c][1])]
        for method in bias.METHODS:
            table = []
            for group, found in records.items():
                cells = []
                for c in communities:
                    values = [_number(record.scores["per_community"].get(method, {}).get(c)) for record in found]
                    self.rows.append(_row("community", group, "hatexplain", c, method, values))
                    cells.append(_cell(values, len(found)))
                table.append([group.label, str(len(found)), *cells])
            lines += ["", f"### {METHOD_NAMES[method]}", "", *_table(["Nhóm", "seed", *communities], table)]
        return lines

    def community_counts(self, communities: Sequence[str],
                         records: Mapping[Group, list[_BiasScores]]) -> dict[str, tuple[int, int]] | None:
        """``(toxic, non-toxic)`` test posts of each community: HateXplain's decided test posts, with their 2-class
        majority label, whose majority targets name the community. Each 2-class run whose predictions are there must
        score exactly these posts with these labels, else ``ValueError``. None, with a note, without the dataset."""
        try:
            posts, divisions = dataset.load_posts(), dataset.load_divisions()
        except FileNotFoundError as err:
            self.note(f"Không có số bài theo cộng đồng: {err}")
            return None
        test = [pid for pid in divisions["test"] if pid in posts
                and dataset.majority_label(posts[pid].labels, 3) != "undecided"]
        labels = {pid: dataset.majority_label(posts[pid].labels, 2) for pid in test}
        for group in records:
            for run in self.ctx.runs[group]:
                per_post = analysis_tables._per_post(self.ctx, run, "predictions")
                if per_post is not None and {pid: LABELS[2][p["label"]] for pid, p in per_post.items()} != labels:
                    raise ValueError(f"{run.path} scores other test posts or labels than the decided test posts of "
                                     f"{paths.data_dir() / 'hatexplain'}: the run and the dataset do not belong "
                                     "together")
        cmap = dataset.community_map(posts, communities)
        return {c: (sum(labels[pid] == "toxic" and c in (cmap[pid] or ()) for pid in test),
                    sum(labels[pid] != "toxic" and c in (cmap[pid] or ()) for pid in test)) for c in communities}

    def length(self) -> list[str]:
        try:
            lengths = {post.post_id: len(post.tokens) for post in align.load_cache("word").values()
                       if post.split == "test"}
        except FileNotFoundError as err:
            self.note(f"Không có phần độ dài bài: {err}")
            return ["Không tính được: không có cache từ (`aligned_word.jsonl.gz`, `hx data`) để đếm từ của bài."]
        header = ["Nhóm", "Lớp", "seed", "Độ dài", "Số bài", "Acc", "Macro F1", "Bài toxic được giải thích",
                  "Token F1", "AUPRC", "Comp.", "Suff. ↓"]
        table, without, modes = [], 0, set()
        for group in self.groups:
            if group.dataset != "hatexplain":
                continue
            per_run = [self.length_scores(run, lengths) for run in self.ctx.runs[group]]
            without += sum(scores is None for scores in per_run)
            per_run = [scores for scores in per_run if scores is not None]
            if not per_run:
                continue
            modes.add(group.token_mode)
            for bucket in LENGTHS:
                values = {metric: [scores[bucket].get(metric) for scores in per_run] for metric in LENGTH_METRICS}
                self.rows += [_row("length", group, "hatexplain", bucket, metric, found)
                              for metric, found in values.items() if any(v is not None for v in found)]
                counts = [_count_cell(values[name]) for name in ("n_posts", "n_toxic")]
                table.append([group.label, str(group.num_classes), str(len(per_run)), bucket, counts[0],
                              _cell(values["acc"], len(per_run)), _cell(values["macro_f1"], len(per_run)), counts[1],
                              *(_cell(values[name], len(per_run)) for name in
                                ("token_f1", "auprc", "comprehensiveness", "sufficiency"))])
        if without:
            self.note(f"{without} lượt không có `test_predictions.jsonl` (hoặc bản `.gz`) nên không có trong phần "
                      "độ dài bài.")
        if not table:
            return ["Không tính được: không lượt nào có `test_predictions.jsonl` (hoặc bản `.gz`), tệp dự đoán theo "
                    "bài mà phần này cần."]
        short = []  # what a post of at most SHORT words keeps without its top 5: a word model explains words
        if "word" in modes:
            short.append(f"Với mô hình từ (BiRNN), bài ≤ {SHORT} từ mất hết từ khi bỏ top 5, nên đầu vào "
                         "comprehensiveness của nó rỗng.")
        if "bert" in modes:
            short.append(f"BERT giải thích theo WordPiece, còn nhóm độ dài đếm từ: một bài ≤ {SHORT} từ có thể có hơn "
                         f"{SHORT} WordPiece, nên vẫn còn token khi bỏ top 5.")
        return [" ".join(["Độ dài bài = số từ của bài trong cache từ (từ ekphrasis mà các mô hình BiRNN thấy), cùng "
                          "một cách đếm cho mọi nhóm.", *short,
                          "Acc và macro-F1 tính trên mọi bài test của nhóm độ dài; Token F1, AUPRC, Comp. và Suff. "
                          "trên các bài toxic được giải thích (lượt 3 lớp có `explanations_top5.jsonl`)."]),
                "", *_table(header, table)]

    def length_scores(self, run: Run, lengths: Mapping[str, int]) -> dict[str, dict[str, float]] | None:
        """``LENGTH_METRICS`` of ``run`` per length, None without its per-post predictions."""
        predictions = analysis_tables._per_post(self.ctx, run, "predictions")
        if predictions is None:
            return None
        explained = self.explained(run)
        unknown = sorted({*predictions, *(pid for per_post, _ in explained for pid in per_post)} - set(lengths))
        if unknown:
            raise ValueError(f"{run.path}: {len(unknown)} of its test posts are not in the word cache's test split "
                             f"(e.g. {unknown[:3]}): the run and the cache do not belong together")
        out = {}
        for bucket in LENGTHS:
            short = bucket == LENGTHS[0]
            ids = [pid for pid in predictions if (lengths[pid] <= SHORT) == short]
            scores: dict[str, float] = {"n_posts": len(ids)}
            if ids:
                scores.update(_scores([(predictions[pid]["label"], predictions[pid]["probs"]) for pid in ids],
                                      run.cfg.num_classes))
            for per_post, metrics in explained:
                toxic = [pid for pid in per_post if (lengths[pid] <= SHORT) == short]
                if toxic:
                    scores["n_toxic"] = len(toxic)
                    scores.update({metric: float(np.mean([per_post[pid][metric] for pid in toxic]))
                                   for metric in metrics})
            out[bucket] = scores
        return out

    def explained(self, run: Run) -> list[tuple[dict, tuple[str, ...]]]:
        """The per-post plausibility and faithfulness of an explained 3-class run (``analysis_tables``'s checked
        data), each with the metrics it gives; empty for another run."""
        if run.cfg.num_classes != 3 or run.group.dataset != "hatexplain":
            return []
        found = []
        mode = run.group.token_mode
        cache = paths.cache_dir() / f"aligned_{mode}.jsonl.gz"
        if cache.is_file():
            plausibility = analysis_tables._per_post(self.ctx, run, "plausibility")
            if plausibility is not None:
                found.append((plausibility, ("token_f1", "auprc")))
        else:
            self.note(f"Không có Token F1 và AUPRC theo độ dài: thiếu {cache} (`hx data`) để dựng ground truth ERASER.")
        faithfulness = analysis_tables._per_post(self.ctx, run, "faithfulness")
        if faithfulness is not None:
            found.append((faithfulness, crossdata.FAITHFULNESS))
        return found

    def build(self) -> tuple[str, pd.DataFrame]:
        lines = [
            "# Phân tích lỗi",
            "",
            "Mỗi nhóm là một cấu hình đã đăng ký với mọi seed của nó, như trong các bảng của `hx table`. Mỗi số là "
            "trung bình qua các lượt (seed) của nhóm, kèm std mẫu (ddof=1) khi nhóm có hơn một lượt; cột `seed` là số "
            "lượt có số đó. Ma trận nhầm lẫn: hàng là nhãn thật, cột là nhãn đoán (argmax của xác suất), mỗi ô là số "
            "bài trung bình qua seed. Nguồn: ma trận nhầm lẫn mà mỗi lượt ghi (`result.json`, `davidson_eval.json`), "
            "đối chiếu với tệp dự đoán theo bài khi lượt có tệp đó; AUC theo cộng đồng của `bias_scores.json`; số bài "
            "theo cộng đồng từ `dataset.json` và split chính thức; độ dài bài từ cache từ. Tệp này chỉ ghi số đếm, "
            "không ghi nội dung bài nào.",
            "",
            f"## 1. P/R/F1 từng lớp ({TEST_SETS['hatexplain']})",
        ]
        hatexplain = self.matrices("hatexplain")
        if hatexplain:
            lines += self.per_class("hatexplain", hatexplain)
            lines += ["", f"## 2. Các cặp nhầm nhiều nhất ({TEST_SETS['hatexplain']})", "",
                      "Ba ô ngoài đường chéo lớn nhất của ma trận nhầm lẫn trung bình: nhãn thật → nhãn đoán, số bài, "
                      "và tỉ lệ trên số bài của nhãn thật.", "", *self.pairs(hatexplain),
                      "", f"## 3. Ma trận nhầm lẫn ({TEST_SETS['hatexplain']}, trung bình qua seed)",
                      *self.confusions("hatexplain", hatexplain)]
        else:
            lines += ["", f"{NOT_RUN}: không lượt nào ghi ma trận nhầm lẫn trên {TEST_SETS['hatexplain']}.",
                      "", f"## 2. Các cặp nhầm nhiều nhất ({TEST_SETS['hatexplain']})", "", NOT_RUN,
                      "", f"## 3. Ma trận nhầm lẫn ({TEST_SETS['hatexplain']}, trung bình qua seed)", "", NOT_RUN]
        davidson = self.matrices("davidson")
        lines += ["", f"## 4. {TEST_SETS['davidson']}", "",
                  "Đánh giá chéo (`davidson_eval.json`): mô hình 3 lớp chấm 3 lớp, mô hình 2 lớp chấm nhị phân; mốc "
                  "trong miền là mô hình huấn luyện trên Davidson. **not directly equivalent**: hai dataset khác nhau "
                  "về định nghĩa nhãn, nền tảng, thời gian và cách lấy mẫu."]
        if davidson:
            lines += ["", "### P/R/F1 từng lớp", *self.per_class("davidson", davidson, "####"),
                      "", "### Các cặp nhầm nhiều nhất", "", *self.pairs(davidson),
                      "", "### Ma trận nhầm lẫn (trung bình qua seed)",
                      *self.confusions("davidson", davidson, "####")]
        else:
            lines += ["", f"{NOT_RUN}: không lượt nào có `{crossdata.CROSS_FILE}`."]
        lines += ["", f"## 5. AUC theo cộng đồng ({TEST_SETS['hatexplain']}, mô hình 2 lớp)", "", *self.community()]
        lines += ["", f"## 6. Theo độ dài bài ({TEST_SETS['hatexplain']}: ≤ {SHORT} từ so với dài hơn)", "",
                  *self.length()]
        if self.notes:
            lines += ["", "## Ghi chú", "", *(f"- {note}" for note in self.notes)]
        frame = _frame(self.rows)
        analysis_tables.check_one_row_per_key(frame, COLUMNS, PER_CLASS_FILE, "scripts/error_analysis.py")
        return "\n".join(lines) + "\n", frame


def kept_per_class(out_dir: Path) -> pd.DataFrame | None:
    """The ``PER_CLASS_FILE`` in ``out_dir`` as ``error_analysis`` wrote it (``analysis_tables.read_kept``), whose rows
    a rebuild must not lose; None without the file (a first build). Raises ``ValueError`` naming the file when it is
    there but cannot be read so, or holds a key in more than one row."""
    try:
        return analysis_tables.read_kept(Path(out_dir) / PER_CLASS_FILE, COLUMNS, "scripts/error_analysis.py")
    except ValueError as err:
        raise ValueError(f"{err}; nothing written (pass --force to replace it)") from err


def error_analysis(results_dirs: Path | Sequence[Path], out_dir: Path, *, force: bool = False) -> Path:
    """Write ``ERROR_FILE`` and ``PER_CLASS_FILE`` of the runs under ``results_dirs`` (one root or several) into
    ``out_dir`` (module docstring), atomically and with LF line ends; returns the path of ``ERROR_FILE``. Unless
    ``force``, the ``PER_CLASS_FILE`` already in ``out_dir`` (``kept_per_class``) is kept row by row, as ``hx table``
    keeps its tables (``analysis_tables.lost_rows``): no row of it that holds a value may be missing from the new one,
    without its value, or on fewer runs. Raises ``ValueError``, writing nothing, when it would be, when that file cannot
    be read or holds a key in more than one row (at once, before the analysis), when the new table holds a key in more
    than one row (a fault of this code, whatever ``force`` is: ``analysis_tables.check_one_row_per_key``), when a root
    is not an existing directory (``report.check_roots``, first: every such root named), when two directories hold one
    run, when a run's files do not belong together (a per-post file that does not give its summary, a recorded
    confusion matrix that its predictions do not give, test posts that are not the dataset's or the cache's), or when
    the 2-class runs score different communities."""
    roots = analysis_tables._roots(results_dirs)
    report.check_roots(roots)  # a mistyped --runs path, before anything is read
    out_dir = Path(out_dir)
    # before the analysis: a file it cannot read, or that holds a key in two rows, is refused at once
    kept = None if force else kept_per_class(out_dir)
    runs = analysis_tables.collect(roots)
    with tempfile.TemporaryDirectory() as tmp:  # build() refuses a table with a key in two rows, whatever force is
        markdown, frame = _Analysis(analysis_tables._Context(roots, runs, Path(tmp))).build()
    lost = [] if kept is None else analysis_tables.lost_rows(kept, frame, COLUMNS, path=out_dir / PER_CLASS_FILE)
    if lost:  # as hx table keeps its tables: the tables in --out are committed
        raise ValueError(f"built from the runs in {', '.join(map(str, roots))}, {PER_CLASS_FILE} would lose part of "
                         f"what {out_dir / PER_CLASS_FILE} records: "
                         f"{analysis_tables.describe_losses({PER_CLASS_FILE: lost})}; nothing written. Name every "
                         "directory that holds their runs in --runs, with their per-post files and the data "
                         f"directory's dataset and caches, or pass --force to write {ERROR_FILE} and {PER_CLASS_FILE} "
                         "anyway")
    out_dir.mkdir(parents=True, exist_ok=True)
    md, csv = out_dir / ERROR_FILE, out_dir / PER_CLASS_FILE
    paths.write_atomic(md, markdown.encode("utf8"))
    paths.write_atomic_with(csv, lambda tmp: frame.to_csv(tmp, index=False, lineterminator="\n"))
    return md


def main(argv: Sequence[str] | None = None) -> int:
    tolerant_console()  # as hx: analysis_tables.collect names a skipped run's group with λ and Vietnamese
    parser = argparse.ArgumentParser(description="Write error_analysis.md and per_class.csv: the per-class scores, "
                                                 "confusions, community AUCs and post-length scores of the runs.")
    parser.add_argument("--runs", nargs="+", type=Path, default=[paths.runs_dir()],
                        help="directories that hold the runs, or that are a run (as hx table --runs; default runs/)")
    parser.add_argument("--out", type=Path, default=paths.results_dir(), help="output folder (default results/)")
    parser.add_argument("--force", action="store_true",
                        help="write even when the new per_class.csv would lose part of what the one in --out records: "
                             "a row, its value, or runs")
    args = parser.parse_args(argv)
    try:
        md = error_analysis(args.runs, args.out, force=args.force)
    except (ValueError, FileNotFoundError) as err:
        print(f"error_analysis.py: error: {err}", file=sys.stderr)
        return 1
    print(f"wrote {md} and {md.with_name(PER_CLASS_FILE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
