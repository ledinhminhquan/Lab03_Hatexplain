"""ERASER scoring of [Attn] explanations with the original, unmodified ``metrics.py``.

``write_ground_truth`` ports ``convert_to_eraser_format(method="union")`` of
``Explainability_Calculation_NB.ipynb`` (cell 11). ``run_metrics`` runs the vendored ERASER scorer
(``third_party/HateXplain/eraserbenchmark``, ``rationale_benchmark.metrics``) in a subprocess as the
notebook's cell 21 does, and ``summarize`` reads the five numbers of Table 6 from its output as cell
22 does. ``score_explanations`` writes a run's ``explanations_top5.jsonl`` and ``eraser_scores.json``.

The scorer opens its files with the platform's default encoding; it runs in UTF-8 mode
(``PYTHONUTF8=1``) because on Windows cp1252 cannot decode some UTF-8 documents. Its classification
report fails when the true and predicted classes do not cover all three classes (a model that never
predicts ``normal``); the scorer is launched through ``_LAUNCHER``, which pins ``labels`` of that call.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from hxrepro import paths
from hxrepro.data.align import AlignedPost

EXPLANATIONS_FILE = "explanations_top5.jsonl"
SCORES_FILE = "eraser_scores.json"
QUERY = "What is the class?"
SPLITS = ("train", "val", "test")

# Launcher for the unmodified ``metrics.py``. Its ``classification_report(..., target_names=labels)`` raises
# "Number of classes ... does not match size of target_names" when a collapsed model predicts no ``normal``
# post (``normal`` is not in the ground truth either). Pinning ``labels`` to ``range(len(target_names))``
# makes the call work in that case and returns the same report otherwise.
_LAUNCHER = """
import runpy
import sklearn.metrics as m

_report = m.classification_report


def classification_report(y_true, y_pred, *args, **kwargs):
    names = kwargs.get("target_names")
    if names is not None and kwargs.get("labels") is None:
        kwargs["labels"] = list(range(len(names)))
    return _report(y_true, y_pred, *args, **kwargs)


m.classification_report = classification_report
runpy.run_module("rationale_benchmark.metrics", run_name="__main__")
"""


def write_ground_truth(posts: Sequence[AlignedPost], out_dir: Path) -> None:
    """ERASER ground truth of the non-normal ``posts``: ``out_dir/docs/<post_id>`` and ``{train,val,test}.jsonl``.

    As ``convert_to_eraser_format(..., method="union", save_split=True)``: a post's evidence group is the
    runs of 1 in the union of its 3 masks, its document its tokens (words, or WordPiece ids with
    ``[CLS]``/``[SEP]``) joined by spaces, and its annotation a line of the file of ``post.split``. The
    files hold the same bytes as the original's when that one writes UTF-8 with ``\\n`` line ends.
    Documents are named by ``post_id``, so each token mode needs its own ``out_dir``.
    """
    out_dir = Path(out_dir)
    docs = out_dir / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    lines: dict[str, list[str]] = {split: [] for split in SPLITS}
    for post in posts:
        if post.label3 == "normal":
            continue
        tokens = [str(t) for t in post.tokens]
        union = [int(any(values)) for values in zip(*post.masks)]
        evidences = [
            {"docid": post.post_id, "end_sentence": -1, "end_token": end, "start_sentence": -1,
             "start_token": start, "text": " ".join(tokens[start:end])}
            for start, end in _runs(union)
        ]
        annotation = {"annotation_id": post.post_id, "classification": post.label3, "evidences": [evidences],
                      "query": QUERY, "query_type": None}
        (docs / post.post_id).write_bytes(" ".join(tokens).encode("utf8"))
        if post.split in lines:  # the original writes a post in no split as a document only
            lines[post.split].append(json.dumps(annotation) + "\n")
    for split, split_lines in lines.items():
        paths.write_atomic(out_dir / f"{split}.jsonl", "".join(split_lines).encode("utf8"))


def run_metrics(data_dir: Path, results_jsonl: Path, score_file: Path, strict: bool = True) -> dict:
    """Score ``results_jsonl`` against the test split of ``data_dir`` with the original ERASER ``metrics.py``.

    Runs ``python -m rationale_benchmark.metrics`` (via ``_LAUNCHER``) ``--split test [--strict] --data_dir ... --results ...
    --score_file ...`` with the vendored ``eraserbenchmark`` on ``PYTHONPATH`` and returns the score file
    it writes. Raises ``RuntimeError`` with the end of the scorer's stderr if it fails.
    """
    cmd = [sys.executable, "-c", _LAUNCHER, "--split", "test"]
    if strict:
        cmd.append("--strict")
    cmd += ["--data_dir", str(data_dir), "--results", str(results_jsonl), "--score_file", str(score_file)]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(paths.third_party_dir() / "eraserbenchmark"),
                                                      env.get("PYTHONPATH")]))
    env["PYTHONUTF8"] = "1"
    Path(score_file).parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf8", errors="replace")
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise RuntimeError(f"ERASER metrics.py exited with code {proc.returncode}:\n{tail}")
    return json.loads(Path(score_file).read_text(encoding="utf8"))


def summarize(score: dict) -> dict:
    """IOU F1, token F1, AUPRC, comprehensiveness and sufficiency from a ``metrics.py`` score file."""
    return {
        "iou_f1": score["iou_scores"][0]["macro"]["f1"],
        "token_f1": score["token_prf"]["instance_macro"]["f1"],
        "auprc": score["token_soft_metrics"]["auprc"],
        "comprehensiveness": score["classification_scores"]["comprehensiveness"],
        "sufficiency": score["classification_scores"]["sufficiency"],
    }


def score_explanations(records: Sequence[dict], stats: dict, gt_dir: Path, out_dir: Path) -> dict:
    """Write ``out_dir/explanations_top5.jsonl``, score it and write ``out_dir/eraser_scores.json``.

    ``records`` and ``stats`` come from ``explain.explanation_records``; ``gt_dir`` holds the ground
    truth of ``write_ground_truth``, whose test split must list exactly the posts of ``records``
    (``metrics.py`` fails on a missing post and silently counts an extra one). ``eraser_scores.json``
    holds the raw ``metrics.py`` output (strict mode, as in the notebook), a ``summary`` block
    (``summarize``) and the ``explanation_stats`` (``stats``). Both files are written atomically, and
    an older ``eraser_scores.json`` is removed first, so that it only ever sits beside the explanations
    it scores. Returns what ``eraser_scores.json`` holds.
    """
    gt_dir, out_dir = Path(gt_dir), Path(out_dir)
    _check_same_posts(records, gt_dir / "test.jsonl")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / SCORES_FILE).unlink(missing_ok=True)
    results = out_dir / EXPLANATIONS_FILE
    paths.write_atomic(results, "".join(json.dumps(r, allow_nan=False) + "\n" for r in records).encode("utf8"))
    with tempfile.TemporaryDirectory() as tmp:
        raw = run_metrics(gt_dir, results, Path(tmp) / "score.json")
    scores = {**raw, "summary": summarize(raw), "explanation_stats": dict(stats)}
    paths.write_atomic(out_dir / SCORES_FILE, (json.dumps(scores, indent=2) + "\n").encode("utf8"))
    return scores


def _runs(values: Sequence[int]) -> list[tuple[int, int]]:
    """``(start, end)`` of every run of non-zero ``values``, end exclusive (``find_ranges`` + ``get_evidence``)."""
    spans: list[tuple[int, int]] = []
    start = None
    for i, value in enumerate(values):
        if value and start is None:
            start = i
        elif not value and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(values)))
    return spans


def _check_same_posts(records: Sequence[dict], test_jsonl: Path) -> None:
    truth = {json.loads(line)["annotation_id"] for line in test_jsonl.read_text(encoding="utf8").splitlines() if line}
    predicted = {r["annotation_id"] for r in records}
    missing, extra = sorted(truth - predicted), sorted(predicted - truth)
    if missing or extra:
        raise ValueError(
            f"explanations do not match the ground-truth test split {test_jsonl}: {len(missing)} missing, "
            f"{len(extra)} extra (e.g. {(missing + extra)[:5]})"
        )
