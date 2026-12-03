"""The phase-2 analysis: attention statistics, the floor of the cross-entropy attention loss, and the Option 2, ablation
and Davidson tables that ``hx table`` writes beside Table 5.

The data directory is made up in a temporary folder (HateXplain word and BERT caches of words ``w<k>`` or ids, a
Davidson word cache whose tweets hold ``rt`` and ``<url>`` now and then), and so are the run directories: what training,
``hx explain``, ``hx bias`` and ``hx crosseval`` write, with numbers computed from made-up per-post predictions and
attention by the library's own functions. Only the floor test trains (a tiny BiRNN-Attn on the made-up cache).
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import entropy

from hxrepro import analysis_tables, cli, paths, report, selection, train
from hxrepro.config import TrainConfig, load_config
from hxrepro.data import align, davidson, glove
from hxrepro.data.align import AlignedPost
from hxrepro.data.batching import LABELS
from hxrepro.data.gt_attention import gt_attention
from hxrepro.evaluate import attention_stats, crossdata, eraser, explain, paired
from hxrepro.evaluate.performance import performance

SPLITS = ("train", "val", "test")
N_PER_SPLIT = 30
CONFIGS = paths.REPO_ROOT / "configs"
SEEDS = (42, 43, 44)
EPOCHS = 5
LOSS = (3.0, 2.95, 2.9, 2.88, 2.87)  # the train_loss_att of every made-up run, epoch by epoch
COMMUNITIES = ("African", "Islam", "Jewish")  # the target communities of a made-up run's bias scores


def _tables(markdown):
    """Every Markdown table in ``markdown``, as a list of rows ``{header: cell}``."""
    tables, block = [], []
    for line in [*markdown.splitlines(), ""]:
        if line.startswith("|"):
            block.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        elif block:
            header, _separator, *rows = block
            assert all(len(row) == len(header) for row in rows), header
            tables.append([dict(zip(header, row)) for row in rows])
            block = []
    return tables


def _section(markdown, title):
    """The text of ``markdown`` from the heading line that holds ``title`` to the next heading of its level or above."""
    lines = markdown.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("#") and title in line)
    level = len(lines[start]) - len(lines[start].lstrip("#"))
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].startswith("#") and len(lines[i]) - len(lines[i].lstrip("#")) <= level), len(lines))
    return "\n".join(lines[start:end])


# --- made-up data ----------------------------------------------------------------------------------

def _hatexplain_posts(kind, rng, prefix=None, n_per_split=N_PER_SPLIT):
    """``n_per_split`` posts of every split, the three labels in turn, 2 to 12 words ``w<k>`` (``word``) or ids within
    [CLS] ... [SEP] (``bert``); a toxic post has a rationale of 1 to 3 positions, from 3 annotators (every 4th: 2).
    Their ids are ``<prefix><i>``, by default ``<kind><i>``."""
    posts = []
    for i in range(3 * n_per_split):
        label3 = LABELS[3][i % 3]
        length = int(rng.integers(2, 13))
        rationale = [] if label3 == "normal" else sorted({int(k) for k in rng.integers(0, length, rng.integers(1, 4))})
        n_rationales = 0 if label3 == "normal" else (2 if i % 4 == 1 else 3)
        mask = tuple(int(j in rationale) for j in range(length))
        masks = [mask if r < n_rationales else (0,) * length for r in range(3)]
        if kind == "word":
            tokens = tuple(f"w{k}" for k in rng.integers(0, 15, length))
        else:
            tokens = (101, *(int(k) for k in rng.integers(103, 200, length)), 102)
            masks = [(0, *m, 0) for m in masks]
        posts.append(AlignedPost(f"{prefix or kind}{i}", SPLITS[i // n_per_split], label3, davidson.LABEL2[label3],
                                 tokens, tuple(masks), n_rationales))
    return posts


def _davidson_posts(rng, n_per_split=N_PER_SPLIT):
    """``n_per_split`` Davidson word-cache tweets of every split, the three labels in turn; every 3rd holds ``rt``,
    every 5th ``<url>``."""
    posts = []
    for i in range(3 * n_per_split):
        label3 = LABELS[3][i % 3]
        words = [f"w{k}" for k in rng.integers(0, 15, int(rng.integers(2, 10)))]
        if i % 3 == 0:
            words = ["rt", "<user>", *words]
        if i % 5 == 0:
            words.append("<url>")
        posts.append(AlignedPost(f"davidson_{i}", SPLITS[i // n_per_split], label3, davidson.LABEL2[label3],
                                 tuple(words), ((0,) * len(words),) * 3, 0))
    return posts


class MadeUp:
    """The made-up data directory, and the run directories built on it (``run``). With ``shared_ids`` a post has one
    id in the word and the BERT caches, as HateXplain's posts have (``scripts/error_analysis.py`` counts the words of
    a BERT run's test posts in the word cache); else each cache names its posts after its kind. Each split holds
    ``n_per_split`` posts and tweets."""

    def __init__(self, tmp_path, shared_ids=False, n_per_split=N_PER_SPLIT):
        self.tmp = tmp_path
        rng = np.random.default_rng(0)
        paths.cache_dir().mkdir(parents=True)
        self.sha = {}
        for kind in align.MODES:
            self.sha[kind] = align.write_cache(paths.cache_dir() / f"aligned_{kind}.jsonl.gz",
                                               _hatexplain_posts(kind, rng, "post" if shared_ids else None,
                                                                 n_per_split))
            report = {"mode": kind, "data_sha256": {"dataset.json": "d" * 64, "post_id_divisions.json": "p" * 64},
                      "cache_sha256": self.sha[kind], **({"tokenizer": "google-bert/bert-base-uncased"}
                                                          if kind == "bert" else {})}
            (paths.cache_dir() / f"aligned_{kind}.report.json").write_text(json.dumps(report), encoding="utf8")
        tweets = _davidson_posts(rng, n_per_split)
        self.davidson_sha = align.write_cache(davidson.cache_path("word"), tweets)
        report = {"mode": "word", "source_sha256": davidson.SHA256, "divisions_sha256": "v" * 64,
                  "cache_sha256": self.davidson_sha}
        davidson._report_path("word").write_text(json.dumps(report), encoding="utf8")
        self.tweets = [post for post in tweets if post.split == "test"]
        self.no_rt_url = {p.post_id for p in self.tweets if "rt" not in p.tokens and "<url>" not in p.tokens}
        self.near = [self.tweets[1].post_id, self.tweets[4].post_id]
        self.gt = {}

    def test_posts(self, kind):
        return [post for post in align.load_cache(kind).values() if post.split == "test"]

    def gt_dir(self, kind):
        if kind not in self.gt:
            self.gt[kind] = self.tmp / f"gt_{kind}"
            eraser.write_ground_truth(self.test_posts(kind), self.gt[kind])
        return self.gt[kind]

    def run(self, root, cfg, *, focus=0.2, accuracy=0.6, val=0.6, prediction_seed=None, davidson=True,
            normal=True, explain=True, gmb=(0.7, 0.6, 0.65), loss=LOSS):
        """A finished run of ``cfg`` in ``root/<run_id>``: its attention puts ``focus`` of its mass on the human
        rationale, its predictions are right about ``accuracy`` of the time (drawn from ``prediction_seed``, by default
        the run's seed, so that two arms of one seed can share them) and its kept epoch has val macro-F1 ``val``. Its
        files are a function of the data and of these arguments: a run made once in this module (``_RUNS``) is copied,
        so that a test can change its copy."""
        settings = [self.sha, self.davidson_sha, asdict(cfg), focus, accuracy, val, prediction_seed, davidson, normal,
                    explain, list(gmb), list(loss)]
        key = json.dumps(settings, sort_keys=True)
        if key not in _RUNS:
            _RUNS[key] = self._make(_RUNS["folder"] / str(len(_RUNS)) / cfg.run_id, cfg, focus, accuracy, val,
                                    prediction_seed, davidson, normal, explain, gmb, loss)
        # each file copied by writing its bytes: a file that Windows copies is slow to read the first time
        return Path(shutil.copytree(_RUNS[key], Path(root) / cfg.run_id,
                                    copy_function=lambda source, target: Path(target).write_bytes(
                                        Path(source).read_bytes())))

    def _make(self, run, cfg, focus, accuracy, val, prediction_seed, davidson, normal, explain, gmb, loss):
        """The run of ``run`` (module docstring), written into the folder ``run``."""
        run.mkdir(parents=True)
        rng = np.random.default_rng([cfg.seed, int(1000 * focus), int(100 * accuracy)])
        prediction_rng = np.random.default_rng([prediction_seed or cfg.seed, int(100 * accuracy)])
        if cfg.dataset == "davidson":
            test = [(post.post_id, post.label3, post.label2) for post in self.tweets]
        else:
            kind = "bert" if cfg.model == "bert" else "word"
            test = [(post.post_id, post.label3, post.label2) for post in self.test_posts(kind)]
        labels, probs = self._predictions(test, cfg.num_classes, accuracy, prediction_rng)
        _write_jsonl(run / train.PREDICTIONS_FILE, [{"post_id": pid, "label": label, "probs": row.tolist()}
                                                    for (pid, _, _), label, row in zip(test, labels, probs)])
        scores = performance(labels, probs, cfg.num_classes)
        epochs = [{"epoch": e, "train_loss": 1.0, "train_loss_cls": 1.0, "train_loss_att": loss[e - 1],
                   "val": {"macro_f1": val if e == 2 else val - 0.05}} for e in range(1, EPOCHS + 1)]
        kind = "bert" if cfg.model == "bert" else "word"
        data = {"cache_sha256": self.sha[kind]} if cfg.dataset == "hatexplain" else {}
        result = {"run_id": cfg.run_id, "config": asdict(cfg), "env": {"torch": torch.__version__}, "data": data,
                  "epochs": epochs, "best_epoch": 2, "test": {**scores, "confusion": scores["confusion"].tolist()}}
        (run / train.RESULT_FILE).write_text(json.dumps(result), encoding="utf8")
        if cfg.dataset == "hatexplain" and cfg.num_classes == 3 and explain:
            self._explanations(run, cfg, dict(zip([t[0] for t in test], probs)), focus, rng, normal)
        if cfg.dataset == "hatexplain" and cfg.num_classes == 2:  # each community's AUCs give the GMB
            methods = ("subgroup", "bpsn", "bnsp")
            bias = {"communities": list(COMMUNITIES), "gmb": dict(zip(methods, gmb)),
                    "per_community": {method: dict.fromkeys(COMMUNITIES, value) for method, value in zip(methods, gmb)}}
            (run / "bias_scores.json").write_text(json.dumps(bias), encoding="utf8")
        if davidson:
            self._crosseval(run, cfg, accuracy, prediction_rng)
        return run

    @staticmethod
    def _predictions(test, num_classes, accuracy, rng):
        names = LABELS[num_classes]
        labels = [names.index(label3 if num_classes == 3 else label2) for _, label3, label2 in test]
        probs = rng.dirichlet(np.ones(num_classes), size=len(labels))
        right = np.flatnonzero(rng.uniform(size=len(labels)) < accuracy)
        probs[right, np.array(labels)[right]] += 1.0  # the true class wins on these posts
        return labels, probs / probs.sum(axis=1, keepdims=True)

    def _explanations(self, run, cfg, probs_of, focus, rng, normal):
        bert = cfg.model == "bert"
        kind = "bert" if bert else "word"
        posts = self.test_posts(kind)
        records, empty = [], []
        for post in [p for p in posts if p.label3 != "normal"]:
            union = np.array([any(values) for values in zip(*post.masks)], dtype=float)
            soft, heads = self._attention(len(post.tokens), union, focus, rng, bert)
            if len(post.tokens) <= explain.TOPK:
                empty.append(post.post_id)
            top = explain.topk_indices(soft)
            probs = probs_of[post.post_id]
            spans = [{"end_token": j + 1, "start_token": j} for j in top]
            record = {"annotation_id": post.post_id, "classification": LABELS[3][int(np.argmax(probs))],
                      "classification_scores": dict(zip(LABELS[3], probs.tolist())),
                      "rationales": [{"docid": post.post_id, "hard_rationale_predictions": spans,
                                      "soft_rationale_predictions": soft, "truth": LABELS[3].index(post.label3)}],
                      **{f"{name}_classification_scores": dict(zip(LABELS[3], rng.dirichlet(np.ones(3)).tolist()))
                         for name in ("sufficiency", "comprehensiveness")}}
            if heads is not None:
                record["attention_heads"] = heads
            records.append(record)
        _write_jsonl(run / eraser.EXPLANATIONS_FILE, records)
        if normal:
            lines = []
            for post in [p for p in posts if p.label3 == "normal"]:
                soft, heads = self._attention(len(post.tokens), np.zeros(len(post.tokens)), 0.0, rng, bert)
                line = {"post_id": post.post_id, "label": LABELS[3].index("normal"),
                        "scores": [explain._significant(v) for v in soft]}
                if heads is not None:
                    line["attention_heads"] = heads
                lines.append(line)
            _write_jsonl(run / explain.NORMAL_ATTENTION_FILE, lines)
        plausibility = paired.per_post_plausibility(run / eraser.EXPLANATIONS_FILE, self.gt_dir(kind))
        faithfulness = paired.per_post_faithfulness(run / eraser.EXPLANATIONS_FILE)
        summary = {"iou_f1": 0.2 + 0.01 * rng.uniform(),
                   **{m: paired.mean_score(plausibility, m) for m in ("token_f1", "auprc")},
                   **{m: paired.mean_score(faithfulness, m) for m in ("comprehensiveness", "sufficiency")}}
        stats = {"n_posts": len(records), "n_empty_contrast": len(empty), "empty_post_ids": empty, "n_nan_guarded": 0,
                 "nan_guarded_post_ids": []}
        (run / eraser.SCORES_FILE).write_text(json.dumps({"summary": summary, "explanation_stats": stats}),
                                              encoding="utf8")

    @staticmethod
    def _attention(n, union, focus, rng, bert):
        """Attention over ``n`` positions with ``focus`` of its mass on the positions of ``union``; for BERT 12 heads
        (6 significant digits) whose mean it is."""
        base = np.full(n, 1.0 / n)
        if union.sum():
            base = (1 - focus) * base + focus * union / union.sum()
        if not bert:
            soft = base * np.exp(0.2 * rng.normal(size=n))
            return (soft / soft.sum()).tolist(), None
        heads = base * np.exp(0.5 * rng.normal(size=(12, n)))
        heads = heads / heads.sum(axis=1, keepdims=True)
        return heads.mean(axis=0).tolist(), [[explain._significant(v) for v in head] for head in heads]

    def _crosseval(self, run, cfg, accuracy, rng):
        test = [(post.post_id, post.label3, post.label2) for post in self.tweets]
        labels, probs = self._predictions(test, cfg.num_classes, accuracy, rng)
        lines = []
        for (pid, label3, _), label, row in zip(test, labels, probs):
            line = {"post_id": pid, "label": label, "probs": row.tolist()}
            if cfg.num_classes == 3 and label3 != "normal":
                line.update(comprehensiveness_drop=float(rng.normal(0.1, 0.1)),
                            sufficiency_drop=float(rng.normal(0.1, 0.1)),
                            empty_contrast=pid in self.near, nan_guarded=pid in self.near)
            lines.append(line)
        _write_jsonl(run / crossdata.CROSS_PREDICTIONS, lines)
        scores = {"run_id": cfg.run_id, "trained_on": cfg.dataset, "note": crossdata.NOTE, "n_test": len(lines)}
        if cfg.num_classes == 3:
            three = performance(labels, probs, 3)
            scores["three_class"] = {"performance": {**three, "confusion": three["confusion"].tolist()},
                                     "per_class": crossdata._per_class(labels, probs)}
            binary_labels, binary_probs = crossdata._merged_binary(labels, probs)
            toxic = [line for line in lines if "comprehensiveness_drop" in line]
            kept = [line for line in toxic if not line["empty_contrast"]]
            scores["faithfulness"] = {
                **{name: float(np.average([line[f"{name}_drop"] for line in toxic]))
                   for name in crossdata.FAITHFULNESS},
                "n_posts": len(toxic), "n_empty_contrast": len(toxic) - len(kept),
                "n_nan_guarded": len(toxic) - len(kept),
                "without_empty": {name: float(np.average([line[f"{name}_drop"] for line in kept]))
                                  for name in crossdata.FAITHFULNESS}}
        else:
            binary_labels, binary_probs = labels, probs
        binary = performance(binary_labels, binary_probs, 2)
        scores["binary"] = {"performance": {**binary, "confusion": binary["confusion"].tolist()}}
        if cfg.model != "bert":
            scores["oov_rate"] = 0.05
        (run / crossdata.CROSS_FILE).write_text(json.dumps(scores), encoding="utf8")


def _write_jsonl(path, lines):
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf8")


#: The runs that ``MadeUp.run`` has made in this module, by their data and arguments (``folder``: where they lie).
_RUNS = {}


@pytest.fixture(scope="module", autouse=True)
def _made_runs(tmp_path_factory):
    """The module's folder of the runs made once (``_RUNS``)."""
    _RUNS["folder"] = tmp_path_factory.mktemp("made_up_runs")
    yield
    _RUNS.clear()


@pytest.fixture
def made_up(tmp_path, monkeypatch):
    """The made-up data directory (``MadeUp``); the registered Davidson subsets are those of its Davidson cache."""
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path / "data"))
    data = MadeUp(tmp_path)
    _register_subsets(monkeypatch, data)
    return data


def _register_subsets(monkeypatch, data):
    """The registered Davidson subsets are those of the Davidson cache of ``data`` (``MadeUp``), and the committed ids
    of the subset without RT/URL are its ids."""
    near, no_rt_url = data.tmp / "near.json", data.tmp / "no_rt_url.json"
    near.write_text(json.dumps({"n": len(data.near), "ids": data.near}), encoding="utf8")
    no_rt_url.write_text(json.dumps({"n": len(data.no_rt_url), "ids": sorted(data.no_rt_url)}), encoding="utf8")
    monkeypatch.setattr(analysis_tables, "NEAR_DUPLICATES_FILE", near)
    monkeypatch.setattr(analysis_tables, "NO_RT_URL_FILE", no_rt_url)
    monkeypatch.setattr(analysis_tables, "N_NEAR_DUPLICATES", len(data.near))
    monkeypatch.setattr(analysis_tables, "N_DAVIDSON_TEST", len(data.tweets))
    monkeypatch.setattr(analysis_tables, "N_NO_RT_URL", len(data.no_rt_url))


def _arm(variant, arm, lam=100.0, nc=3, seed=42):
    return selection._arm_config(arm, lam, nc, seed, variant=variant)


def _ablation(variant, nc=3, seed=42):
    return load_config(CONFIGS / f"{variant}.yaml", train_att=False, att_lambda=0.0, num_classes=nc, seed=seed)


def _baseline(variant, nc=3, seed=42, **settings):
    return load_config(CONFIGS / f"{variant}.yaml", num_classes=nc, seed=seed, **settings)


def _main_runs(made_up, root, variant="birnn_hatexplain", proposed_focus=0.6, as_run_focus=0.0, proposed_accuracy=0.6,
               classes=(3, 2)):
    """as_run and proposed at lambda 100, every seed, 3 and 2 classes; the two arms of a seed share their
    predictions unless proposed's accuracy differs."""
    for seed in SEEDS:
        for nc in classes:
            made_up.run(root, _arm(variant, "as_run", nc=nc, seed=seed), focus=as_run_focus)
            made_up.run(root, _arm(variant, "proposed", nc=nc, seed=seed), focus=proposed_focus,
                        accuracy=proposed_accuracy, prediction_seed=seed if proposed_accuracy == 0.6 else seed + 100)


def _csv(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


# --- attention statistics --------------------------------------------------------------------------

def _expected_statistics(made_up, cfg, run):
    """The toxic-post statistics of ``run`` computed here from the records and the ground truth itself."""
    kind = "bert" if cfg.model == "bert" else "word"
    posts = {post.post_id: post for post in made_up.test_posts(kind)}
    rows = []
    for record in paired.read_jsonl(run / eraser.EXPLANATIONS_FILE):
        post = posts[record["annotation_id"]]
        a = np.array(record["rationales"][0]["soft_rationale_predictions"])
        g = gt_attention(post.masks, post.label3, cfg.mode, tau=cfg.tau)
        union = np.array([any(values) for values in zip(*post.masks)])
        rows.append({"entropy_attention": entropy(a), "entropy_gt": entropy(g), "kl_gt_attention": entropy(g, a),
                     "mass_on_rationale": a[union].sum() / a.sum(), "max_gt": g.max()})
    return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}


@pytest.mark.parametrize("arm", ["as_run", "proposed"])
def test_attention_statistics_of_the_toxic_test_posts(made_up, tmp_path, arm):
    cfg = _arm("birnn_hatexplain", arm)
    run = made_up.run(tmp_path / "runs", cfg, focus=0.5)
    stats = attention_stats.attention_stats(run)
    expected = _expected_statistics(made_up, cfg, run)  # the run's own ground truth: tau 1 or 0.2
    assert stats["n_posts"] == len([p for p in made_up.test_posts("word") if p.label3 != "normal"])
    for name, value in expected.items():
        assert stats[name] == pytest.approx(value, rel=1e-9, abs=1e-12), name
    assert stats["supervised_heads"] is None and stats["supervised_heads_mean"] is None  # BiRNN: one attention
    normal = [line for line in paired.read_jsonl(run / explain.NORMAL_ATTENTION_FILE)]
    want = {"entropy_attention": np.mean([entropy(line["scores"]) for line in normal]),
            "entropy_uniform": np.mean([np.log(len(line["scores"])) for line in normal]),
            "kl_uniform_attention": np.mean([entropy(np.ones(len(line["scores"])), line["scores"]) for line in normal])}
    assert stats["normal"]["n_posts"] == len(normal)
    for name, value in want.items():
        assert stats["normal"][name] == pytest.approx(value, rel=1e-9), name


def test_a_sharper_ground_truth_and_a_focused_attention_show_in_the_statistics(made_up, tmp_path):
    loose = attention_stats.attention_stats(made_up.run(tmp_path / "a", _arm("birnn_hatexplain", "as_run"), focus=0.0))
    sharp = attention_stats.attention_stats(made_up.run(tmp_path / "b", _arm("birnn_hatexplain", "b2_only"), focus=0.9))
    assert sharp["entropy_gt"] < loose["entropy_gt"] and sharp["max_gt"] > loose["max_gt"]  # tau 0.2 against 1
    assert sharp["mass_on_rationale"] > loose["mass_on_rationale"]
    assert sharp["entropy_attention"] < loose["entropy_attention"]


def test_bert_statistics_cover_the_head_mean_each_supervised_head_and_their_mean(made_up, tmp_path):
    cfg = _arm("bert_hatexplain", "proposed")
    run = made_up.run(tmp_path / "runs", cfg, focus=0.5)
    stats = attention_stats.attention_stats(run)
    expected = _expected_statistics(made_up, cfg, run)  # the explanation: the mean of the 12 heads
    for name, value in expected.items():
        assert stats[name] == pytest.approx(value, rel=1e-9), name
    records = paired.read_jsonl(run / eraser.EXPLANATIONS_FILE)
    posts = {post.post_id: post for post in made_up.test_posts("bert")}
    assert len(stats["supervised_heads"]) == cfg.num_supervised_heads == 6  # the heads the loss supervises
    for h, head_stats in enumerate(stats["supervised_heads"]):
        kl = [entropy(gt_attention(posts[r["annotation_id"]].masks, "offensive", "faithful", tau=0.2),
                      r["attention_heads"][h]) for r in records]
        assert head_stats["kl_gt_attention"] == pytest.approx(np.mean(kl), rel=1e-9), h
    for name in attention_stats.HEAD_STATISTICS:
        assert stats["supervised_heads_mean"][name] == pytest.approx(
            np.mean([head[name] for head in stats["supervised_heads"]]), rel=1e-12), name
    assert len(stats["normal"]["supervised_heads"]) == 6 and stats["normal"]["supervised_heads_mean"]


def test_attention_statistics_without_the_normal_posts_and_against_another_cache(made_up, tmp_path):
    cfg = _arm("birnn_hatexplain", "as_run")
    run = made_up.run(tmp_path / "runs", cfg, normal=False)  # explained before attention_normal.jsonl existed
    assert attention_stats.attention_stats(run)["normal"] is None
    result = json.loads((run / train.RESULT_FILE).read_text(encoding="utf8"))
    result["data"]["cache_sha256"] = "0" * 64
    (run / train.RESULT_FILE).write_text(json.dumps(result), encoding="utf8")
    with pytest.raises(ValueError, match="cache_sha256"):  # its ground truth would not be the one it trained with
        attention_stats.attention_stats(run)


def test_attention_statistics_refuse_an_explanation_of_another_length(made_up, tmp_path):
    run = made_up.run(tmp_path / "runs", _arm("birnn_hatexplain", "as_run"))
    records = paired.read_jsonl(run / eraser.EXPLANATIONS_FILE)
    records[0]["rationales"][0]["soft_rationale_predictions"].append(0.0)
    _write_jsonl(run / eraser.EXPLANATIONS_FILE, records)
    with pytest.raises(ValueError, match=records[0]["annotation_id"]):
        attention_stats.attention_stats(run)


# --- the floor of the cross-entropy attention loss ----------------------------------------------------

def _vectors(words):
    """GloVe stand-in: a random vector for ``unk`` and every word but those ending in 9 (so ``unk`` joins the
    vocabulary, as with GloVe)."""
    rng = np.random.default_rng(0)
    return {word: rng.normal(size=300).astype(np.float32) for word in [*sorted(words), "unk"] if not word.endswith("9")}


@pytest.mark.parametrize("tau", [1.0, 0.2])
def test_the_floor_is_the_loss_of_the_ground_truth_itself_batch_by_batch_as_training_averages(made_up, tmp_path,
                                                                                         monkeypatch, tau):
    monkeypatch.setattr(glove, "cached_subset", _vectors)
    # the test scores' CIs (1,000 bootstrap resamples, most of the run's time) are not what this test reads: 20
    monkeypatch.setattr("hxrepro.evaluate.performance.CI_RESAMPLES", 20)
    cfg = TrainConfig(variant="birnn_hatexplain", model="birnn_attn", learning_rate=1e-3, batch_size=5, epochs=2,
                      hidden_size=8, train_att=True, att_lambda=100.0, att_loss="ce", tau=tau, max_length=8,
                      device="cpu")  # posts of up to 12 words: some are cut at 8, where the ground truth sums below 1
    floors, batches = [], []
    real_total_loss = train.total_loss

    def total_loss(out, batch, cfg_, class_weights):  # what each training batch's ce attention loss cannot go below
        g, mask = batch["att_vals"].double(), batch["mask"]
        per_post = []
        for i in range(len(g)):
            row = g[i][mask[i]]
            s = row.sum()
            per_post.append(float(-(row[row > 0] * row[row > 0].log()).sum() + s * s.log()))
        batches.append(float(np.mean(per_post)))
        return real_total_loss(out, batch, cfg_, class_weights)

    monkeypatch.setattr(train, "total_loss", total_loss)
    result = train.run(cfg, tmp_path / "run")
    per_epoch = len(batches) // cfg.epochs
    floors = [float(np.mean(batches[e * per_epoch:(e + 1) * per_epoch])) for e in range(cfg.epochs)]
    assert attention_stats.loss_floor(tmp_path / "run") == pytest.approx(floors, abs=1e-9)
    for epoch, floor in zip(result["epochs"], floors):
        assert epoch["train_loss_att"] >= floor - 1e-6  # the cross entropy is the floor plus KL(g || a) >= 0


def test_the_floor_needs_a_cross_entropy_attention_loss(made_up, tmp_path):
    run = made_up.run(tmp_path / "runs", _arm("birnn_hatexplain", "as_run"))
    with pytest.raises(ValueError, match="ce"):  # the original's loss cannot reach H(g): loss - H(g) is no KL there
        attention_stats.loss_floor(run)


def test_the_floor_of_bert_counts_every_supervised_head(made_up, tmp_path):
    cfg = _arm("bert_hatexplain", "proposed")
    run = made_up.run(tmp_path / "runs", cfg)
    six = attention_stats.loss_floor(run)
    result = json.loads((run / train.RESULT_FILE).read_text(encoding="utf8"))
    result["config"]["num_supervised_heads"] = 2
    (run / train.RESULT_FILE).write_text(json.dumps(result), encoding="utf8")
    two = attention_stats.loss_floor(run)
    assert six == pytest.approx([3 * floor for floor in two]) and min(two) > 0  # faithful mode sums the heads


# --- the tables ------------------------------------------------------------------------------------

def _build(*roots):
    return analysis_tables.build([*roots])


def test_every_table_says_not_run_without_runs(made_up, tmp_path):
    tables = _build(tmp_path / "nothing")
    assert set(tables) == {"option2", "ablation", "davidson"}
    for name, table in tables.items():
        assert analysis_tables.NOT_RUN in table.markdown, name
        assert list(table.frame.columns) == list(analysis_tables.CSV_COLUMNS)
    option2 = tables["option2"].markdown
    for family in ("BiRNN-HateXplain", "BERT-HateXplain"):
        section = _section(option2, family)
        for title in ("So sánh chính", "2×2", "Độ nhạy λ", "Chọn λ*", "Khối có điều kiện", "Thống kê attention",
                      "Loss attention"):
            assert analysis_tables.NOT_RUN in _section(section, title), (family, title)
    assert "not directly equivalent" in tables["davidson"].markdown


def test_option2_main_comparison_rows_columns_and_decision(made_up, tmp_path):
    runs = tmp_path / "runs"
    _main_runs(made_up, runs)
    table = _build(runs)["option2"]
    main = _section(_section(table.markdown, "BiRNN-HateXplain"), "So sánh chính")
    rows = {row["Độ đo"]: row for row in _tables(main)[0]}
    assert list(rows) == [metric.header for metric in analysis_tables.COMPARISON_METRICS]
    assert set(next(iter(rows.values()))) == {"Độ đo", "Lớp", "as_run", "proposed", "Δ", "CI 95% của Δ", "Loại CI"}
    token = rows["Token F1"]
    assert token["Loại CI"] == "ghép cặp" and token["Δ"].startswith("+")
    lo, hi = (float(x) for x in token["CI 95% của Δ"].strip("[]").split(", "))
    assert 0 < lo < hi
    assert rows["Macro F1"]["CI 95% của Δ"] == "[+0.000, +0.000]"  # the arms of a seed share their predictions
    assert rows["AUROC"]["Loại CI"] == "Welch qua seed" and rows["GMB-Sub"]["Lớp"] == "2"
    assert rows["Comp. (bỏ bài rỗng)"]["Loại CI"] == "ghép cặp"
    # the label, the registered outcome next to it, and the three intervals
    assert "Kết luận §4.4: **cải thiện**, đạt §4.4 (Macro F1 +0.000 [+0.000, +0.000], Token F1 +" in main
    frame = table.frame
    main_rows = frame[(frame.section == "main") & (frame.variant == "birnn_hatexplain")]
    verdict = main_rows[main_rows.metric == "verdict"]
    assert list(verdict.verdict) == ["cải thiện"] and list(verdict.contrast) == ["proposed-as_run"]
    assert list(verdict.reason) == ["đạt §4.4"]
    assert main_rows.reason.notna().sum() == 1  # only a decision row has a reason
    token_row = main_rows[(main_rows.metric == "token_f1") & (main_rows.contrast == "proposed-as_run")].iloc[0]
    assert token_row.ci == "paired_bootstrap" and token_row.lo == pytest.approx(lo, abs=5e-4)
    arm_rows = main_rows[(main_rows.metric == "macro_f1") & main_rows.contrast.isna()]
    assert sorted(arm_rows.arm) == ["as_run", "proposed"] and set(arm_rows.n) == {3}
    # the BERT family has no run: its comparison is not run
    assert analysis_tables.NOT_RUN in _section(_section(table.markdown, "BERT-HateXplain"), "So sánh chính")


def _decision_rows(table, family="birnn_hatexplain"):
    frame = table.frame
    return frame[(frame.section == "main") & (frame.variant == family) & (frame.metric == "verdict")]


def test_better_plausibility_with_a_worse_macro_f1_is_a_trade_off_that_does_not_meet_section_4_4(made_up, tmp_path):
    runs = tmp_path / "runs"
    _main_runs(made_up, runs, proposed_accuracy=0.1, classes=(3,))
    table = _build(runs)["option2"]
    main = _section(_section(table.markdown, "BiRNN-HateXplain"), "So sánh chính")
    rows = {row["Độ đo"]: row for row in _tables(main)[0]}
    for name in ("Token F1", "AUPRC"):  # plausibility surely up
        assert float(rows[name]["CI 95% của Δ"].strip("[]").split(", ")[0]) > 0, name
    assert float(rows["Macro F1"]["CI 95% của Δ"].strip("[]").split(", ")[1]) < -0.01  # macro-F1 surely down
    # the old mirror rule called this xấu đi
    assert "Kết luận §4.4: **đánh đổi**, không đạt §4.4 vì cận dưới CI của Macro F1 ≤ −0,01 (Macro F1 -" in main
    decision = _decision_rows(table)
    assert list(decision.verdict) == ["đánh đổi"]
    assert list(decision.reason) == ["không đạt §4.4 vì cận dưới CI của Macro F1 ≤ −0,01"]


def test_worse_plausibility_and_macro_f1_are_worse(made_up, tmp_path):
    runs = tmp_path / "runs"
    _main_runs(made_up, runs, proposed_focus=0.0, as_run_focus=0.6, proposed_accuracy=0.1, classes=(3,))
    table = _build(runs)["option2"]
    main = _section(_section(table.markdown, "BiRNN-HateXplain"), "So sánh chính")
    assert ("Kết luận §4.4: **xấu đi**, không đạt §4.4 vì Token F1 không tăng với CI trên 0; AUPRC không tăng với CI "
            "trên 0; cận dưới CI của Macro F1 ≤ −0,01 (Macro F1 -") in main
    assert list(_decision_rows(table).verdict) == ["xấu đi"]


def test_the_option2_text_registers_only_the_improvement_and_the_ablation_text_says_it_has_no_label(made_up, tmp_path):
    tables = _build(tmp_path / "nothing")
    intro = tables["option2"].markdown.split("\n## ", 1)[0]
    assert "Chỉ nhãn `cải thiện` được đăng ký" in intro and "chỉ để mô tả" in intro
    for label in ("đánh đổi", "xấu đi", "không đủ bằng chứng"):
        assert f"`{label}`" in intro, label
    assert "CI chạm 0" in intro and "đạt §4.4" in intro and "không đạt §4.4" in intro
    # a trade-off needs a macro-F1 that is surely lower (ruling R-P39); one whose interval reaches 0 is inconclusive
    assert "`đánh đổi` khi Token F1 và AUPRC đều tăng nhưng cận dưới CI của Macro F1 ≤ −0,01 và cận trên < 0" in intro
    assert "đều tăng mà CI của Macro F1 có cận dưới ≤ −0,01 nhưng cận trên ≥ 0" in intro
    ablation = tables["ablation"].markdown.split("\n## ", 1)[0]
    assert "không có kết luận §4.4" in ablation and "chỉ nhãn `cải thiện` được đăng ký" in ablation
    assert "chỉ để mô tả" in ablation


def test_the_decision_needs_three_seeds_a_side(made_up, tmp_path):
    runs = tmp_path / "runs"
    _main_runs(made_up, runs, classes=(3,))
    for seed in (43, 44):
        for path in (runs / _arm("birnn_hatexplain", "proposed", seed=seed).run_id).iterdir():
            path.unlink()
    main = _section(_section(_build(runs)["option2"].markdown, "BiRNN-HateXplain"), "So sánh chính")
    assert "Kết luận §4.4: – (cần 3 seed mỗi bên, có 3/1)" in main


def test_the_2x2_design_gives_the_effects_of_b1_b2_and_their_interaction(made_up, tmp_path):
    runs = tmp_path / "runs"
    for seed in SEEDS:
        for arm, focus in (("as_run", 0.0), ("b1_only", 0.05), ("b2_only", 0.6), ("proposed", 0.65)):
            made_up.run(runs, _arm("birnn_hatexplain", arm, seed=seed), focus=focus)
    section = _section(_section(_build(runs)["option2"].markdown, "BiRNN-HateXplain"), "2×2")
    arms, effects = _tables(section)
    assert [row["Arm"] for row in arms] == ["as_run", "b1_only", "b2_only", "proposed"]
    assert [(row["att_loss"], row["τ"]) for row in arms] == [("faithful", "1"), ("ce", "1"), ("faithful", "0.2"),
                                                            ("ce", "0.2")]
    names = [row["Tác dụng"] for row in effects]
    assert names == [name for name, _, _ in analysis_tables.EFFECTS]
    b2 = next(row for row in effects if row["Tác dụng"] == "B2 (chính)")
    lo, hi = (float(x) for x in b2["Token F1"].split(" ", 1)[1].strip("[]").split(", "))
    assert 0 < lo < hi  # a sharper ground truth moves the attention a lot more than the loss does here
    assert "½(b2_only + proposed) − ½(as_run + b1_only)" in section


def _grid(made_up, roots, variant, val):
    """Seed-42 3-class runs of the lambda grid: lambda 1 and 10 in ``roots[1]``, lambda 100 in ``roots[0]`` (with
    seeds 43 and 44, 3 and 2 classes); ``val[arm][lambda]`` is the val macro-F1 of the kept epoch."""
    for arm in selection.LAMBDA_ARMS:
        for lam in selection.GRID:
            if lam == 100.0:
                for seed in SEEDS:
                    for nc in (3, 2):
                        made_up.run(roots[0], _arm(variant, arm, lam, nc, seed),
                                    val=val[arm][lam] if (seed, nc) == (42, 3) else 0.5)
            else:
                made_up.run(roots[1], _arm(variant, arm, lam), val=val[arm][lam])


def _record(root, variant, chosen):
    record = {"variant": variant, "arms": {arm: {"selected_lambda": lam, "grid": []} for arm, lam in chosen.items()}}
    (root / selection.SELECTION_FILES[variant]).write_text(json.dumps(record), encoding="utf8")


#: The two families whose lambda is chosen on val (``selection.SELECTION_FILES``): BERT's choice, its record and its
#: conditional block go through the same code as BiRNN's, and are tested the same way before their first real use.
LAMBDA_FAMILIES = ("birnn_hatexplain", "bert_hatexplain")


@pytest.mark.parametrize("variant", LAMBDA_FAMILIES)
def test_lambda_sensitivity_and_its_choice_are_recomputed_across_the_roots(made_up, tmp_path, variant):
    roots = [tmp_path / "main", tmp_path / "grid"]
    val = {"as_run": {1.0: 0.60, 10.0: 0.62, 100.0: 0.62}, "proposed": {1.0: 0.58, 10.0: 0.66, 100.0: 0.61}}
    _grid(made_up, roots, variant, val)
    _record(roots[0], variant, {"as_run": 100.0, "proposed": 10.0})
    family = _section(_build(*roots)["option2"].markdown, analysis_tables.FAMILIES[variant])
    sensitivity = _tables(_section(family, "Độ nhạy λ"))[0]
    assert [(row["Arm"], row["λ"]) for row in sensitivity] == [(arm, lam) for arm in ("as_run", "proposed")
                                                              for lam in ("1", "10", "100")]
    assert [row["Val macro F1"] for row in sensitivity] == ["0.600", "0.620", "0.620", "0.580", "0.660", "0.610"]
    choice = {row["Arm"]: row for row in _tables(_section(family, "Chọn λ*"))[0]}
    assert choice["as_run"]["λ*"] == "100"  # a tie goes to lambda 100
    # the record read is the family's own (lambda_selection.json, lambda_selection_bert_hatexplain.json)
    record = roots[0] / selection.SELECTION_FILES[variant]
    assert choice["proposed"]["λ*"] == "10" and choice["proposed"]["Bản ghi"] == f"khớp `{record}`"
    assert f"bản ghi `{record.name}`" in _section(family, "Chọn λ*")
    # lambda* differs from 100 for proposed, whose conditional runs are not there yet
    assert analysis_tables.NOT_RUN in _section(family, "Khối có điều kiện")


@pytest.mark.parametrize("variant", LAMBDA_FAMILIES)
def test_a_record_that_the_grid_runs_contradict_is_an_error(made_up, tmp_path, variant):
    roots = [tmp_path / "main", tmp_path / "grid"]
    val = {"as_run": {1.0: 0.60, 10.0: 0.61, 100.0: 0.62}, "proposed": {1.0: 0.58, 10.0: 0.66, 100.0: 0.61}}
    _grid(made_up, roots, variant, val)
    other = next(family for family in LAMBDA_FAMILIES if family != variant)
    _record(roots[1], other, {"as_run": 100.0, "proposed": 100.0})  # the other family's record: not this one's
    _build(*roots)
    _record(roots[1], variant, {"as_run": 100.0, "proposed": 100.0})
    with pytest.raises(ValueError, match=re.escape(f"{selection.SELECTION_FILES[variant]} records lambda* 100 for "
                                                   f"arm proposed of {variant}")) as mismatch:
        _build(*roots)
    assert "give 10" in str(mismatch.value)


@pytest.mark.parametrize("variant", LAMBDA_FAMILIES)
def test_the_conditional_block_compares_each_arm_at_its_lambda_star_as_a_secondary_analysis(made_up, tmp_path,
                                                                                           variant):
    roots = [tmp_path / "main", tmp_path / "grid"]
    val = {"as_run": {1.0: 0.60, 10.0: 0.61, 100.0: 0.62}, "proposed": {1.0: 0.58, 10.0: 0.66, 100.0: 0.61}}
    _grid(made_up, roots, variant, val)
    for seed in SEEDS:  # the conditional runs of proposed at lambda* 10 (its seed-42 3-class run is the grid's)
        for nc in (3, 2):
            if (seed, nc) != (42, 3):
                made_up.run(roots[1], _arm(variant, "proposed", 10.0, nc, seed), focus=0.6)
    family = analysis_tables.FAMILIES[variant]
    section = _section(_section(_build(*roots)["option2"].markdown, family), "Khối có điều kiện")
    assert "phân tích phụ" in section and "as_run (λ = 100)" in section and "proposed (λ = 10)" in section
    rows = {row["Độ đo"]: row for row in _tables(section)[0]}
    assert rows["Token F1"]["Loại CI"] == "ghép cặp" and rows["Token F1"]["CI 95% của Δ"] != "–"
    assert "Kết luận §4.4 (phân tích phụ):" in section


@pytest.mark.parametrize("variant", LAMBDA_FAMILIES)
def test_both_arms_keeping_lambda_100_need_no_conditional_runs(made_up, tmp_path, variant):
    roots = [tmp_path / "main", tmp_path / "grid"]
    val = {"as_run": {1.0: 0.60, 10.0: 0.61, 100.0: 0.62}, "proposed": {1.0: 0.58, 10.0: 0.60, 100.0: 0.61}}
    _grid(made_up, roots, variant, val)
    family = analysis_tables.FAMILIES[variant]
    section = _section(_section(_build(*roots)["option2"].markdown, family), "Khối có điều kiện")
    assert "λ* = 100 cho cả hai arm" in section and analysis_tables.NOT_RUN not in section


def test_attention_and_loss_sections(made_up, tmp_path):
    runs = tmp_path / "runs"
    for seed in SEEDS:
        for arm in selection.ARMS:
            made_up.run(runs, _arm("birnn_hatexplain", arm, seed=seed), focus=0.3)
            made_up.run(runs, _arm("bert_hatexplain", arm, seed=seed), focus=0.3)
    table = _build(runs)["option2"]
    birnn = _section(table.markdown, "BiRNN-HateXplain")
    toxic = {row["Arm"]: row for row in _tables(_section(birnn, "Thống kê attention"))[0]}
    assert list(toxic) == [*selection.ARMS, analysis_tables.UNSUPERVISED]
    assert toxic[analysis_tables.UNSUPERVISED]["seed"] == analysis_tables.NOT_RUN
    run = runs / _arm("birnn_hatexplain", "proposed").run_id
    want = np.mean([attention_stats.attention_stats(runs / _arm("birnn_hatexplain", "proposed", seed=s).run_id)
                    ["kl_gt_attention"] for s in SEEDS])
    assert toxic["proposed"]["KL(g‖a)"].startswith(f"{want:.3f} ± ")
    loss = _tables(_section(birnn, "Loss attention"))[0]
    floor = attention_stats.loss_floor(run)
    kl_row = next(row for row in loss if row["Arm"] == "proposed" and row["Đại lượng"].startswith("KL"))
    floors = np.mean([attention_stats.loss_floor(runs / _arm("birnn_hatexplain", "proposed", seed=s).run_id)
                      for s in SEEDS], axis=0)
    assert kl_row["epoch 1"] == f"{LOSS[0] - floors[0]:.4f}" and len(floor) == EPOCHS
    assert not any(row["Arm"] == "as_run" and row["Đại lượng"].startswith("KL") for row in loss)  # faithful: no KL
    bert = _section(table.markdown, "BERT-HateXplain")
    heads = _tables(_section(bert, "Thống kê attention"))[1]
    assert {row["Phạm vi"] for row in heads} == {*(f"head {h}" for h in range(1, 7)), "TB 6 head"}
    bert_loss = _section(bert, "Loss attention")
    assert "0,9·CE + 16,0" in bert_loss and not any(row["Đại lượng"].startswith("KL")
                                                      for row in _tables(bert_loss)[0])
    frame = table.frame
    assert {"head1.kl_gt_attention", "heads_mean.kl_gt_attention", "normal.kl_uniform_attention"} <= set(
        frame[(frame.section == "attention") & (frame.variant == "bert_hatexplain")].metric)
    assert {"epoch1.train_loss_att", "epoch1.floor", "epoch1.kl"} <= set(
        frame[(frame.section == "loss") & (frame.variant == "birnn_hatexplain")].metric)


def test_ablation_compares_supervision_with_none_in_the_same_configuration(made_up, tmp_path):
    runs = tmp_path / "runs"
    for seed in SEEDS:
        for nc in (3, 2):
            made_up.run(runs, _arm("birnn_hatexplain", "as_run", nc=nc, seed=seed), focus=0.5)
            made_up.run(runs, _ablation("birnn_hatexplain", nc=nc, seed=seed), focus=0.0)
    table = _build(runs)["ablation"]
    section = _section(table.markdown, "BiRNN-HateXplain")
    rows = {row["Độ đo"]: row for row in _tables(section)[0]}
    assert {"as_run (λ = 100)", "không giám sát (λ = 0)"} <= set(next(iter(rows.values())))
    lo, _ = (float(x) for x in rows["Token F1"]["CI 95% của Δ"].strip("[]").split(", "))
    assert lo > 0
    # the pair of Table 5 (birnn_attn against birnn_hatexplain) differs in more than the supervision
    for setting in ("hidden_size", "drop_embed", "drop_hidden", "train_embed"):
        assert setting in table.markdown, setting
    assert "learning_rate" in table.markdown and "class_weights" in table.markdown  # BERT's pair
    assert analysis_tables.NOT_RUN in _section(table.markdown, "BERT-HateXplain")


def test_davidson_rows_subsets_and_gaps(made_up, tmp_path):
    runs = tmp_path / "runs"
    for seed in SEEDS:
        made_up.run(runs, _baseline("birnn_attn", 3, seed), accuracy=0.5)
        made_up.run(runs, _baseline("birnn_attn", 2, seed), accuracy=0.5)
        made_up.run(runs, _baseline("birnn_attn", 3, seed, dataset="davidson"), accuracy=0.9)  # in-domain
    table = _build(runs)["davidson"]
    performance_rows = _tables(table.markdown)[0]
    by_key = {(row["Nhóm"], row["Lớp"], row["Tập con"]): row for row in performance_rows}
    attn_all = by_key["birnn_attn", "3", "tất cả"]
    assert attn_all["n"] == "3" and attn_all["Macro F1 Davidson-test"] != analysis_tables.NOT_RUN
    assert ("birnn_attn", "3", f"không rt/<url> ({len(made_up.no_rt_url)})") in by_key
    in_domain = [key for key in by_key if key[0].startswith("birnn_attn, trên Davidson")]
    assert {key[2] for key in in_domain} == {"tất cả", f"không rt/<url> ({len(made_up.no_rt_url)})",
                                             f"không gần trùng train ({len(made_up.tweets) - len(made_up.near)})"}
    assert by_key[in_domain[0]]["Macro F1 HateXplain-test"] == "–"  # no reverse evaluation (spec section 2)
    frame = table.frame
    rows = frame[(frame.variant == "birnn_attn") & (frame.trained_on == "hatexplain") & (frame.num_classes == 3)]
    hx = rows[(rows.metric == "hatexplain_macro_f1") & (rows.subset == "all")].value.iloc[0]
    dav = rows[(rows.metric == "davidson_macro_f1") & (rows.subset == "all")].value.iloc[0]
    assert rows[(rows.metric == "delta") & (rows.subset == "all")].value.iloc[0] == pytest.approx(dav - hx)
    domain = frame[(frame.trained_on == "davidson") & (frame.metric == "davidson_macro_f1") & (frame.subset == "all")]
    gap = rows[(rows.metric == "gap_in_domain") & (rows.subset == "all")].value.iloc[0]
    assert gap == pytest.approx(dav - domain.value.iloc[0])
    # the subset row recomputes the Davidson metrics on its tweets alone: the mean over the seeds of each run's
    # macro-F1 on the tweets without rt or <url>
    per_seed = []
    for seed in SEEDS:
        lines = [line for line in paired.read_jsonl(runs / _baseline("birnn_attn", 3, seed).run_id
                                                    / crossdata.CROSS_PREDICTIONS)
                 if line["post_id"] in made_up.no_rt_url]
        assert len(lines) == len(made_up.no_rt_url)
        per_seed.append(performance([line["label"] for line in lines], np.array([line["probs"] for line in lines]),
                                    3)["macro_f1"])
    subset = rows[(rows.metric == "davidson_macro_f1") & (rows.subset == "no_rt_url")].iloc[0]
    assert subset.n == 3 and subset.value == pytest.approx(np.mean(per_seed), abs=1e-12)
    assert subset.value != pytest.approx(dav, abs=1e-6)  # not the score of every tweet
    assert analysis_tables.NOT_RUN in by_key["birnn_hatexplain proposed (λ=100)", "3", "tất cả"]["n"]
    assert "not directly equivalent" in table.markdown and "bert_hatexplain_released" in table.markdown


def test_davidson_numbers_must_be_what_the_predictions_give(made_up, tmp_path):
    runs = tmp_path / "runs"
    run = made_up.run(runs, _baseline("birnn_attn", 3, 42))
    scores = json.loads((run / crossdata.CROSS_FILE).read_text(encoding="utf8"))
    scores["three_class"]["performance"]["macro_f1"] += 0.01  # a stale evaluation beside newer predictions
    (run / crossdata.CROSS_FILE).write_text(json.dumps(scores), encoding="utf8")
    with pytest.raises(ValueError, match=crossdata.CROSS_FILE):
        _build(runs)


def test_the_faithfulness_without_empty_inputs_is_checked_whatever_reads_it_first(made_up, tmp_path):
    runs = tmp_path / "runs"
    run = made_up.run(runs, _arm("birnn_hatexplain", "as_run"))
    clean = made_up.run(runs, _arm("birnn_hatexplain", "as_run", seed=43))
    empty = json.loads((run / eraser.SCORES_FILE).read_text(encoding="utf8"))["explanation_stats"]["empty_post_ids"]
    records = paired.read_jsonl(run / eraser.EXPLANATIONS_FILE)
    kept = next(record for record in records if record["annotation_id"] not in empty)
    kept["comprehensiveness_classification_scores"][kept["classification"]] -= 0.25  # a record its scores do not give
    _write_jsonl(run / eraser.EXPLANATIONS_FILE, records)
    ctx = analysis_tables._Context([runs], analysis_tables.collect([runs]), tmp_path / "work")
    stale, fine = ctx.group("birnn_hatexplain", "as_run", 100.0, 3)
    with pytest.raises(ValueError, match=eraser.SCORES_FILE):  # read before comprehensiveness itself
        analysis_tables._value(ctx, stale, "comprehensiveness_without_empty")
    # a run whose files belong together: the posts of every input that is not empty, in the order of the records
    want = paired.per_post_faithfulness(clean / eraser.EXPLANATIONS_FILE, drop_empty=True)
    got = analysis_tables._per_post(ctx, fine, "faithfulness_without_empty")
    assert list(got) == list(want) and got == want and 0 < len(want) < len(records)


def test_the_attention_section_says_that_the_cache_is_missing(made_up, tmp_path):
    runs = tmp_path / "runs"
    made_up.run(runs, _arm("birnn_hatexplain", "as_run"))
    (paths.cache_dir() / "aligned_word.jsonl.gz").unlink()  # the runs keep their explanations
    table = _build(runs)["option2"]
    section = _section(_section(table.markdown, "BiRNN-HateXplain"), "Thống kê attention")
    assert "không có cache `word`" in section and "1 lượt có giải thích" in section
    assert "không có lượt nào có giải thích" not in section and analysis_tables.NOT_RUN not in section
    assert "aligned_word.jsonl.gz not found" in _section(table.markdown, "Ghi chú")  # the note says which file
    # without explanations the section still says so
    bert = _section(_section(table.markdown, "BERT-HateXplain"), "Thống kê attention")
    assert f"{analysis_tables.NOT_RUN}: không có lượt nào có giải thích" in bert


def test_without_the_cache_the_decision_line_says_so_and_the_floor_rows_stay_with_a_note(made_up, tmp_path):
    runs = tmp_path / "runs"
    _main_runs(made_up, runs, classes=(3,))
    (paths.cache_dir() / "aligned_word.jsonl.gz").unlink()  # every per-post file of the runs is still there
    table = _build(runs)["option2"]
    family = _section(table.markdown, "BiRNN-HateXplain")
    main = _section(family, "So sánh chính")
    assert ("Kết luận §4.4: – (không có cache `word` (`hx data`) để dựng ground truth ERASER của Token F1 và AUPRC; "
            "tệp thiếu ở phần Ghi chú)") in main
    assert "thiếu tệp theo bài" not in main  # what is missing is the cache, not a file of the runs
    decision = _decision_rows(table)
    assert decision.verdict.isna().all() and "không có cache `word`" in decision.note.iloc[0]
    assert "aligned_word.jsonl.gz not found" in _section(table.markdown, "Ghi chú")
    # the floor of proposed's ce loss needs the ground truth too: its rows stay, without numbers, and say why
    loss = _section(family, "Loss attention")
    rows = {(row["Arm"], row["Đại lượng"]): row for row in _tables(loss)[0]}
    for quantity in ("sàn H̄(g) (theo batch)", "KL = loss − sàn"):
        assert [rows["proposed", quantity][f"epoch {e}"] for e in range(1, EPOCHS + 1)] == ["–"] * EPOCHS, quantity
    assert ("Sàn và KL của proposed không tính được: không có cache `word` (`hx data`) để dựng GT của lượt; tệp thiếu "
            "ở phần Ghi chú.") in loss
    frame = table.frame
    floors = frame[(frame.section == "loss") & (frame.arm == "proposed") & frame.metric.str.endswith(".floor")]
    assert len(floors) == EPOCHS and (floors.n == 0).all() and floors.note.str.contains("không có cache").all()


def test_the_decision_line_names_the_per_post_files_that_are_missing(made_up, tmp_path):
    runs = tmp_path / "runs"
    _main_runs(made_up, runs, classes=(3,))
    (runs / _arm("birnn_hatexplain", "as_run", seed=43).run_id / train.PREDICTIONS_FILE).unlink()
    main = _section(_section(_build(runs)["option2"].markdown, "BiRNN-HateXplain"), "So sánh chính")
    assert "Kết luận §4.4: – (thiếu tệp theo bài cho CI ghép cặp)" in main and "cache" not in main


def test_the_decision_line_names_a_missing_per_post_file_and_a_missing_cache_together(made_up, tmp_path):
    runs = tmp_path / "runs"
    _main_runs(made_up, runs, classes=(3,))
    (runs / _arm("birnn_hatexplain", "as_run", seed=43).run_id / eraser.EXPLANATIONS_FILE).unlink()
    (paths.cache_dir() / "aligned_word.jsonl.gz").unlink()  # and the cache of the other runs' ground truth
    main = _section(_section(_build(runs)["option2"].markdown, "BiRNN-HateXplain"), "So sánh chính")
    assert ("Kết luận §4.4: – (thiếu tệp theo bài cho CI ghép cặp; không có cache `word` (`hx data`) để dựng ground "
            "truth ERASER của Token F1 và AUPRC; tệp thiếu ở phần Ghi chú)") in main  # both causes, in this order


def test_without_either_cause_the_decision_line_blames_a_per_post_file(made_up, tmp_path):
    runs = tmp_path / "runs"
    _main_runs(made_up, runs, classes=(3,))
    ctx = analysis_tables._Context([runs], analysis_tables.collect([runs]), tmp_path / "work")
    token = analysis_tables._contrast(ctx, analysis_tables._arm_side("birnn_hatexplain", "as_run"),
                                      analysis_tables._arm_side("birnn_hatexplain", "proposed"),
                                      analysis_tables.METRIC["token_f1"])
    assert token.ci == "paired_bootstrap"  # every per-post file and the cache are there: neither cause holds
    assert analysis_tables._without_paired_intervals(ctx, [token]) == "thiếu tệp theo bài cho CI ghép cặp"


def test_a_run_whose_config_differs_from_its_planned_one_is_left_out(made_up, tmp_path, capsys):
    runs = tmp_path / "runs"
    edited = made_up.run(runs, replace(_arm("birnn_hatexplain", "proposed"), hidden_size=128))
    tables = _build(runs)
    assert f"skipped {edited}" in capsys.readouterr().out
    main = _section(_section(tables["option2"].markdown, "BiRNN-HateXplain"), "So sánh chính")
    assert analysis_tables.NOT_RUN in main


def test_two_directories_of_one_run_are_an_error(made_up, tmp_path):
    made_up.run(tmp_path / "a", _arm("birnn_hatexplain", "proposed"))
    made_up.run(tmp_path / "b", _arm("birnn_hatexplain", "proposed"))
    with pytest.raises(ValueError, match="two directories"):
        _build(tmp_path / "a", tmp_path / "b")


def test_a_partial_gpu_outcome_gives_tables_that_scripts_report_tables_reads(made_up, tmp_path):
    """BERT's first GPU batch alone (R2's as_run, opt2_bert's proposed): a comparison with runs on one side only (the
    lambda-0 ablation) has its contrast rows ``chưa chạy`` as its side without runs, so that no row holds an empty
    value without a note; and ``scripts/report_tables.py`` reads ``hx table``'s CSVs and builds BERT's Option 2 tables
    from them, with dashes where a group has no runs. With R2 alone, the main comparison is such a comparison."""
    report_tables, runs, out = _script("report_tables"), tmp_path / "runs", tmp_path / "out"
    for arm in ("as_run", "proposed"):
        for seed in SEEDS:
            for nc in (3, 2):
                made_up.run(runs, _arm("bert_hatexplain", arm, 100.0, nc, seed), focus=0.3 if arm == "as_run" else 0.5)
        tables = _build(runs)
        for name, section in (("option2", "main"), ("ablation", "ablation")):
            frame = tables[name].frame
            rows = frame[(frame.section == section) & (frame.variant == "bert_hatexplain")
                         & (frame.metric != "verdict")]
            contrasts = rows[rows.contrast.notna()]
            assert len(contrasts) == len(analysis_tables.COMPARISON_METRICS), name
            one_side = section == "ablation" or arm == "as_run"
            assert (contrasts.note == analysis_tables.NOT_RUN).all() == one_side, (arm, name)
            assert not (rows.value.isna() & rows.note.isna()).any(), (arm, name)
    analysis_tables.write(tables, out)
    option2, ablation = (report_tables.read_csv(out, name) for name in (report_tables.OPTION2, report_tables.ABLATION))
    report_tables.read_csv(out, report_tables.DAVIDSON)
    variant = "bert_hatexplain"
    for table in (report_tables.option2_main(option2, variant), report_tables.option2_2x2(option2, variant),
                  report_tables.lambda_grid(option2, variant), report_tables.attention_table(option2, variant),
                  report_tables.ablation_table(ablation, variant),
                  report_tables.sensitivity_table({report_tables.OPTION2: option2, report_tables.ABLATION: ablation},
                                                  analysis_tables.collect([runs]), variant)):
        assert "\\pendingfloat" not in table and "\\begin{tabular}" in table
    rows = {line.rsplit(" % ", 1)[1]: line.split(" \\\\ % ")[0].split(" & ")[1:]
            for line in report_tables.attention_table(option2, variant).splitlines() if " \\\\ % " in line}
    assert {arm for arm, cells in rows.items() if set(cells) == {analysis_tables.DASH}} == {
        "b1_only", "b2_only", "unsupervised"}


def _script(name):
    """``scripts/<name>.py``, loaded under a name of its own that is registered only while it runs."""
    private = f"_test_analysis_tables_{name}"
    spec = importlib.util.spec_from_file_location(private, paths.REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[private] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[private]
    return module


#: The GPU stages, in the order the Colab notebook runs them (scripts/colab_gpu.py's STAGES).
GPU_STAGES = ("r2", "opt2_bert", "davidson_bert", "opt2_bert_2x2", "ablation_bert", "opt2_bert_lambda",
              "opt2_bert_best")
#: The seeds of the made-up GPU runs (``--seeds 42 43``): the shapes of three seeds with a third fewer runs to score in
#: each case; only the decision of spec section 4.4 waits for a third seed.
GPU_SEEDS = (42, 43)
#: The made-up posts and tweets of each split behind the GPU runs: the shapes of the tables do not depend on how many
#: there are, and each case scores fewer of them.
GPU_POSTS = 12
#: lambda* of BERT-HateXplain's arms in the made-up GPU outcome: as_run keeps lambda 100 and proposed takes 10, so
#: that the conditional block pairs as_run's runs of R2 with proposed's runs at lambda 10: opt2_bert_best's, and the
#: seed-42 three-class run of the grid.
GPU_LAMBDA_STAR = {"as_run": 100.0, "proposed": 10.0}
#: The attention focus and the accuracy of each arm's made-up runs: the arms differ, seed by seed.
ARM_RUNS = {"as_run": (0.3, 0.6), "b1_only": (0.35, 0.62), "b2_only": (0.45, 0.58), "proposed": (0.5, 0.65)}
#: Per GPU stage, the BERT groups of the Davidson and per-class tables that it trains (their keys in
#: scripts/report_tables.py's tables), and the arms of BERT-HateXplain's Option 2 tables, with their lambda.
STAGE_GROUPS = {"r2": {"bert", "bert_hatexplain:as_run"}, "opt2_bert": {"bert_hatexplain:proposed"},
                "davidson_bert": {"in_domain:bert"},
                "opt2_bert_2x2": {"bert_hatexplain:b1_only", "bert_hatexplain:b2_only"},
                "ablation_bert": {"bert_hatexplain:unsupervised"}, "opt2_bert_lambda": set(), "opt2_bert_best": set()}
STAGE_ARMS = {"r2": {("as_run", 100.0)}, "opt2_bert": {("proposed", 100.0)}, "davidson_bert": set(),
              "opt2_bert_2x2": {("b1_only", 100.0), ("b2_only", 100.0)}, "ablation_bert": {("unsupervised", 0.0)},
              "opt2_bert_lambda": {(arm, lam) for arm in selection.LAMBDA_ARMS for lam in (1.0, 10.0)},
              "opt2_bert_best": set()}
#: The conditional block with one stage missing: not run while the lambda grid lacks a run; without opt2_bert_best,
#: each arm on the runs it has (proposed on its lone grid run at lambda* = 10); whole otherwise.
STAGE_CONDITIONAL = {"r2": "not run", "opt2_bert": "not run", "opt2_bert_lambda": "not run",
                     "opt2_bert_best": "partial"}
LATEX_ROW = re.compile(r"^(?P<cells>.*) \\\\ % (?P<key>\S+)$")


def _gpu_outcome(data, runs):
    """The runs of every GPU stage on ``data`` (``MadeUp``) as scripts/run_matrix.py plans them with ``GPU_SEEDS``,
    each stage in ``runs/<stage>`` (where scripts/archive_runs.py places it in results/: the seed-42 three-class run of
    an arm at its lambda* stays in its grid's opt2_bert_lambda); the val macro-F1 of the grid's runs gives
    ``GPU_LAMBDA_STAR``, and opt2_bert_best holds the conditional block that ``selection.conditional_configs`` plans
    from it. Beside them R0 (``runs/r0``) and a run of each BiRNN group of the Davidson and per-class tables
    (``runs/birnn``). Returns the roots by name."""
    run_matrix = _script("run_matrix")
    best = [selection._arm_config(arm, star, nc, seed, variant="bert_hatexplain")
            for arm, star in GPU_LAMBDA_STAR.items() if star != selection.MAIN_LAMBDA for nc in (3, 2)
            for seed in GPU_SEEDS if (nc, seed) != (selection.SELECTION_CLASSES, selection.SELECTION_SEED)]
    for stage in GPU_STAGES:
        for cfg in run_matrix.plan(stage, GPU_SEEDS) if stage != "opt2_bert_best" else best:
            arm = analysis_tables.group_of(cfg).arm
            focus, accuracy = ARM_RUNS.get(arm, (0.2, 0.6))
            val = 0.6
            if arm in GPU_LAMBDA_STAR and (cfg.num_classes, cfg.seed) == (3, selection.SELECTION_SEED):
                val = 0.7 if cfg.att_lambda == GPU_LAMBDA_STAR[arm] else 0.6
            data.run(runs / stage, cfg, focus=focus, accuracy=accuracy, val=val)
    data.run(runs / "r0", TrainConfig(variant=report.RELEASED, model="bert", learning_rate=0.0, batch_size=32))
    for cfg in (_baseline("birnn_attn"), _baseline("birnn_attn", dataset="davidson"), _ablation("birnn_hatexplain"),
                *(_arm("birnn_hatexplain", arm) for arm in selection.ARMS)):
        data.run(runs / "birnn", cfg)
    return {name: runs / name for name in (*GPU_STAGES, "r0", "birnn")}


@pytest.fixture(scope="module")
def gpu_outcome(tmp_path_factory):
    """``_gpu_outcome`` on a made-up data directory whose caches share their post ids, built once for the module:
    ``(data, roots)``. A test points the data directory and the registered subsets at ``data`` itself."""
    folder = tmp_path_factory.mktemp("gpu_outcome")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HX_DATA_DIR", str(folder / "data"))
        data = MadeUp(folder, shared_ids=True, n_per_split=GPU_POSTS)
        return data, _gpu_outcome(data, folder / "runs")


def _latex_rows(text):
    """The data rows of a table of scripts/report_tables.py: ``{key: cells}``."""
    rows = {}
    for match in filter(None, map(LATEX_ROW.match, text.splitlines())):
        assert match["key"] not in rows, match["key"]
        rows[match["key"]] = [cell.strip() for cell in match["cells"].split(" & ")]
    return rows


def _pending_keys(text):
    return {key.removeprefix("pending:") for key in _latex_rows(text) if key.startswith("pending:")}


def _numbers(report_tables, tables, runs):
    """The names of the macros that scripts/report_tables.py writes from ``tables`` for the BERT family and the shared
    tables, by the steps of its ``build`` (BiRNN's Option 2 tables aside)."""
    numbers, variant = report_tables.Numbers(), "bert_hatexplain"
    option2, ablation, table5 = (tables[name] for name in (report_tables.OPTION2, report_tables.ABLATION,
                                                           report_tables.TABLE5))
    report_tables._table5_numbers(numbers, table5)
    report_tables._direction_numbers(numbers, tables[report_tables.RUNS])
    report_tables._runs_numbers(numbers, tables[report_tables.RUNS])
    report_tables._option2_numbers(numbers, option2, "bert", variant)
    report_tables._ablation_numbers(numbers, ablation, "bert", variant)
    report_tables._sensitivity_numbers(numbers, tables, runs, "bert", variant)
    report_tables._decomposition_numbers(numbers, table5, ablation, "bert", variant)
    report_tables._davidson_numbers(numbers, tables[report_tables.DAVIDSON])
    report_tables._per_class_numbers(numbers, tables[report_tables.PER_CLASS])
    return numbers.names


@pytest.mark.parametrize("stage", GPU_STAGES)
def test_each_missing_gpu_stage_in_the_shapes_the_real_tools_write_builds_every_table(gpu_outcome, monkeypatch,
                                                                                    tmp_path, capsys, stage):
    """One GPU stage missing (a failed stage, a session cut short), the others in: ``hx table`` and
    ``scripts/error_analysis.py`` themselves write the CSVs of the made-up runs (``_gpu_outcome``), and
    ``scripts/report_tables.py`` builds from them every table and number of the BERT family and the shared tables. A
    BERT group of the Davidson and per-class tables without runs is a pending row, and so is R2 in Table 5 and the runs
    table; the gaps of the BERT models wait for BERT trained on Davidson; a BERT arm, grid point or side of a
    comparison without runs is a row or cells of dashes. Without opt2_bert_best, the conditional block pairs as_run's
    seeds at lambda* = 100 with proposed's lone seed-42 grid run at lambda* = 10: the sensitivity table has no
    seed-paired or Welch interval of it, and the main comparison keeps its own."""
    data, roots = gpu_outcome
    monkeypatch.setenv("HX_DATA_DIR", str(data.tmp / "data"))
    _register_subsets(monkeypatch, data)
    report_tables, error_analysis = _script("report_tables"), _script("error_analysis")
    kept, out = [str(root) for name, root in roots.items() if name != stage], tmp_path / "out"
    assert cli.main(["table", "--runs", *kept, "--out", str(out)]) == 0
    assert error_analysis.main(["--runs", *kept, "--out", str(out)]) == 0
    capsys.readouterr()
    tables = {name: report_tables.read_csv(out, name) for name in report_tables.COLUMNS}
    runs, variant, dash = analysis_tables.collect(kept), "bert_hatexplain", analysis_tables.DASH
    names = _numbers(report_tables, tables, runs)

    davidson_table = report_tables.davidson_table(tables[report_tables.DAVIDSON])
    per_class_table = report_tables.per_class_table(tables[report_tables.PER_CLASS])
    assert _pending_keys(davidson_table) == _pending_keys(per_class_table) == STAGE_GROUPS[stage]
    gaps = {cells[4] for key, cells in _latex_rows(davidson_table).items() if key.startswith("bert")}
    assert gaps and (gaps == {dash}) == (stage == "davidson_bert"), gaps
    table5 = report_tables.table5_table(tables[report_tables.TABLE5])
    runs_table = report_tables.runs_table(tables[report_tables.RUNS])
    assert _pending_keys(table5) == _pending_keys(runs_table) == ({"bert"} if stage == "r2" else set())

    option2, ablation, missing = tables[report_tables.OPTION2], tables[report_tables.ABLATION], STAGE_ARMS[stage]
    main = _latex_rows(report_tables.option2_main(option2, variant))
    attention = _latex_rows(report_tables.attention_table(option2, variant))
    grid = _latex_rows(report_tables.lambda_grid(option2, variant))
    two = _latex_rows(report_tables.option2_2x2(option2, variant))
    ablation_rows = _latex_rows(report_tables.ablation_table(ablation, variant))
    sensitivity = _latex_rows(report_tables.sensitivity_table(tables, runs, variant))
    arms = {arm for arm, value in missing if value in (0.0, selection.MAIN_LAMBDA)}
    assert {arm for arm in (*selection.ARMS, "unsupervised") if set(attention[arm][1:]) == {dash}} == arms
    for arm, column in (("as_run", 2), ("proposed", 3)):
        assert (main["macro_f1"][column] == dash) == (arm in arms), arm
    assert {key for key, cells in grid.items() if set(cells[2:]) == {dash}} == {
        f"{arm}:{report_tables.lam(value)}" for arm, value in missing if arm in selection.LAMBDA_ARMS}
    assert {key for key, cells in two.items() if key.startswith("arm:") and set(cells[3:]) == {dash}} == {
        f"arm:{arm}" for arm in arms - {"unsupervised"}}
    assert (ablation_rows["macro_f1"][4] == dash) == bool(arms & {"as_run", "unsupervised"})
    conditional = STAGE_CONDITIONAL.get(stage, "whole")
    for metric, classes in report_tables.MAIN_METRICS:  # the conditional block: as_run, proposed, their difference
        as_run, proposed, diff = main[metric][6:9]
        if conditional == "not run":
            assert {as_run, proposed, diff} == {dash}, metric
        else:  # without opt2_bert_best, proposed has no two-class run at lambda* = 10 (as_run's are R2's)
            assert as_run != dash and (proposed == diff == dash) == (conditional == "partial" and classes == 2), metric
    cond = {(metric, kind): sensitivity[f"{metric}:{kind}"][3] for metric in report_tables.SENSITIVITY_METRICS
            for kind in ("welch", "seed")}
    if conditional == "whole":  # the two arms' macro-F1 differ seed by seed
        assert cond["macro_f1", "welch"] != dash and cond["macro_f1", "seed"] != dash
    else:  # not run, or proposed's lone run at lambda*: no seeds to pair, no spread
        assert set(cond.values()) == {dash}, cond
    assert bool({name for name in names if name.startswith("bertCond") and "Seed" in name}) == (conditional == "whole")
    if conditional == "partial":  # each arm's three-class rows and their difference; the main comparison as before
        assert sensitivity["macro_f1:diff"][3] != dash and sensitivity["macro_f1:seed"][2] != dash
        assert {"bertCondMacroFOneDiff", "bertMainMacroFOneSeedLo", "bertMainMacroFOneSeedHi"} <= names


def test_a_runs_root_that_is_no_directory_is_refused_by_the_error_analysis(made_up, tmp_path, capsys):
    """A mistyped path of a long ``--runs`` list would drop its runs silently: ``scripts/error_analysis.py`` refuses
    every root that is not an existing directory (``report.check_roots``), naming each, in one line with exit code 1,
    before it reads anything, and writes nothing."""
    runs, out = tmp_path / "runs", tmp_path / "out"
    made_up.run(runs, _baseline("birnn_attn", 3, 42))  # a run of Table 5: the other roots are what is wrong
    (tmp_path / "notes.txt").write_text("a file, not a folder of runs\n", encoding="utf8")
    wrong = [tmp_path / "results" / "r1", tmp_path / "notes.txt"]
    report.check_roots([runs])
    with pytest.raises(ValueError, match="no existing directory") as refusal:
        report.check_roots([runs, *wrong])
    assert all(str(path) in str(refusal.value) for path in wrong) and str(runs) + "," not in str(refusal.value)
    error_analysis = _script("error_analysis")
    assert error_analysis.main(["--runs", str(runs), *map(str, wrong), "--out", str(out)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error_analysis.py: error: --runs names ") and err.count("\n") == 1, err
    assert all(str(path) in err for path in wrong), err
    assert not out.exists()


def test_the_registered_subsets_must_have_their_registered_size(made_up, monkeypatch):
    assert analysis_tables.registered_subsets() == {
        "no_rt_url": frozenset(made_up.no_rt_url),
        "no_near_duplicates": frozenset(p.post_id for p in made_up.tweets) - set(made_up.near)}
    monkeypatch.setattr(analysis_tables, "N_NO_RT_URL", len(made_up.no_rt_url) + 1)
    with pytest.raises(ValueError, match="rt"):
        analysis_tables.registered_subsets()


@pytest.mark.data("davidson_word_cache")
def test_the_registered_subsets_of_the_real_davidson_cache():
    subsets = analysis_tables.registered_subsets()
    assert len(subsets["no_rt_url"]) == 1592 and len(subsets["no_near_duplicates"]) == 2475 - 27


def _row(post_id):
    return int(post_id.rpartition("_")[2])


def test_the_ids_of_the_subset_without_rt_or_url_are_written_from_the_cache_and_read_back(made_up, tmp_path):
    """``no_rt_url_text`` writes the subset's ids from the Davidson word cache, in the order of their row, as JSON with
    LF line ends; ``no_rt_url_ids`` reads them back, and refuses a list that is not the registered subset's."""
    text = analysis_tables.no_rt_url_text()
    record = json.loads(text)
    assert text.endswith("\n") and "\r" not in text and record["n"] == len(record["ids"]) == len(made_up.no_rt_url)
    assert record["ids"] == sorted(made_up.no_rt_url, key=_row) and {"what", "rule", "source"} <= set(record)
    path = tmp_path / "ids.json"
    path.write_text(text, encoding="utf8")
    assert analysis_tables.no_rt_url_ids(path) == frozenset(made_up.no_rt_url)
    for wrong in ({**record, "n": record["n"] + 1}, {**record, "ids": record["ids"][1:], "n": record["n"] - 1},
                  {**record, "ids": [record["ids"][0], *record["ids"][:-1]]}):
        path.write_text(json.dumps(wrong), encoding="utf8")
        with pytest.raises(ValueError, match="registered subset without RT/URL"):
            analysis_tables.no_rt_url_ids(path)


def test_the_committed_ids_of_the_subset_without_rt_or_url_are_its_registered_tweets_in_row_order():
    """``NO_RT_URL_FILE``, read without the data: the registered number of Davidson tweet ids (``davidson_<row>``),
    each once and in the order of their row, as ``no_rt_url_text`` writes them."""
    text = analysis_tables.NO_RT_URL_FILE.read_text(encoding="utf8")
    ids = json.loads(text)["ids"]
    assert analysis_tables.no_rt_url_ids() == frozenset(ids) and len(ids) == analysis_tables.N_NO_RT_URL
    assert all(re.fullmatch(r"davidson_\d+", post_id) for post_id in ids) and ids == sorted(ids, key=_row)
    assert text == json.dumps(json.loads(text), indent=2) + "\n"


@pytest.mark.data("davidson_word_cache")
def test_the_committed_ids_of_the_subset_without_rt_or_url_are_those_of_the_real_davidson_cache():
    assert analysis_tables.NO_RT_URL_FILE.read_text(encoding="utf8") == analysis_tables.no_rt_url_text()


def test_a_run_s_macro_f1_on_the_subset_without_rt_or_url_is_hx_table_s(made_up, tmp_path):
    """``subset_macro_f1`` scores a three-class run on a subset from its per-tweet Davidson file and the subset's ids:
    the value of ``hx table``'s row of that subset, which counts the subset in the Davidson word cache; None without the
    file, and ``ValueError`` for a file that lacks a tweet of the subset."""
    runs = tmp_path / "runs"
    run = made_up.run(runs, _arm("birnn_hatexplain", "proposed"))
    frame = _build(runs)["davidson"].frame
    row = frame[(frame.variant == "birnn_hatexplain") & (frame.arm == "proposed") & (frame.subset == "no_rt_url")
                & (frame.metric == "davidson_macro_f1")]
    ids = analysis_tables.no_rt_url_ids()
    found = analysis_tables.collect(runs)[analysis_tables.Group("birnn_hatexplain", "proposed", 100.0, 3)]
    assert len(row) == 1 and analysis_tables.subset_macro_f1(found[0], ids) == pytest.approx(row.value.iloc[0],
                                                                                               abs=1e-12)
    lines = paired.read_jsonl(run / crossdata.CROSS_PREDICTIONS)
    _write_jsonl(run / crossdata.CROSS_PREDICTIONS, [line for line in lines if line["post_id"] != min(ids)])
    with pytest.raises(ValueError, match="lacks 1 of the"):
        analysis_tables.subset_macro_f1(analysis_tables.collect(runs)[found[0].group][0], ids)
    (run / crossdata.CROSS_PREDICTIONS).unlink()
    assert analysis_tables.subset_macro_f1(analysis_tables.collect(runs)[found[0].group][0], ids) is None


def test_the_macro_f1_on_a_subset_refuses_a_run_that_is_not_three_class(made_up, tmp_path):
    """On a two-class run ``subset_macro_f1`` would score a two-column argmax against three labels: it names the run
    in a ``ValueError`` instead."""
    runs = tmp_path / "runs"
    run = made_up.run(runs, _arm("birnn_hatexplain", "proposed", nc=2))
    found = analysis_tables.collect(runs)[analysis_tables.Group("birnn_hatexplain", "proposed", 100.0, 2)]
    with pytest.raises(ValueError, match=re.escape(run.name) + ".*three-class"):
        analysis_tables.subset_macro_f1(found[0], analysis_tables.no_rt_url_ids())


# --- hx table -------------------------------------------------------------------------------------

NEW_FILES = ("option2.md", "option2.csv", "ablation.md", "ablation.csv", "davidson.md", "davidson.csv")


def test_hx_table_writes_the_new_tables_beside_table_5(made_up, tmp_path, capsys):
    runs, out = tmp_path / "runs", tmp_path / "out"
    made_up.run(runs, _baseline("birnn_attn", 3, 42))  # a run of Table 5
    _main_runs(made_up, runs, classes=(3,))
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert printed.splitlines()[-1].startswith("4 runs -> ")  # still Table 5's count: birnn_attn and as_run (= R1)
    for name in (*NEW_FILES, "table5_reproduction.md", "runs.csv"):
        assert (out / name).is_file() and str(out / name) in printed, name
        raw = (out / name).read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n"), name
    assert list(_csv(out / "option2.csv").columns) == list(analysis_tables.CSV_COLUMNS)


def _written(out):
    return {path.name: path.read_bytes() for path in out.iterdir()}


def _losses(out, *roots):
    """What a rebuild from ``roots`` would lose of the phase-2 tables in ``out``, by CSV file (``hx table``'s guard)."""
    return analysis_tables.table_losses(analysis_tables.kept_tables(out), _build(*roots), out)


def _lost(losses, name="option2.csv", **key):
    """What each row of ``losses[name]`` whose key holds ``key`` would lose."""
    return [row.lost for row in losses.get(name, []) if all(row.key[column] == value for column, value in key.items())]


REFUSAL_END = ("nothing written. Name every directory that holds their runs in --runs, with their per-post files and "
               "the data directory's caches, or pass --force to write the tables anyway")


def _kept(folder, rows):
    """``rows`` (``analysis_tables._csv``) as ``hx table`` writes them into ``folder`` (its ``option2.csv``), read
    back as its guard reads a CSV kept in ``--out``."""
    analysis_tables.write({name: analysis_tables.Table("", analysis_tables._frame(rows if name == "option2" else []))
                           for name in analysis_tables.TABLE_NAMES}, folder)
    return analysis_tables.read_kept(folder / "option2.csv", analysis_tables.CSV_COLUMNS, "hx table")


def test_a_rebuild_loses_a_row_that_it_drops_or_leaves_without_its_value_interval_label_or_runs(tmp_path):
    group = analysis_tables.Group("birnn_hatexplain", "proposed", 100.0, 3)

    def arm(metric, values, **extra):
        return analysis_tables._group_csv("main", group, metric, values, **extra)

    def contrast(metric, **extra):
        return analysis_tables._csv("main", variant="birnn_hatexplain", num_classes=3, contrast="proposed-as_run",
                                    metric=metric, **extra)

    not_run = analysis_tables._csv("2x2", variant="birnn_hatexplain", num_classes=3, contrast="b1_main",
                                   metric="macro_f1", note=analysis_tables.NOT_RUN)  # holds nothing
    kept = [arm("acc", [0.6, 0.7, 0.8]), arm("macro_f1", [0.5, 0.6, 0.7]), arm("auroc", [0.7, 0.8, 0.9]),
            contrast("acc", value=0.01, lo=-0.01, hi=0.03, ci="paired_bootstrap"),
            contrast("verdict", verdict="cải thiện", reason="đạt §4.4"), not_run,
            arm("token_f1", [0.2, 0.3, 0.4]), arm("auprc", [0.4, 0.5, 0.6])]
    built = [arm("acc", [0.6]),  # fewer runs
             arm("macro_f1", [], note=analysis_tables.NOT_RUN),  # no value: no run left
             contrast("acc", value=0.02),  # the value, without its interval
             contrast("verdict", note="– (cần 3 seed mỗi bên, có 3/1)"),  # no label
             arm("token_f1", [0.3, 0.3, 0.3]),  # another value on as many runs: nothing lost
             arm("auprc", [0.4, 0.5, 0.6, 0.7]),  # more runs: nothing lost
             arm("iou_f1", [0.2, 0.2, 0.2])]  # a new row, and auroc's and the 2x2 row are gone
    lost = analysis_tables.lost_rows(_kept(tmp_path, kept), analysis_tables._frame(built), analysis_tables.CSV_COLUMNS)
    assert [(row.key["metric"], row.key["contrast"], row.lost) for row in lost] == [
        ("acc", None, ("n 3 → 1",)),
        ("macro_f1", None, ("value", "n 3 → 0")),
        ("auroc", None, ("missing (value, n 3)",)),
        ("acc", "proposed-as_run", ("CI",)),
        ("verdict", "proposed-as_run", ("verdict cải thiện → – (cần 3 seed mỗi bên, có 3/1)",)),
    ]  # the 2x2 row held nothing: it is no loss
    assert lost[0].key == {"section": "main", "variant": "birnn_hatexplain", "arm": "proposed", "att_lambda": 100.0,
                           "num_classes": 3, "trained_on": "hatexplain", "subset": None, "contrast": None,
                           "metric": "acc"}
    assert analysis_tables.row_name(lost[0].key) == "[main] birnn_hatexplain proposed (λ=100), 3 classes, acc"
    assert analysis_tables.row_name(lost[3].key) == "[main] birnn_hatexplain, 3 classes, contrast proposed-as_run, acc"
    # the same table again loses nothing, and neither does a table that only adds rows
    assert analysis_tables.lost_rows(_kept(tmp_path, kept), analysis_tables._frame(kept),
                                     analysis_tables.CSV_COLUMNS) == []
    assert analysis_tables.lost_rows(_kept(tmp_path, kept), analysis_tables._frame([*kept, arm("iou_f1", [0.2])]),
                                     analysis_tables.CSV_COLUMNS) == []


def test_a_table_that_holds_a_key_in_more_than_one_row_is_never_compared(tmp_path):
    group = analysis_tables.Group("birnn_hatexplain", "proposed", 100.0, 3)
    rows = [analysis_tables._group_csv("main", group, metric, [0.6, 0.7, 0.8]) for metric in ("acc", "macro_f1",
                                                                                               "auroc")]
    kept, twice = _kept(tmp_path, rows), analysis_tables._frame([*rows, rows[2], rows[1], rows[2]])
    # two keys in more than one row; the first of them in the table's order is macro_f1's
    held_twice = ("2 keys in more than one row, where a table has one row per key; the first: [main] birnn_hatexplain "
                  "proposed (λ=100), 3 classes, macro_f1")
    with pytest.raises(ValueError) as refused:  # a build that writes a key twice (a layout change): it fails loudly
        analysis_tables.lost_rows(kept, twice, analysis_tables.CSV_COLUMNS)
    assert str(refused.value) == f"the new table holds {held_twice}"
    with pytest.raises(ValueError) as refused:  # one row of each key would be compared, the other left unseen
        analysis_tables.lost_rows(kept, twice, analysis_tables.CSV_COLUMNS, path=tmp_path / "option2.csv")
    assert str(refused.value) == f"the new option2.csv holds {held_twice}"
    with pytest.raises(ValueError) as refused:  # a table kept in --out: named by its file
        analysis_tables.lost_rows(twice, kept, analysis_tables.CSV_COLUMNS, path=tmp_path / "option2.csv")
    assert str(refused.value) == f"{tmp_path / 'option2.csv'} holds {held_twice}"
    assert analysis_tables.lost_rows(kept, kept, analysis_tables.CSV_COLUMNS, path=tmp_path / "option2.csv") == []


def test_a_refusal_counts_the_rows_that_would_lose_something_and_names_the_first_ten():
    key = dict(zip(analysis_tables.KEY_COLUMNS, ("main", "birnn_hatexplain", "proposed", 100.0, 3, "hatexplain",
                                                 None, None, "acc")))
    losses = {"option2.csv": [analysis_tables.LostRow({**key, "metric": f"m{i}"}, ("value",)) for i in range(7)],
              "davidson.csv": [analysis_tables.LostRow({**key, "section": "davidson", "subset": "all",
                                                        "metric": f"d{i}"}, ("n 3 → 1", "CI")) for i in range(5)]}
    text = analysis_tables.describe_losses(losses)
    assert text.startswith("12 rows would lose something (option2.csv 7, davidson.csv 5); the first 10: option2.csv "
                           "[main] birnn_hatexplain proposed (λ=100), 3 classes, m0: value; option2.csv [main] ")
    assert text.count("option2.csv [main]") == 7 and text.count("davidson.csv [davidson]") == 3
    assert text.endswith("; davidson.csv [davidson] birnn_hatexplain proposed (λ=100), 3 classes, subset all, d2: "
                         "n 3 → 1, CI")
    assert analysis_tables.describe_losses({"per_class.csv": losses["option2.csv"][:1]}) == (
        "1 row would lose something: per_class.csv [main] birnn_hatexplain proposed (λ=100), 3 classes, m0: value")


def test_hx_table_refuses_a_rebuild_that_would_leave_a_group_without_its_runs(made_up, tmp_path):
    runs, aside, out = tmp_path / "runs", tmp_path / "aside", tmp_path / "out"
    made_up.run(runs, _baseline("birnn_attn", 3, 42))  # a run of Table 5
    _main_runs(made_up, runs, classes=(3,))
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0  # a first build: no CSV to keep
    before = _written(out)
    aside.mkdir()
    for seed in SEEDS:  # proposed is no run of Table 5: runs.csv does not list it
        run_id = _arm("birnn_hatexplain", "proposed", seed=seed).run_id
        (runs / run_id).rename(aside / run_id)
    with pytest.raises(SystemExit, match="^hx table: error: ") as refusal:
        cli.main(["table", "--runs", str(runs), "--out", str(out)])
    message = str(refusal.value)
    losses = _losses(out, runs)
    assert list(losses) == ["option2.csv", "davidson.csv"]  # ablation.csv keeps every row: as_run keeps its runs
    n_option2, n_davidson = len(losses["option2.csv"]), len(losses["davidson.csv"])
    assert message.startswith(
        f"hx table: error: built from the runs in {runs}, the phase-2 tables would lose part of what the tables in "
        f"{out} record: {n_option2 + n_davidson} rows would lose something (option2.csv {n_option2}, davidson.csv "
        f"{n_davidson}); the first 10: option2.csv [main] birnn_hatexplain proposed (λ=100), 3 classes, acc: value, "
        "n 3 → 0; option2.csv [main] birnn_hatexplain, 3 classes, contrast proposed-as_run, acc: value, CI; ")
    assert message.endswith(REFUSAL_END) and "birnn_hatexplain as_run" not in message  # as_run keeps its runs
    # the rows after the first ten are guarded as well: the decision, and proposed's rows of davidson.csv
    assert _lost(losses, section="main", metric="verdict") == [("verdict cải thiện → – (chưa chạy)",)]
    assert _lost(losses, "davidson.csv", arm="proposed", subset="all", metric="davidson_macro_f1") == [
        ("missing (value, n 3)",)]
    assert _written(out) == before  # not a byte written
    assert cli.main(["table", "--runs", str(runs), str(aside), "--out", str(out)]) == 0  # every group's runs
    assert _written(out) == before
    assert cli.main(["table", "--runs", str(runs), "--out", str(out), "--force"]) == 0  # forced: written as asked
    option2 = _csv(out / "option2.csv")
    assert set(option2[(option2.section == "main") & (option2.arm == "proposed")].note) == {analysis_tables.NOT_RUN}
    # a first build passes: --out holds Table 5's files but no phase-2 CSV (results/ before the phase-2 tables)
    first = tmp_path / "first"
    first.mkdir()
    for name in ("table5_reproduction.md", "table5_reproduction.csv", "runs.md", "runs.csv"):
        (first / name).write_bytes(before[name])
    assert cli.main(["table", "--runs", str(runs), "--out", str(first)]) == 0
    assert set(NEW_FILES) <= set(_written(first))


def test_hx_table_refuses_a_rebuild_that_would_rest_a_group_on_fewer_runs(made_up, tmp_path):
    runs, aside, out = tmp_path / "runs", tmp_path / "aside", tmp_path / "out"
    made_up.run(runs, _baseline("birnn_attn", 3, 42))  # a run of Table 5
    _main_runs(made_up, runs, classes=(3,))
    aside.mkdir()
    for seed in (43, 44):  # a second root holds seeds 43 and 44 of proposed (say, the runs of a second session)
        run_id = _arm("birnn_hatexplain", "proposed", seed=seed).run_id
        (runs / run_id).rename(aside / run_id)
    assert cli.main(["table", "--runs", str(runs), str(aside), "--out", str(out)]) == 0  # a first build: no CSV yet
    before = _written(out)
    with pytest.raises(SystemExit, match="^hx table: error: ") as refusal:  # the second root left out
        cli.main(["table", "--runs", str(runs), "--out", str(out)])
    message = str(refusal.value)
    assert ("; the first 10: option2.csv [main] birnn_hatexplain proposed (λ=100), 3 classes, acc: n 3 → 1; "
            "option2.csv [main] birnn_hatexplain proposed (λ=100), 3 classes, macro_f1: n 3 → 1; ") in message
    assert message.endswith(REFUSAL_END) and "birnn_hatexplain as_run" not in message  # as_run keeps its runs
    losses = _losses(out, runs)
    assert list(losses) == ["option2.csv", "davidson.csv"]  # the group keeps one run of three in both
    # the decision, which rests on 3 seeds a side, would lose its label; Welch's interval needs 2 runs a side
    assert _lost(losses, section="main", metric="verdict") == [("verdict cải thiện → – (cần 3 seed mỗi bên, có 3/1)",)]
    assert _lost(losses, section="main", contrast="proposed-as_run", metric="auroc") == [("CI",)]
    assert _lost(losses, "davidson.csv", arm="proposed", subset="all", metric="davidson_macro_f1") == [("n 3 → 1",)]
    assert _written(out) == before  # not a byte written
    assert cli.main(["table", "--runs", str(runs), str(aside), "--out", str(out)]) == 0  # every root again
    assert _written(out) == before
    assert cli.main(["table", "--runs", str(runs), "--out", str(out), "--force"]) == 0  # forced: written as asked
    option2 = _csv(out / "option2.csv")
    proposed = (option2.section == "2x2") & (option2.variant == "birnn_hatexplain") & (option2.arm == "proposed")
    assert set(option2[proposed].n) == {1}


def test_hx_table_refuses_a_rebuild_whose_runs_lost_their_per_post_files(made_up, tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    made_up.run(runs, _baseline("birnn_attn", 3, 42))  # a run of Table 5
    for seed in SEEDS:  # the four arms, so that the 2x2 effects are there too
        for arm, focus in (("as_run", 0.0), ("b1_only", 0.05), ("b2_only", 0.6), ("proposed", 0.65)):
            made_up.run(runs, _arm("birnn_hatexplain", arm, seed=seed), focus=focus)
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0
    before = _written(out)
    for seed in SEEDS:  # as_run's per-post predictions are gone, its summaries stay: no paired interval of macro-F1
        (runs / _arm("birnn_hatexplain", "as_run", seed=seed).run_id / train.PREDICTIONS_FILE).unlink()
    losses = _losses(out, runs)
    assert [(row.key["section"], row.key["contrast"], row.key["metric"], row.lost)
            for row in losses["option2.csv"]] == [
        ("main", "proposed-as_run", "acc", ("CI",)),
        ("main", "proposed-as_run", "macro_f1", ("CI",)),
        ("main", "proposed-as_run", "verdict", ("verdict cải thiện → – (thiếu tệp theo bài cho CI ghép cặp)",)),
        *(("2x2", key, "macro_f1", ("value", "CI"))  # every effect with as_run in it
          for key in ("b1_main", "b2_main", "interaction", "b1_at_tau1", "b2_with_faithful")),
    ]
    assert list(losses) == ["option2.csv"]  # every group keeps its runs
    with pytest.raises(SystemExit, match="^hx table: error: ") as refusal:
        cli.main(["table", "--runs", str(runs), "--out", str(out)])
    message = str(refusal.value)
    assert ("record: 8 rows would lose something: option2.csv [main] birnn_hatexplain, 3 classes, contrast "
            "proposed-as_run, acc: CI; ") in message  # fewer than ten: every one is named
    assert ("; option2.csv [main] birnn_hatexplain, 3 classes, contrast proposed-as_run, verdict: verdict cải thiện → "
            "– (thiếu tệp theo bài cho CI ghép cặp); option2.csv [2x2] birnn_hatexplain, 3 classes, contrast b1_main, "
            "macro_f1: value, CI; ") in message
    assert message.endswith(REFUSAL_END)
    assert _written(out) == before
    assert cli.main(["table", "--runs", str(runs), "--out", str(out), "--force"]) == 0
    assert _decision_rows(analysis_tables.Table("", _csv(out / "option2.csv"))).verdict.isna().all()


def test_hx_table_refuses_a_rebuild_whose_runs_lack_their_davidson_evaluation(made_up, tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    for seed in SEEDS:  # runs of Table 5, each with its cross-dataset evaluation
        made_up.run(runs, _baseline("birnn_attn", 3, seed))
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0
    before = _written(out)
    for run in runs.iterdir():  # copies kept without davidson_eval.json, as R1's were before Task 14
        (run / crossdata.CROSS_FILE).unlink()
    with pytest.raises(SystemExit, match="^hx table: error: ") as refusal:
        cli.main(["table", "--runs", str(runs), "--out", str(out)])
    message = str(refusal.value)
    assert ("davidson.csv [davidson] birnn_attn, 3 classes, subset all, davidson_macro_f1: missing (value, n 3)"
            in message)
    assert message.endswith(REFUSAL_END)
    losses = _losses(out, runs)
    assert list(losses) == ["davidson.csv"]
    # the HateXplain-test macro-F1 keeps its runs; the subset without rt/<url> needs the evaluation
    assert _lost(losses, "davidson.csv", subset="all", metric="hatexplain_macro_f1") == []
    assert _lost(losses, "davidson.csv", subset="no_rt_url", metric="hatexplain_macro_f1") == [
        ("missing (value, n 3)",)]
    assert _written(out) == before
    assert davidson.build_command() not in message  # the Davidson word cache is there: the evaluation is missing


def test_a_refusal_for_the_rows_of_the_davidson_subsets_names_the_command_that_builds_their_cache(made_up, tmp_path):
    """The registered Davidson subsets are counted in the Davidson word cache: a rebuild without it would lose their
    rows, and the refusal names the cache and the command that builds it (``davidson.build_command``)."""
    runs, out = tmp_path / "runs", tmp_path / "out"
    made_up.run(runs, _baseline("birnn_attn", 3, 42))
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0
    before = _written(out)
    davidson.cache_path("word").unlink()
    with pytest.raises(SystemExit, match="^hx table: error: ") as refusal:
        cli.main(["table", "--runs", str(runs), "--out", str(out)])
    message = str(refusal.value)
    assert "subset no_rt_url" in message and message.endswith(REFUSAL_END), message
    assert f"{davidson.cache_path('word')}" in message and davidson.build_command() in message, message
    assert _written(out) == before


def test_hx_table_refuses_a_rebuild_that_would_lose_the_conditional_contrast(made_up, tmp_path):
    roots, aside, out = [tmp_path / "main", tmp_path / "grid"], tmp_path / "aside", tmp_path / "out"
    val = {"as_run": {1.0: 0.60, 10.0: 0.61, 100.0: 0.62}, "proposed": {1.0: 0.58, 10.0: 0.66, 100.0: 0.61}}
    _grid(made_up, roots, "birnn_hatexplain", val)
    for seed in SEEDS:  # the conditional runs of proposed at lambda* 10 (its seed-42 3-class run is the grid's)
        for nc in (3, 2):
            if (seed, nc) != (42, 3):
                made_up.run(roots[1], _arm("birnn_hatexplain", "proposed", 10.0, nc, seed), focus=0.6)
    made_up.run(roots[0], _baseline("birnn_attn", 3, 42))  # a run of Table 5
    assert cli.main(["table", "--runs", *map(str, roots), "--out", str(out)]) == 0
    before = _written(out)
    aside.mkdir()
    run_id = _arm("birnn_hatexplain", "as_run", 1.0).run_id  # a run of the grid: lambda* can no longer be recomputed
    (roots[1] / run_id).rename(aside / run_id)
    losses = _losses(out, *roots)
    conditional = [row for row in losses["option2.csv"] if row.key["section"] == "conditional"]
    assert {row.key["metric"] for row in conditional} >= {"macro_f1", "token_f1", "auprc", "verdict"}
    assert all(row.lost[0].startswith("missing (") for row in conditional)  # the block is not run any more
    assert _lost(losses, section="conditional", contrast="conditional", metric="token_f1") == [
        ("missing (value, CI)",)]
    with pytest.raises(SystemExit, match="^hx table: error: ") as refusal:
        cli.main(["table", "--runs", *map(str, roots), "--out", str(out)])
    assert str(refusal.value).endswith(REFUSAL_END) and _written(out) == before


def test_hx_table_passes_the_same_rebuild_and_one_that_adds_a_group(made_up, tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    made_up.run(runs, _baseline("birnn_attn", 3, 42))  # a run of Table 5
    _main_runs(made_up, runs, classes=(3,))
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0
    first = _written(out)
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0  # the same rebuild: the same bytes
    assert _written(out) == first
    for seed in SEEDS:  # a group of new runs: b1_only
        made_up.run(runs, _arm("birnn_hatexplain", "b1_only", seed=seed), focus=0.05)
    assert _losses(out, runs) == {}
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0
    option2 = _csv(out / "option2.csv")
    b1_only = (option2.section == "2x2") & (option2.variant == "birnn_hatexplain") & (option2.arm == "b1_only")
    assert set(option2[b1_only].n) == {3}


def test_hx_table_keeps_table_5_s_own_guard_first(made_up, tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    made_up.run(runs, _baseline("birnn_attn", 3, 42))
    _main_runs(made_up, runs, classes=(3,))
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0
    before = _written(out)
    run_ids = [_arm("birnn_hatexplain", "as_run", seed=seed).run_id for seed in SEEDS]  # R1's runs: Table 5's too
    for run_id in run_ids:
        (runs / run_id / train.RESULT_FILE).unlink()
    # both guards would refuse: Table 5 lacks three of its runs, and option2 would show its as_run rows without runs
    main = _lost(_losses(out, runs), section="main", arm="as_run")
    assert main and set(main) == {("value", "n 3 → 0")}
    with pytest.raises(SystemExit, match="^hx table: error: ") as refusal:
        cli.main(["table", "--runs", str(runs), "--out", str(out)])
    message = str(refusal.value)
    assert f"lack 3 of the 4 that {out / 'runs.csv'} lists (missing: {', '.join(sorted(run_ids))})" in message
    assert "phase-2 tables" not in message  # Table 5's own guard speaks first
    assert _written(out) == before


def test_hx_table_prints_a_lambda_on_a_narrow_console_without_failing(made_up, tmp_path):
    """A piped Windows console is cp1252: the label of a run left out (λ, Vietnamese) prints escaped, never fatal."""
    runs, out = tmp_path / "runs", tmp_path / "out"
    # without a Davidson evaluation: the subprocess reads the registered subset sizes, not this fixture's
    made_up.run(runs, _baseline("birnn_attn", 3, 42), davidson=False)  # a run of Table 5
    edited = made_up.run(runs, replace(_arm("birnn_hatexplain", "proposed"), hidden_size=128),
                         davidson=False)  # left out of option2: λ in its group's label
    done = subprocess.run([sys.executable, "-m", "hxrepro.cli", "table", "--runs", str(runs), "--out", str(out)],
                          capture_output=True, env={**os.environ, "PYTHONIOENCODING": "cp1252"}, timeout=600)
    stdout, stderr = done.stdout.decode("cp1252"), done.stderr.decode("cp1252")
    assert done.returncode == 0 and "Traceback" not in stderr, stderr
    assert f"skipped {edited}: its config is not the planned one of birnn_hatexplain proposed (\\u03bb=100)" in stdout
    assert set(NEW_FILES) <= set(_written(out))


def _one_row_csv(**cells):
    """A phase-2 CSV of one row: every column of ``CSV_COLUMNS`` in its header, the row's cells ``cells`` (the others
    empty)."""
    return (",".join(analysis_tables.CSV_COLUMNS) + "\n"
            + ",".join(str(cells.get(column, "")) for column in analysis_tables.CSV_COLUMNS) + "\n")


DAVIDSON_ROW = {"section": "davidson", "variant": "birnn_attn", "att_lambda": 0.0, "num_classes": 3,
                "trained_on": "hatexplain", "subset": "all", "metric": "davidson_macro_f1", "value": 0.5}


@pytest.mark.parametrize("content", ["", "section,variant\nmain,birnn_hatexplain\n",
                                     'section,variant,arm,att_lambda,num_classes,trained_on,contrast,n\n"main,b\n',
                                     _one_row_csv(**DAVIDSON_ROW, n=3.5),  # no count of runs: pandas' TypeError
                                     _one_row_csv(**DAVIDSON_ROW, n="x")],  # no number at all: its ValueError
                         ids=["empty", "columns missing", "malformed", "n 3.5", "n x"])
def test_hx_table_refuses_a_phase_2_csv_it_cannot_read(made_up, tmp_path, content):
    runs, out = tmp_path / "runs", tmp_path / "out"
    made_up.run(runs, _baseline("birnn_attn", 3, 42))
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0
    (out / "davidson.csv").write_text(content, encoding="utf8")
    before = _written(out)
    with pytest.raises(SystemExit, match="^hx table: error: ") as refusal:
        cli.main(["table", "--runs", str(runs), "--out", str(out)])
    assert str(out / "davidson.csv") in str(refusal.value) and "--force" in str(refusal.value)
    assert _written(out) == before
    assert cli.main(["table", "--runs", str(runs), "--out", str(out), "--force"]) == 0
    assert list(_csv(out / "davidson.csv").columns) == list(analysis_tables.CSV_COLUMNS)


def _never_built(*args):
    pytest.fail("the tables were built before the CSV kept in --out was refused")


def test_hx_table_refuses_a_kept_csv_that_holds_a_key_in_more_than_one_row(made_up, tmp_path, monkeypatch):
    runs, out = tmp_path / "runs", tmp_path / "out"
    made_up.run(runs, _baseline("birnn_attn", 3, 42))  # a run of Table 5
    _main_runs(made_up, runs, classes=(3,))
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0
    lines = (out / "option2.csv").read_bytes().splitlines(keepends=True)
    proposed = [line for line in lines if line.startswith(b"main,birnn_hatexplain,proposed,100.0,3,hatexplain,,,acc,")]
    assert len(proposed) == 1
    (out / "option2.csv").write_bytes(b"".join([*lines, *proposed]))  # proposed's accuracy twice: say, a bad edit
    before = _written(out)
    # as a CSV it cannot read: refused where it is read, before any table is built, and its rows are never compared
    with monkeypatch.context() as patch, pytest.raises(SystemExit) as refusal:
        patch.setattr(analysis_tables, "build", _never_built)
        cli.main(["table", "--runs", str(runs), "--out", str(out)])
    assert str(refusal.value) == (
        f"hx table: error: {out / 'option2.csv'} holds 1 key in more than one row, where a table has one row per key; "
        "the first: [main] birnn_hatexplain proposed (λ=100), 3 classes, acc; nothing written (pass --force to replace "
        "the tables)")
    assert _written(out) == before  # not a byte written
    assert cli.main(["table", "--runs", str(runs), "--out", str(out), "--force"]) == 0  # forced: written anyway
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0  # one row per key again


def test_hx_table_refuses_a_new_table_that_holds_a_key_in_more_than_one_row_whatever_out_holds_and_force_is(
        made_up, tmp_path, monkeypatch, capsys):
    runs, out = tmp_path / "runs", tmp_path / "out"
    made_up.run(runs, _baseline("birnn_attn", 3, 42))  # a run of Table 5
    _main_runs(made_up, runs, classes=(3,))
    option2 = analysis_tables._option2

    def twice(ctx):  # a fault of the table code, say a layout change: it writes proposed's accuracy twice
        table = option2(ctx)
        frame = table.frame
        row = frame[(frame.section == "main") & (frame.arm == "proposed") & (frame.metric == "acc")]
        assert len(row) == 1
        return analysis_tables.Table(table.markdown, pd.concat([frame, row], ignore_index=True))

    def refused(*force):
        before = _written(out) if out.exists() else None
        capsys.readouterr()
        with monkeypatch.context() as patch:
            patch.setattr(analysis_tables, "_option2", twice)
            assert cli.main(["table", "--runs", str(runs), "--out", str(out), *force]) == 1
        # its own message: no file in --out is at fault, so no --force could help
        assert capsys.readouterr().err == (
            "hx table: error: the new option2.csv holds 1 key in more than one row, where a table has one row per key; "
            "the first: [main] birnn_hatexplain proposed (λ=100), 3 classes, acc; nothing written. This is a fault of "
            "the code that builds option2.csv (hxrepro.analysis_tables), not of a file in --out\n")
        assert (_written(out) if out.exists() else None) == before  # not a byte written, nor the folder made

    for force in ([], ["--force"]):  # a first build: no CSV kept in --out, so none to compare with
        refused(*force)
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0  # the table code as it is
    for force in ([], ["--force"]):  # beside the tables kept in --out
        refused(*force)


def test_hx_table_writes_nothing_when_a_record_contradicts_the_grid(made_up, tmp_path, capsys):
    roots = [tmp_path / "main", tmp_path / "grid"]
    val = {"as_run": {1.0: 0.60, 10.0: 0.61, 100.0: 0.62}, "proposed": {1.0: 0.58, 10.0: 0.66, 100.0: 0.61}}
    _grid(made_up, roots, "birnn_hatexplain", val)
    made_up.run(roots[0], _baseline("birnn_attn", 3, 42))
    out = tmp_path / "out"
    assert cli.main(["table", "--runs", *map(str, roots), "--out", str(out)]) == 0
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    _record(roots[0], "birnn_hatexplain", {"as_run": 100.0, "proposed": 1.0})
    assert cli.main(["table", "--runs", *map(str, roots), "--out", str(out)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("hx table: error: ") and "lambda_selection.json" in err
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before  # not a byte written
