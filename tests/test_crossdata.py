"""Cross-dataset evaluation on Davidson et al. (2017): ``crossdata`` and ``hx crosseval``.

The data directory is made up in a temporary folder: a HateXplain word cache and Davidson word and BERT caches of
made-up words (``w*`` in both datasets, ``x*`` in Davidson only) or ids, never a real post or tweet. GloVe is replaced
by random vectors (words ending in 9 have none, so ``unk`` joins every vocabulary, as with GloVe) and the models are
tiny and randomly initialised, so no data file, checkpoint or GloVe archive is needed.
"""
import json
import zlib
from dataclasses import asdict

import numpy as np
import pytest
import torch
from sklearn.metrics import precision_recall_fscore_support

from hxrepro import cli, paths, train
from hxrepro.config import TrainConfig
from hxrepro.data import align, davidson, glove
from hxrepro.data.align import AlignedPost
from hxrepro.data.batching import LABELS, Example
from hxrepro.data.vocab import encode
from hxrepro.evaluate import crossdata, eraser, explain
from hxrepro.evaluate.performance import performance, performance_ci
from hxrepro.models.factory import build_model

SPLITS = ("train", "val", "test")
N_PER_SPLIT = 30  # posts of every split of every made-up cache
BERT_VOCAB = 200  # ids of the tiny BERT; 101/102 are [CLS]/[SEP]
EVERY_KEY = {"run_id", "trained_on", "note", "data", "env", "n_test", "three_class", "binary", "faithfulness",
             "oov_rate"}


@pytest.fixture(autouse=True)
def _quick_cis(monkeypatch):
    """An evaluation's CIs take 1,000 bootstrap resamples (seconds); the tests take 20."""
    monkeypatch.setattr("hxrepro.evaluate.performance.CI_RESAMPLES", 20)


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


def _vectors(words):
    """GloVe stand-in: a fixed random vector for ``unk`` and every word of ``words`` but those ending in 9."""
    return {word: np.random.default_rng(zlib.crc32(word.encode())).normal(size=300).astype(np.float32)
            for word in [*words, "unk"] if not word.endswith("9")}


def _hatexplain_posts(rng):
    """Posts of every split, the three labels in turn; a toxic post has 3 rationales on its first word (paper-mode
    ground truth needs one)."""
    posts = []
    for i in range(3 * N_PER_SPLIT):
        label3 = LABELS[3][i % 3]
        tokens = tuple(f"w{k}" for k in rng.integers(0, 20, int(rng.integers(3, 12))))
        mask = tuple(int(label3 != "normal" and j == 0) for j in range(len(tokens)))
        posts.append(AlignedPost(f"hx_{i}", SPLITS[i // N_PER_SPLIT], label3, davidson.LABEL2[label3], tokens,
                                 (mask,) * 3, 0 if label3 == "normal" else 3))
    return posts


def _davidson_posts(rng, mode):
    """Tweets of every split, the three labels in turn, 2 to 11 words (or ids within [CLS] ... [SEP]), no rationale;
    a last tweet in no split stands for one left out of test."""
    posts = []
    for i in range(3 * N_PER_SPLIT + 1):
        label3 = LABELS[3][i % 3]
        draws = rng.integers(0, 30, int(rng.integers(2, 12)))
        if mode == "word":
            tokens = tuple(f"w{k}" if k < 20 else f"x{k - 20}" for k in draws)
        else:
            tokens = (101, *(103 + int(k) for k in draws), 102)
        split = SPLITS[i // N_PER_SPLIT] if i < 3 * N_PER_SPLIT else ""
        posts.append(AlignedPost(f"davidson_{i}", split, label3, davidson.LABEL2[label3], tokens,
                                 ((0,) * len(tokens),) * 3, 0))
    return posts


@pytest.fixture
def made_up_data(tmp_path, monkeypatch):
    """A data directory of made-up caches and reports (HateXplain: word; Davidson: word and BERT), with
    ``glove.cached_subset`` replaced by ``_vectors``."""
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path / "data"))
    paths.cache_dir().mkdir(parents=True)
    rng = np.random.default_rng(0)
    sha = align.write_cache(paths.cache_dir() / "aligned_word.jsonl.gz", _hatexplain_posts(rng))
    _write_json(paths.cache_dir() / "aligned_word.report.json",
                {"mode": "word", "data_sha256": {"dataset.json": "d" * 64, "post_id_divisions.json": "p" * 64},
                 "cache_sha256": sha})
    for mode in align.MODES:
        sha = align.write_cache(davidson.cache_path(mode), _davidson_posts(rng, mode))
        report = {"mode": mode, "source_sha256": davidson.SHA256, "divisions_sha256": "v" * 64, "cache_sha256": sha}
        if mode == "bert":
            report["tokenizer"] = "google-bert/bert-base-uncased"
        _write_json(davidson._report_path(mode), report)
    monkeypatch.setattr(glove, "cached_subset", _vectors)


def _cfg(**overrides):
    """A tiny BiRNN-Attn configuration, ``overrides`` on top."""
    return TrainConfig(**{"variant": "birnn_attn", "model": "birnn_attn", "learning_rate": 1e-3, "batch_size": 8,
                          "hidden_size": 8, "device": "cpu", **overrides})


def _finished_run(tmp_path, cfg):
    """A run directory of ``cfg`` as training leaves it (``result.json``, with the data it read and its test scores,
    and ``model.pt``), its model randomly initialised on the run's vocabulary; returns the directory, the model and the
    run's ``train.prepare`` data."""
    data = train.prepare(cfg)
    torch.manual_seed(0)
    model = build_model(cfg, data.vocab.embeddings).eval()
    run = tmp_path / "run"
    run.mkdir()
    torch.save(model.state_dict(), run / train.MODEL_FILE)
    test = train.evaluate(model, data.loaders["test"], cfg.num_classes, torch.device("cpu"))
    _write_json(run / train.RESULT_FILE, {"run_id": cfg.run_id, "config": asdict(cfg), "data": data.data_provenance,
                                          "test": test.metrics})
    return run, model, data


def _edit_result(run, edit):
    """Replace the ``result.json`` of ``run`` by ``edit`` of it."""
    path = run / train.RESULT_FILE
    _write_json(path, edit(json.loads(path.read_text(encoding="utf8"))))


def _rows(run):
    """The lines of ``test_predictions_davidson.jsonl``, in file order."""
    return [json.loads(line) for line in (run / crossdata.CROSS_PREDICTIONS).read_text(encoding="utf8").splitlines()]


TWEET_KEYS = {"post_id", "label", "probs"}
TOXIC_TWEET_KEYS = TWEET_KEYS | {"comprehensiveness_drop", "sufficiency_drop", "empty_contrast", "nan_guarded"}


def _check_per_tweet_faithfulness(run, scores, toxic_ids, empty_ids, guarded_ids):
    """Every gold-toxic line holds its two drops and flags, which give the stored means; a normal line holds none."""
    rows = _rows(run)
    for row in rows:
        assert set(row) == (TOXIC_TWEET_KEYS if row["post_id"] in toxic_ids else TWEET_KEYS), row["post_id"]
    toxic = [row for row in rows if row["post_id"] in toxic_ids]
    assert len(toxic) == len(toxic_ids) == scores["faithfulness"]["n_posts"]
    assert [row["post_id"] for row in toxic if row["empty_contrast"]] == empty_ids
    assert [row["post_id"] for row in toxic if row["nan_guarded"]] == guarded_ids
    for name in ("comprehensiveness", "sufficiency"):
        assert abs(np.mean([row[f"{name}_drop"] for row in toxic]) - scores["faithfulness"][name]) <= 1e-12, name
        kept = [row[f"{name}_drop"] for row in toxic if not row["empty_contrast"]]
        assert abs(np.mean(kept) - scores["faithfulness"]["without_empty"][name]) <= 1e-12, name


def _davidson_test(mode="word"):
    return [post for post in davidson.load_cache(mode).values() if post.split == "test"]


def _predictions(run):
    """Post ids, labels and class probabilities of ``test_predictions_davidson.jsonl``, in file order."""
    lines = (run / crossdata.CROSS_PREDICTIONS).read_text(encoding="utf8").splitlines()
    rows = [json.loads(line) for line in lines]
    return [r["post_id"] for r in rows], [r["label"] for r in rows], np.array([r["probs"] for r in rows])


def _performance(labels, probs, num_classes):
    """``performance`` as a result.json holds it: the confusion matrix as nested lists."""
    metrics = performance(labels, probs, num_classes)
    return {**metrics, "confusion": metrics["confusion"].tolist()}


# --- ERASER faithfulness without human rationales -------------------------------------------------

def _by_class(hatespeech, normal, offensive):
    return dict(zip(LABELS[3], (hatespeech, normal, offensive)))


def test_eraser_faithfulness_is_the_drop_of_the_predicted_class_probability():
    records = [  # the predicted class, not the true one, is read on the post and on its contrast inputs
        {"classification": "offensive", "classification_scores": _by_class(0.1, 0.3, 0.6),
         "comprehensiveness_classification_scores": _by_class(0.2, 0.6, 0.2),
         "sufficiency_classification_scores": _by_class(0.1, 0.2, 0.7)},
        {"classification": "normal", "classification_scores": _by_class(0.3, 0.4, 0.3),
         "comprehensiveness_classification_scores": _by_class(0.0, 1.0, 0.0),  # the original's NaN fallback
         "sufficiency_classification_scores": _by_class(0.5, 0.1, 0.4)},
    ]
    assert crossdata.eraser_faithfulness(records) == pytest.approx(
        {"comprehensiveness": ((0.6 - 0.2) + (0.4 - 1.0)) / 2, "sufficiency": ((0.6 - 0.7) + (0.4 - 0.1)) / 2})
    with pytest.raises(ValueError, match="no explanation record"):
        crossdata.eraser_faithfulness([])
    # per record, the drops eraser_faithfulness averages
    assert [crossdata.faithfulness_drops(record) for record in records] == [
        {"comprehensiveness": 0.6 - 0.2, "sufficiency": 0.6 - 0.7}, {"comprehensiveness": 0.4 - 1.0, "sufficiency": 0.4 - 0.1}]


def test_faithfulness_without_the_empty_contrast_inputs():
    records = [{"annotation_id": f"p{i}", "classification": "offensive",
                "classification_scores": _by_class(0.1, 0.3, 0.6),
                "comprehensiveness_classification_scores": _by_class(0.2, 0.4 + i / 10, 0.4 - i / 10),
                "sufficiency_classification_scores": _by_class(0.1, 0.2, 0.7 - i / 10)} for i in range(3)]
    assert crossdata.without_empty(records, []) == crossdata.eraser_faithfulness(records)  # nothing empty: the mean
    assert crossdata.without_empty(records, ["p1"]) == crossdata.eraser_faithfulness([records[0], records[2]])
    assert crossdata.without_empty(records, ["p0", "p1", "p2"]) is None  # no record left (a tiny --limit run)


def test_eraser_faithfulness_matches_metrics_py(tmp_path):
    """The records of a tiny random BiRNN-Attn, scored by the vendored metrics.py against a made-up ground truth;
    the posts of at most 5 tokens have an empty comprehensiveness input, whose NaN logits the guard replaces."""
    cfg = _cfg(batch_size=4)
    rng = np.random.default_rng(1)
    lengths = (3, 9, 5, 12, 6, 4, 15, 8, 2, 7)
    labels = ("hatespeech", "offensive") * 5
    examples = [Example(f"p{i}", rng.integers(1, 50, n).tolist(), [1.0 / n] * n, LABELS[3].index(label))
                for i, (n, label) in enumerate(zip(lengths, labels))]
    torch.manual_seed(0)
    model = build_model(cfg, rng.normal(size=(50, 300)).astype(np.float32))
    records, stats = explain.explanation_records(model, cfg, examples)
    assert stats["n_empty_contrast"] == stats["n_nan_guarded"] == 4  # the posts of 3, 5, 4 and 2 tokens
    posts = [AlignedPost(example.post_id, "test", label, "toxic", tuple(f"t{j}" for j in range(len(example.input_ids))),
                         (tuple(int(j == 0) for j in range(len(example.input_ids))),) * 3, 3)
             for example, label in zip(examples, labels)]
    eraser.write_ground_truth(posts, tmp_path / "gt")
    summary = eraser.score_explanations(records, stats, tmp_path / "gt", tmp_path / "run")["summary"]
    ours = crossdata.eraser_faithfulness(records)
    assert set(ours) == {"comprehensiveness", "sufficiency"}
    for name, value in ours.items():
        assert abs(value - summary[name]) <= 1e-9, name


# --- cross_evaluate -------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["faithful", "paper"])
def test_three_class_run_writes_every_block(tmp_path, made_up_data, mode):
    # paper mode: the run's own ground truth needs rationales, which no Davidson tweet has
    cfg = _cfg(mode=mode)
    run, model, data = _finished_run(tmp_path, cfg)
    scores = crossdata.cross_evaluate(run)
    assert json.loads((run / crossdata.CROSS_FILE).read_text(encoding="utf8")) == scores
    assert set(scores) == EVERY_KEY
    assert sorted(p.name for p in run.iterdir()) == sorted(
        [crossdata.CROSS_FILE, crossdata.CROSS_PREDICTIONS, train.MODEL_FILE, train.RESULT_FILE])
    for name in (crossdata.CROSS_FILE, crossdata.CROSS_PREDICTIONS):
        raw = (run / name).read_bytes()
        assert raw.endswith(b"\n") and b"\r" not in raw, name  # "\n" on Windows too
    report = json.loads(davidson._report_path("word").read_text(encoding="utf8"))
    assert (scores["run_id"], scores["trained_on"], scores["note"]) == (cfg.run_id, "hatexplain",
                                                                         "not directly equivalent")
    # the Davidson cache read, and the HateXplain cache whose training posts rebuilt the run's vocabulary
    vocab = {"cache_sha256": data.data_provenance["cache_sha256"], "dataset": "hatexplain", "size": len(data.vocab.stoi)}
    assert scores["data"] == {"source_sha256": davidson.SHA256, "divisions_sha256": "v" * 64,
                              "cache_sha256": report["cache_sha256"], "token_mode": "word", "dataset": "davidson",
                              "vocab": vocab}
    assert scores["env"] == train._environment(torch.device("cpu")) and "bert_revision" not in scores["env"]

    test = _davidson_test()  # the tweet left out of every split is not scored
    post_ids, labels, probs = _predictions(run)
    assert post_ids == [post.post_id for post in test] and scores["n_test"] == len(test) == N_PER_SPLIT
    assert labels == [LABELS[3].index(post.label3) for post in test] and probs.shape == (N_PER_SPLIT, 3)
    three = scores["three_class"]
    precision, recall, f1, support = precision_recall_fscore_support(labels, probs.argmax(axis=1), labels=[0, 1, 2],
                                                                     zero_division=0)
    assert three == {
        "classes": LABELS[3],
        "performance": _performance(labels, probs, 3),
        "ci": performance_ci(labels, probs),
        "per_class": {name: {"precision": precision[i], "recall": recall[i], "f1": f1[i], "support": support[i]}
                      for i, name in enumerate(LABELS[3])},
    }
    normal = LABELS[3].index("normal")
    binary_labels = [int(label != normal) for label in labels]  # LABELS[2]: non-toxic, toxic
    p_toxic = probs[:, LABELS[3].index("hatespeech")] + probs[:, LABELS[3].index("offensive")]
    binary_probs = np.stack([probs[:, normal], p_toxic], axis=1)
    assert scores["binary"] == {"classes": LABELS[2], "p_toxic": "p_hatespeech + p_offensive",
                                "performance": _performance(binary_labels, binary_probs, 2),
                                "ci": performance_ci(binary_labels, binary_probs)}

    # faithfulness: the ERASER formula on the explanations of the toxic tweets, encoded with the run's vocabulary
    toxic = [post for post in test if post.label3 != "normal"]
    short = [post.post_id for post in toxic if len(post.tokens) <= explain.TOPK]  # top 5 = every token: empty input
    assert short
    examples = [Example(post.post_id, encode(post.tokens, data.vocab), [0.0] * len(post.tokens),
                        LABELS[3].index(post.label3)) for post in toxic]
    records, _ = explain.explanation_records(model, cfg, examples)
    kept = [record for record in records if record["annotation_id"] not in short]
    assert scores["faithfulness"] == {**crossdata.eraser_faithfulness(records), "n_posts": len(toxic),
                                      "n_empty_contrast": len(short),
                                      "n_nan_guarded": len(short) if mode == "faithful" else 0,
                                      "without_empty": crossdata.eraser_faithfulness(kept)}
    # per tweet, on the lines of the gold-toxic tweets only: what the means average (faithful mode guards the empty)
    _check_per_tweet_faithfulness(run, scores, {post.post_id for post in toxic}, short,
                                  short if mode == "faithful" else [])
    tokens = [token for post in test for token in post.tokens]
    assert scores["oov_rate"] == sum(token not in data.vocab.stoi for token in tokens) / len(tokens)
    assert 0 < scores["oov_rate"] < 1  # x* are not HateXplain words; w9 and w19 have no vector


def test_two_class_run_is_scored_on_the_binary_task_only(tmp_path, made_up_data):
    cfg = _cfg(num_classes=2, limit=24)  # a smoke run: the first 24 test tweets, as training cuts every split
    run, _, data = _finished_run(tmp_path, cfg)
    scores = crossdata.cross_evaluate(run)
    assert set(scores) == EVERY_KEY - {"three_class", "faithfulness"}
    test = _davidson_test()[:24]
    post_ids, labels, probs = _predictions(run)
    assert post_ids == [post.post_id for post in test] and scores["n_test"] == 24
    assert labels == [LABELS[2].index(post.label2) for post in test] and probs.shape == (24, 2)
    assert scores["binary"] == {"classes": LABELS[2], "p_toxic": "model", "performance": _performance(labels, probs, 2),
                                "ci": performance_ci(labels, probs)}
    assert all(set(row) == TWEET_KEYS for row in _rows(run))  # no explanations, so no drop
    # the vocabulary of the training posts that the limit keeps, which gave back the limited run's own test scores
    assert scores["data"]["vocab"] == {"cache_sha256": data.data_provenance["cache_sha256"], "dataset": "hatexplain",
                                       "size": len(data.vocab.stoi)}


def test_a_run_trained_on_davidson_is_scored_on_its_own_test_split(tmp_path, made_up_data):
    cfg = _cfg(dataset="davidson")
    run, model, data = _finished_run(tmp_path, cfg)
    scores = crossdata.cross_evaluate(run)
    own = train.evaluate(model, data.loaders["test"], 3, torch.device("cpu"))  # as training scores its test split
    assert (scores["run_id"], scores["trained_on"]) == ("birnn_attn_3c_lam0_s42_davidson", "davidson")
    assert scores["three_class"]["performance"] == own.metrics
    assert scores["three_class"]["ci"] == performance_ci(own.labels, own.probs)
    assert _predictions(run)[0] == own.post_ids
    tokens = [token for post in _davidson_test() for token in post.tokens]  # against the Davidson train vocabulary
    assert scores["oov_rate"] == sum(token not in data.vocab.stoi for token in tokens) / len(tokens)
    assert scores["data"]["vocab"] == {"cache_sha256": data.data_provenance["cache_sha256"], "dataset": "davidson",
                                       "size": len(data.vocab.stoi)}


# --- the rebuilt vocabulary must be the run's ---------------------------------------------------------

def _nothing_written(run):
    return not (run / crossdata.CROSS_FILE).exists() and not (run / crossdata.CROSS_PREDICTIONS).exists()


@pytest.mark.parametrize("dataset", ["hatexplain", "davidson"])
def test_the_rebuilt_vocabulary_must_reproduce_the_run_test_scores(tmp_path, made_up_data, dataset):
    run, _, _ = _finished_run(tmp_path, _cfg(dataset=dataset))
    stored = json.loads((run / train.RESULT_FILE).read_text(encoding="utf8"))["test"]
    _edit_result(run, lambda result: {**result, "test": {**stored, "auroc": stored["auroc"] + 5e-10}})
    crossdata.cross_evaluate(run)  # within 1e-9: the same scores
    for metric in ("acc", "macro_f1", "auroc"):
        _edit_result(run, lambda result: {**result, "test": {**stored, metric: stored[metric] + 1e-6}})
        (run / crossdata.CROSS_FILE).unlink(missing_ok=True)
        (run / crossdata.CROSS_PREDICTIONS).unlink(missing_ok=True)
        with pytest.raises(ValueError, match="the rebuilt vocabulary does not reproduce the run's test scores"):
            crossdata.cross_evaluate(run)
        assert _nothing_written(run), metric


def test_a_vocabulary_rebuilt_in_another_word_order_is_caught(tmp_path, made_up_data):
    """A run whose result.json records no cache (R1 did not): only its own test scores show that the word cache
    changed, here its training posts in reverse order, which gives the same words other ids."""
    run, _, data = _finished_run(tmp_path, _cfg())
    _edit_result(run, lambda result: {**result, "data": {k: v for k, v in result["data"].items() if k != "cache_sha256"}})
    posts = list(align.load_cache("word").values())
    reordered = [post for post in posts if post.split == "train"][::-1] + [post for post in posts if post.split != "train"]
    report_path = paths.cache_dir() / "aligned_word.report.json"
    report = json.loads(report_path.read_text(encoding="utf8"))
    report["cache_sha256"] = align.write_cache(paths.cache_dir() / "aligned_word.jsonl.gz", reordered)
    _write_json(report_path, report)
    rebuilt = train.prepare(_cfg()).vocab
    assert set(rebuilt.stoi) == set(data.vocab.stoi) and rebuilt.stoi != data.vocab.stoi  # same size: it loads
    with pytest.raises(ValueError, match="the rebuilt vocabulary does not reproduce the run's test scores"):
        crossdata.cross_evaluate(run)
    assert _nothing_written(run)


def test_a_run_trained_on_another_cache_is_refused(tmp_path, made_up_data):
    run, _, _ = _finished_run(tmp_path, _cfg())
    _edit_result(run, lambda result: {**result, "data": {**result["data"], "cache_sha256": "0" * 64}})
    with pytest.raises(ValueError, match="cache_sha256"):
        crossdata.cross_evaluate(run)
    assert _nothing_written(run)


def test_the_released_checkpoint_is_loaded_with_r0_checkpoint_load(tmp_path, made_up_data, monkeypatch):
    from transformers import BertConfig, BertForSequenceClassification

    from hxrepro import r0_checkpoint

    torch.manual_seed(0)
    tiny = BertForSequenceClassification(BertConfig(vocab_size=BERT_VOCAB, hidden_size=32, num_hidden_layers=2,
                                                    num_attention_heads=2, intermediate_size=37, num_labels=3,
                                                    attn_implementation="eager")).eval()
    loads = []
    monkeypatch.setattr(r0_checkpoint, "load", lambda: loads.append("load") or (tiny, None))
    cfg = TrainConfig(variant="bert_hatexplain_released", model="bert", learning_rate=0.0, batch_size=32)  # hx r0's
    run = tmp_path / "r0"
    run.mkdir()  # no model.pt; and the data directory has no HateXplain BERT cache, which a BERT run never needs
    _write_json(run / train.RESULT_FILE, {"run_id": cfg.run_id, "checkpoint": r0_checkpoint.CHECKPOINT,
                                          "config": asdict(cfg), "test": {}})
    scores = crossdata.cross_evaluate(run)
    assert loads == ["load"]
    assert set(scores) == EVERY_KEY - {"oov_rate"}  # WordPiece ids: no vocabulary to be outside of
    assert scores["data"]["token_mode"] == "bert" and scores["n_test"] == N_PER_SPLIT and "vocab" not in scores["data"]
    assert "bert_revision" not in scores["env"]  # R0's revision is its result.json's checkpoint_revision
    test = _davidson_test("bert")
    assert _predictions(run)[0] == [post.post_id for post in test]
    assert scores["faithfulness"]["n_posts"] == sum(post.label3 != "normal" for post in test)

    # the Davidson BERT cache must have been cut with the run's tokenizer, as the HateXplain one
    report_path = davidson._report_path("bert")
    _write_json(report_path, {**json.loads(report_path.read_text(encoding="utf8")), "tokenizer": "some/other-bert"})
    with pytest.raises(ValueError, match="some/other-bert"):
        crossdata.cross_evaluate(run)
    assert loads == ["load"]  # refused before the model is loaded


def test_a_fine_tuned_bert_run_records_its_bert_revision_and_its_drops(tmp_path, made_up_data, monkeypatch):
    from transformers import BertConfig, BertModel

    from hxrepro.models import factory
    from hxrepro.models.bert import SupervisedAttentionBert

    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=BERT_VOCAB, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=37)).save_pretrained(tmp_path / "tiny_bert")
    real_from_pretrained = SupervisedAttentionBert.from_pretrained
    loads = []

    def from_pretrained(name, **kwargs):  # bert-base's name, the tiny model's weights
        loads.append((name, kwargs.pop("revision", None)))
        return real_from_pretrained(str(tmp_path / "tiny_bert"), **kwargs)

    monkeypatch.setattr(SupervisedAttentionBert, "from_pretrained", staticmethod(from_pretrained))
    cfg = TrainConfig(variant="bert_hatexplain", model="bert", learning_rate=2e-5, batch_size=8, supervised_layer_pos=1,
                      num_supervised_heads=2, device="cpu")  # the default bert_name, which the Davidson cache matches
    run = tmp_path / "run"
    run.mkdir()
    torch.save(build_model(cfg, None).state_dict(), run / train.MODEL_FILE)
    _write_json(run / train.RESULT_FILE, {"run_id": cfg.run_id, "config": asdict(cfg), "test": {}})
    scores = crossdata.cross_evaluate(run)
    assert loads == [(cfg.bert_name, factory.BERT_REVISION)] * 2  # the run's model, then the evaluated one
    assert scores["env"] == {**train._environment(torch.device("cpu")), "bert_revision": factory.BERT_REVISION}
    assert set(scores) == EVERY_KEY - {"oov_rate"} and "vocab" not in scores["data"]  # no vocabulary to rebuild
    toxic = [post for post in _davidson_test("bert") if post.label3 != "normal"]
    short = [post.post_id for post in toxic if len(post.tokens) <= explain.TOPK]  # ids, [CLS] and [SEP] included
    assert short and scores["faithfulness"]["n_empty_contrast"] == len(short)
    # BERT reads an empty input with every position visible: finite, nothing for the NaN guard to replace
    _check_per_tweet_faithfulness(run, scores, {post.post_id for post in toxic}, short, [])


def test_a_missing_davidson_report_or_cache_names_the_command_that_builds_it(made_up_data):
    command = davidson.build_command()  # the safe rebuild: the HateXplain caches already there are kept
    davidson._report_path("word").unlink()
    with pytest.raises(FileNotFoundError) as missing:
        crossdata._davidson_test("word", None)
    assert str(missing.value) == f"{davidson._report_path('word')} not found; run `{command}`"
    davidson.cache_path("word").unlink()  # read first: the same command
    with pytest.raises(FileNotFoundError) as missing:
        crossdata._davidson_test("word", None)
    assert str(missing.value) == f"{davidson.cache_path('word')} not found; run `{command}`"


def test_training_again_removes_the_davidson_evaluation_of_the_earlier_model(tmp_path):
    for name in (crossdata.CROSS_FILE, crossdata.CROSS_PREDICTIONS, train.RESULT_FILE):
        (tmp_path / name).write_text("{}\n", encoding="utf8")
    train.remove_run_results(tmp_path)  # what training (and hx r0) calls before it writes a run's new files
    assert list(tmp_path.iterdir()) == []


# --- hx crosseval ---------------------------------------------------------------------------------

def test_hx_crosseval_replaces_an_evaluation_only_with_force(tmp_path, made_up_data, capsys):
    run, _, _ = _finished_run(tmp_path, _cfg())
    earlier = {crossdata.CROSS_FILE: b'{"earlier": true}\n', crossdata.CROSS_PREDICTIONS: b"{}\n"}
    for name, raw in earlier.items():
        (run / name).write_bytes(raw)
    with pytest.raises(SystemExit, match="--force") as refusal:
        cli.main(["crosseval", "--run", str(run)])
    assert str(refusal.value).startswith("hx crosseval: error:") and str(run) in str(refusal.value)
    assert {name: (run / name).read_bytes() for name in earlier} == earlier  # not a byte changed

    assert cli.main(["crosseval", "--run", str(run), "--force"]) == 0
    assert json.loads((run / crossdata.CROSS_FILE).read_text(encoding="utf8"))["run_id"] == "birnn_attn_3c_lam0_s42"
    assert (run / crossdata.CROSS_PREDICTIONS).read_bytes() != earlier[crossdata.CROSS_PREDICTIONS]
    assert "macro_f1" in json.loads(capsys.readouterr().out)["three_class"]
    # an interrupted evaluation leaves its predictions but no davidson_eval.json: evaluated into as before
    (run / crossdata.CROSS_FILE).unlink()
    assert cli.main(["crosseval", "--run", str(run)]) == 0 and (run / crossdata.CROSS_FILE).exists()
    capsys.readouterr()
    # a directory without a finished run: a one-line error, no traceback
    assert cli.main(["crosseval", "--run", str(tmp_path / "nothing")]) == 1
    assert capsys.readouterr().err.startswith("hx crosseval: error:")
