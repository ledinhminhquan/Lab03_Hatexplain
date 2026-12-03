"""Training: YAML configs, class weights, val-only epoch selection, seeding and run artifacts.

Runs use random 300-d vectors instead of GloVe (no 2 GB file needed) and a small ``limit``.
"""
import importlib
import json
import math
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

from hxrepro import paths, provenance, train
from hxrepro.config import TrainConfig, load_config
from hxrepro.data import glove
from hxrepro.data.batching import LABELS
from hxrepro.data.download import SHA256
from hxrepro.data.gt_attention import gt_attention
from hxrepro.evaluate.performance import performance, performance_ci
from hxrepro.paths import REPO_ROOT
from hxrepro.train import class_weight_vector, run, select_best

CONFIGS = REPO_ROOT / "configs"
SPLITS = ("train", "val", "test")
RESULT_KEYS = {"run_id", "config", "env", "data", "epochs", "best_epoch", "test", "test_ci", "test_probs_path",
               "seconds"}
METRIC_KEYS = {"acc", "macro_f1", "precision_macro", "recall_macro", "auroc", "confusion"}
# What every result.json records of its environment; a BERT run loaded at a pinned revision adds "bert_revision".
ENV_KEYS = {"python", "torch", "transformers", "numpy", "scipy", "scikit_learn", "pandas", "cuda", "device", "hardware",
            "torch_threads", "code"}
LIBRARIES = {"numpy": "numpy", "scipy": "scipy", "scikit_learn": "scikit-learn", "pandas": "pandas"}  # key: distribution


def _data_provenance(token_mode):
    """What a run's result.json records about its data: the pinned files and the aligned cache it read."""
    report = json.loads((paths.cache_dir() / f"aligned_{token_mode}.report.json").read_text(encoding="utf8"))
    return {"dataset_sha256": SHA256["dataset.json"], "divisions_sha256": SHA256["post_id_divisions.json"],
            "cache_sha256": report["cache_sha256"], "token_mode": token_mode, "dataset": "hatexplain"}

# Values of third_party/HateXplain/best_model_json/*.json, as the plan fixes them per variant.
EXPECTED = {
    "birnn": dict(model="birnn", seq_model="lstm", hidden_size=128, drop_embed=0.2, drop_fc=0.2,
                  drop_hidden=0.5, learning_rate=1e-3, batch_size=32, train_embed=False),
    "birnn_attn": dict(model="birnn_attn", seq_model="lstm", hidden_size=128, drop_embed=0.2, drop_fc=0.2,
                       drop_hidden=0.2, learning_rate=1e-3, batch_size=32, train_embed=False),
    "birnn_hatexplain": dict(model="birnn_attn", seq_model="lstm", hidden_size=64, drop_embed=0.5, drop_fc=0.2,
                             drop_hidden=0.1, learning_rate=1e-3, batch_size=32, train_embed=True,
                             train_att=True, att_lambda=100.0),
    "cnn_gru": dict(model="cnn_gru", seq_model="gru", drop_embed=0.2, drop_fc=0.1, drop_hidden=0.1,
                    learning_rate=1e-3, batch_size=32, train_embed=False),
    "bert": dict(model="bert", learning_rate=5e-5, batch_size=16, dropout_bert=0.1, class_weights="none"),
    "bert_hatexplain": dict(model="bert", learning_rate=2e-5, batch_size=16, train_att=True, att_lambda=100.0,
                            num_supervised_heads=6, supervised_layer_pos=11),
}


@pytest.fixture(autouse=True)
def _quick_test_cis(monkeypatch):
    """A run's test CIs take 1,000 bootstrap resamples (seconds); the runs here take 20."""
    monkeypatch.setattr("hxrepro.evaluate.performance.CI_RESAMPLES", 20)


@pytest.fixture(autouse=True)
def _keep_torch_determinism_setting():
    """``run`` switches PyTorch to deterministic algorithms process-wide; restore the setting afterwards."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.fixture(scope="module")
def split_of(word_posts):
    return {pid: post.split for pid, post in word_posts.items()}


def _first_posts(word_posts, n):
    """``post_id``s of the first ``n`` posts of every split, in dataset order."""
    return {s: [pid for pid, p in word_posts.items() if p.split == s][:n] for s in SPLITS}


def _predictions(run_dir):
    lines = (run_dir / "test_predictions.jsonl").read_text(encoding="utf8").splitlines()
    return [json.loads(line) for line in lines]


def test_select_best():
    assert select_best([0.5, 0.5, 0.6]) == 2 and select_best([0.6, 0.5, 0.6]) == 0
    assert select_best([0.1]) == 0
    with pytest.raises(ValueError):
        select_best([])


def test_balanced_weights():
    assert class_weight_vector([0, 0, 1, 2], 3, "train") == pytest.approx([2 / 3, 4 / 3, 4 / 3])
    assert class_weight_vector([0, 1], 2, "none") is None
    assert class_weight_vector([1, 1, 1, 0], 2, "test") == pytest.approx([2.0, 2 / 3])


def test_balanced_weights_match_sklearn():
    # the original computes compute_class_weight('balanced', np.unique(y), y)
    y = np.random.default_rng(0).integers(0, 3, 500)
    want = compute_class_weight("balanced", classes=np.arange(3), y=y)
    assert class_weight_vector(y.tolist(), 3, "train") == pytest.approx(want.tolist())


def test_class_weights_reject_bad_input():
    with pytest.raises(ValueError, match="source"):
        class_weight_vector([0, 1], 2, "val")
    with pytest.raises(ValueError, match="class 2"):
        class_weight_vector([0, 1, 1], 3, "train")


def test_load_config_overrides():
    cfg = load_config(CONFIGS / "bert_hatexplain.yaml", att_lambda=0.001, num_classes=2, seed=43)
    assert cfg.run_id == "bert_hatexplain_2c_lam0.001_s43"
    assert (cfg.att_lambda, cfg.num_classes, cfg.seed) == (0.001, 2, 43)


@pytest.mark.parametrize("variant", sorted(EXPECTED))
def test_configs_hold_best_model_json_values(variant):
    cfg = load_config(CONFIGS / f"{variant}.yaml")
    assert cfg.variant == variant
    values, expected = asdict(cfg), EXPECTED[variant]
    assert {k: values[k] for k in expected} == expected
    # every other field keeps its default (faithful mode, 3 classes, 5 epochs, seed 42, ...)
    defaults = asdict(TrainConfig(variant=variant, model=cfg.model, learning_rate=1.0, batch_size=1))
    assert {k: v for k, v in values.items() if k not in expected} == {
        k: v for k, v in defaults.items() if k not in expected}


@pytest.mark.parametrize("variant", sorted(EXPECTED))
def test_planned_configs_have_suffix_free_run_ids(variant):
    cfg = load_config(CONFIGS / f"{variant}.yaml")
    lam = "100" if variant in ("birnn_hatexplain", "bert_hatexplain") else "0"
    assert cfg.nondefault_settings() == {} and not cfg.is_smoke
    assert cfg.run_id == f"{variant}_3c_lam{lam}_s42"


def test_run_id_names_every_setting_that_departs_from_the_plan():
    yaml, planned = CONFIGS / "birnn_hatexplain.yaml", "birnn_hatexplain_3c_lam100_s42"
    cases = [  # overrides, run_id suffix, nondefault_settings
        ({"limit": 200}, "_lim200", {"limit": 200}),
        ({"epochs": 1}, "_ep1", {"epochs": 1}),
        ({"mode": "paper"}, "_paper", {"mode": "paper"}),
        ({"mode": "paper", "tau": 0.5}, "_paper_tau0.5", {"mode": "paper", "tau": 0.5}),
        ({"class_weights": "test"}, "_cwtest", {"class_weights": "test"}),
        ({"class_weights": "none"}, "_cwnone", {"class_weights": "none"}),
        ({"class_weights": "test", "tau": 0.2, "mode": "paper", "epochs": 1, "limit": 32},
         "_lim32_ep1_paper_tau0.2_cwtest",
         {"limit": 32, "epochs": 1, "mode": "paper", "tau": 0.2, "class_weights": "test"}),
        ({"epochs": 5, "tau": 1.0, "class_weights": "train", "mode": "faithful"}, "", {}),  # the planned values
    ]
    for overrides, suffix, departures in cases:
        cfg = load_config(yaml, **overrides)
        assert cfg.run_id == planned + suffix and cfg.nondefault_settings() == departures, overrides
    # plain BERT trains without class weights (auto_weights False in the original JSON): there "train" departs
    assert load_config(CONFIGS / "bert.yaml", class_weights="train").run_id == "bert_3c_lam0_s42_cwtrain"
    assert load_config(CONFIGS / "bert_hatexplain.yaml", class_weights="none").run_id == (
        "bert_hatexplain_3c_lam100_s42_cwnone")
    # R0's config, as r0_checkpoint.run builds it, keeps its name
    r0 = TrainConfig(variant="bert_hatexplain_released", model="bert", learning_rate=0.0, batch_size=32)
    assert r0.run_id == "bert_hatexplain_released_3c_lam0_s42"


def test_shortened_runs_are_smoke_runs():
    yaml = CONFIGS / "birnn_attn.yaml"
    assert load_config(yaml, limit=8).is_smoke and load_config(yaml, epochs=1).is_smoke
    assert load_config(yaml, epochs=10).is_smoke  # any length other than the plan's 5 epochs
    assert not load_config(yaml, mode="paper", class_weights="test").is_smoke


def test_defaults_follow_the_plan():
    cfg = TrainConfig(variant="v", model="birnn", learning_rate=1e-3, batch_size=32)
    assert (cfg.num_classes, cfg.mode, cfg.epochs, cfg.max_length, cfg.seed) == (3, "faithful", 5, 128, 42)
    assert (cfg.class_weights, cfg.device, cfg.limit, cfg.train_att) == ("train", "auto", None, False)
    assert cfg.bert_name == "google-bert/bert-base-uncased"  # the HF cache holds it under this repo id
    assert cfg.run_id == "v_3c_lam0_s42"


def test_tau_is_a_positive_paper_mode_temperature():
    cfg = TrainConfig(variant="v", model="birnn", learning_rate=1e-3, batch_size=32)
    assert cfg.tau == 1.0 and cfg.run_id == "v_3c_lam0_s42"
    for bad in (0, -0.5, float("nan")):
        with pytest.raises(ValueError, match="tau"):
            TrainConfig(variant="v", model="birnn", learning_rate=1e-3, batch_size=32, mode="paper", tau=bad)


@pytest.mark.data("word_cache")
def test_prepare_gives_tau_to_the_ground_truth_of_both_modes(word_posts, fake_vectors):
    def train_att_vals(**overrides):
        cfg = load_config(CONFIGS / "birnn_hatexplain.yaml", limit=50, **overrides)
        return {e.post_id: e.att_vals for e in train.prepare(cfg, vectors=fake_vectors).examples["train"]}

    paper = train_att_vals(mode="paper", tau=0.5)
    want = {pid: gt_attention(word_posts[pid].masks, word_posts[pid].label3, "paper", tau=0.5,
                              n_rationales=word_posts[pid].n_rationales).tolist() for pid in paper}
    assert paper == want
    assert any(word_posts[pid].n_rationales == 2 for pid in paper)  # the real-rationale count matters here
    # faithful mode: the mean of all three masks over tau (variance = 1 / tau, which the original never applied)
    faithful = train_att_vals(tau=0.5)
    assert faithful == {pid: gt_attention(word_posts[pid].masks, word_posts[pid].label3, "faithful", tau=0.5).tolist()
                        for pid in faithful}
    assert faithful != train_att_vals()


def test_run_id_suffixes():
    yaml, planned = CONFIGS / "birnn_hatexplain.yaml", "birnn_hatexplain_3c_lam100_s42"
    cases = [  # overrides, run_id suffix, attention_loss_kind
        ({"att_loss": "ce", "tau": 0.2}, "_ce_tau0.2", "ce"),  # Option 2: both supervision bugs fixed
        ({"att_loss": "ce"}, "_ce", "ce"),  # B1 only
        ({"tau": 0.2}, "_tau0.2", "faithful"),  # B2 only
        ({"att_loss": "faithful"}, "", "faithful"),  # the loss of faithful mode: the planned run
        ({"att_loss": "auto"}, "", "faithful"),
        ({"mode": "paper"}, "_paper", "ce"),  # paper mode's own loss is the cross entropy
        ({"mode": "paper", "att_loss": "ce"}, "_paper", "ce"),
        ({"mode": "paper", "att_loss": "faithful"}, "_paper_attfaithful", "faithful"),
    ]
    for overrides, suffix, kind in cases:
        cfg = load_config(yaml, **overrides)
        assert (cfg.run_id, cfg.attention_loss_kind) == (planned + suffix, kind), overrides
    every = load_config(yaml, class_weights="test", tau=0.5, att_loss="faithful", mode="paper", epochs=1, limit=32)
    assert every.nondefault_settings() == {"limit": 32, "epochs": 1, "mode": "paper", "att_loss": "faithful",
                                           "tau": 0.5, "class_weights": "test"}
    assert list(every.nondefault_settings()) == ["limit", "epochs", "mode", "att_loss", "tau", "class_weights"]
    assert every.run_id == planned + "_lim32_ep1_paper_attfaithful_tau0.5_cwtest"
    bert = load_config(CONFIGS / "bert_hatexplain.yaml", num_classes=2, seed=43, att_loss="ce", tau=0.2)
    assert bert.run_id == "bert_hatexplain_2c_lam100_s43_ce_tau0.2"


@pytest.mark.parametrize("variant", ["bert", "birnn_attn"])
def test_att_loss_or_tau_without_train_att_raises(variant):
    # without attention supervision neither the loss nor the ground truth is used: they would only rename the run
    yaml = CONFIGS / f"{variant}.yaml"
    for mode in ("faithful", "paper"):
        for att_loss in ("faithful", "ce"):
            with pytest.raises(ValueError, match="att_loss.*train_att"):
                load_config(yaml, mode=mode, att_loss=att_loss)
    with pytest.raises(ValueError, match="tau.*train_att"):
        load_config(yaml, tau=0.2)
    assert load_config(yaml, att_loss="auto", tau=1.0).run_id == f"{variant}_3c_lam0_s42"
    assert load_config(yaml, mode="paper", tau=0.2).run_id == f"{variant}_3c_lam0_s42_paper_tau0.2"  # the old rule
    supervised = load_config(yaml, train_att=True, att_lambda=100, att_loss="ce", tau=0.2)
    assert (supervised.attention_loss_kind, supervised.tau) == ("ce", 0.2)


@pytest.mark.parametrize("setting, values", [
    ("att_lambda", [-100, -0.5, float("inf"), float("nan")]),  # -100 would maximise the attention loss
    ("epochs", [0, -1]),
    ("limit", [0, -5]),  # -5 would keep every post but the last 5 of each split, test included
    ("batch_size", [0, -1]),
    ("max_length", [0, 1]),  # BERT's [CLS] and [SEP] take two positions
    ("seed", [-1, 2 ** 32]),  # numpy seeds from 0 to 2**32 - 1
])
def test_a_numeric_setting_out_of_its_bounds_is_refused_by_name(setting, values):
    for value in values:
        with pytest.raises(ValueError, match=f"^{setting} "):
            load_config(CONFIGS / "birnn_hatexplain.yaml", **{setting: value})


def test_the_bounds_of_the_numeric_settings_are_inclusive():
    edges = load_config(CONFIGS / "birnn_hatexplain.yaml", epochs=1, limit=1, batch_size=1, max_length=2, seed=0)
    assert (edges.epochs, edges.limit, edges.batch_size, edges.max_length, edges.seed) == (1, 1, 1, 2, 0)
    assert load_config(CONFIGS / "birnn_hatexplain.yaml", seed=2 ** 32 - 1).seed == 2 ** 32 - 1
    assert load_config(CONFIGS / "birnn_hatexplain.yaml", train_att=False, att_lambda=0).att_lambda == 0.0


def test_lambda_0_with_attention_supervision_is_refused_as_the_ablation_s_run_id():
    # with train_att and lambda 0 the run would take the ablation's run id (train_att false, lambda 0) with another
    # configuration: the ablation sets train_att false, which hx train cannot (the YAML decides); the message names
    # the routes that exist
    for variant in ("birnn_hatexplain", "bert_hatexplain"):
        with pytest.raises(ValueError, match="train_att.*att_lambda=0.*ablation") as refused:
            load_config(CONFIGS / f"{variant}.yaml", att_lambda=0)
        # the remedy is one that a user of hx train (no train_att option) can take
        assert "scripts/run_matrix.py --preset ablation_birnn (or ablation_bert)" in str(refused.value)
        assert "a YAML with train_att false" in str(refused.value)
        ablation = load_config(CONFIGS / f"{variant}.yaml", train_att=False, att_lambda=0)
        assert ablation.run_id == f"{variant}_3c_lam0_s42" and not ablation.train_att


def test_yaml_numbers_become_floats(tmp_path):
    # PyYAML reads 1e-3 (no dot) as a string and 100 as an int
    path = tmp_path / "cfg.yaml"
    path.write_text("variant: x\nmodel: birnn_attn\nlearning_rate: 1e-3\nbatch_size: 8\ntrain_att: true\n"
                    "att_lambda: 100\n", encoding="utf8")
    cfg = load_config(path)
    assert cfg.learning_rate == 0.001 and cfg.att_lambda == 100.0 and isinstance(cfg.att_lambda, float)
    assert cfg.run_id == "x_3c_lam100_s42"


@pytest.mark.parametrize("variant", ["bert", "birnn_attn", "birnn", "cnn_gru"])
def test_lambda_needs_attention_supervision(variant):
    # without train_att the attention loss is never added: a lambda would only rename the run
    with pytest.raises(ValueError, match="train_att"):
        load_config(CONFIGS / f"{variant}.yaml", att_lambda=100)
    assert load_config(CONFIGS / f"{variant}.yaml", att_lambda=0).att_lambda == 0.0


def test_config_rejects_unknown_keys_and_choices():
    with pytest.raises(ValueError, match="unknown config keys"):
        load_config(CONFIGS / "bert.yaml", lam=1.0)
    with pytest.raises(ValueError, match="mode"):
        load_config(CONFIGS / "bert.yaml", mode="faithfull")
    with pytest.raises(ValueError, match="class_weights"):
        load_config(CONFIGS / "bert.yaml", class_weights="val")
    with pytest.raises(ValueError, match="model"):
        TrainConfig(variant="v", model="lstm_bad", learning_rate=1e-3, batch_size=32)


@pytest.mark.data("word_cache")
def test_prepare_cuts_every_split_and_builds_vocab_from_train(monkeypatch, word_posts, fake_vectors):
    requested = []

    def cached_subset(words):
        requested.append(set(words))
        return fake_vectors

    monkeypatch.setattr(glove, "cached_subset", cached_subset)
    cfg = load_config(CONFIGS / "birnn_hatexplain.yaml", limit=50)
    data = train.prepare(cfg)
    first = _first_posts(word_posts, 50)
    assert {s: [e.post_id for e in data.examples[s]] for s in SPLITS} == first
    train_words = {w for pid in first["train"] for w in word_posts[pid].tokens}
    # real words are compared through counts, so that a failure prints none of them
    n_lookups = len(requested)
    assert n_lookups == 1, f"{n_lookups} GloVe lookups"
    n_other_words = len(requested[0] ^ train_words)  # GloVe is looked up for the kept training words only
    assert n_other_words == 0, f"the GloVe lookup and the kept training words differ in {n_other_words} words"
    expected_vocab = {w if w in fake_vectors else "unk" for w in train_words} | {"<pad>"}
    n_vocab_diff = len(set(data.vocab.stoi) ^ expected_vocab)
    assert n_vocab_diff == 0, f"the vocabulary differs from the expected one in {n_vocab_diff} words"
    has_unk = "unk" in data.vocab.stoi
    assert has_unk, "no 'unk' in the vocabulary"
    assert data.data_provenance == _data_provenance("word")
    train_batch = next(iter(data.loaders["train"]))
    assert train_batch["input_ids"].shape == (cfg.batch_size, cfg.max_length)
    assert train_batch["post_ids"] != first["train"][:cfg.batch_size]  # the train loader shuffles
    assert next(iter(data.loaders["val"]))["post_ids"] == first["val"][:cfg.batch_size]


@pytest.mark.data("word_cache")
def test_smoke_birnn_hatexplain(tmp_path, monkeypatch, split_of, fake_vectors):
    calls = Counter()  # how often each split is scored, told apart by the posts it holds
    real_evaluate = train.evaluate

    def counting_evaluate(model, loader, *args, **kwargs):
        calls[split_of[loader.dataset[0].post_id]] += 1
        return real_evaluate(model, loader, *args, **kwargs)

    monkeypatch.setattr(train, "evaluate", counting_evaluate)
    cfg = load_config(CONFIGS / "birnn_hatexplain.yaml", epochs=1, limit=200)
    res = run(cfg, tmp_path, vectors=fake_vectors)
    assert calls["test"] == 1 and math.isfinite(res["epochs"][0]["train_loss"])
    assert (tmp_path / "result.json").exists() and (tmp_path / "test_predictions.jsonl").exists()
    assert calls == {"val": 1, "test": 1}

    result = json.loads((tmp_path / "result.json").read_text(encoding="utf8"))
    assert result == res and set(result) == RESULT_KEYS
    assert result["run_id"] == "birnn_hatexplain_3c_lam100_s42_lim200_ep1"
    assert TrainConfig(**result["config"]) == cfg
    assert set(result["env"]) == ENV_KEYS  # no bert_revision: no BERT here
    assert result["env"]["hardware"] and result["env"]["code"] == provenance.code_version()
    assert result["env"]["torch_threads"] == torch.get_num_threads() and result["env"]["cuda"] == torch.version.cuda
    assert result["data"] == _data_provenance("word")
    assert [e["epoch"] for e in result["epochs"]] == [1] and result["best_epoch"] == 1
    assert set(result["epochs"][0]["val"]) == METRIC_KEYS == set(result["test"])
    epoch = result["epochs"][0]  # the mean loss of the epoch and its two parts, the attention loss unweighted
    assert set(epoch) == {"epoch", "train_loss", "train_loss_cls", "train_loss_att", "val"}
    assert epoch["train_loss_att"] > 0
    assert epoch["train_loss"] == pytest.approx(epoch["train_loss_cls"] + 100 * epoch["train_loss_att"], rel=1e-5)
    assert result["test_probs_path"] == "test_predictions.jsonl" and result["seconds"] > 0

    rows = _predictions(tmp_path)
    assert [r["post_id"] for r in rows] == [pid for pid, s in split_of.items() if s == "test"][:200]
    probs = np.array([r["probs"] for r in rows])
    assert probs.shape == (200, 3) and np.allclose(probs.sum(1), 1.0)
    # the predictions file reproduces the reported test scores and their bootstrap CIs
    recomputed = performance([r["label"] for r in rows], probs, 3)
    assert recomputed["macro_f1"] == result["test"]["macro_f1"] and recomputed["auroc"] == result["test"]["auroc"]
    assert result["test_ci"] == performance_ci([r["label"] for r in rows], probs)
    assert set(result["test_ci"]) == {"acc", "macro_f1", "auroc", "n_boot", "seed"}
    assert result["test_ci"]["n_boot"] == 20  # the module fixture's count; runs use 1,000
    assert (tmp_path / "model.pt").exists() and not list(tmp_path.glob("*.part"))


@pytest.mark.data("word_cache")
def test_option2_run_trains_with_a_finite_loss_and_records_its_settings(tmp_path, fake_vectors):
    # the cross entropy with lambda 100 on a sharp ground truth (tau 0.2): Option 2's proposed arm
    cfg = load_config(CONFIGS / "birnn_hatexplain.yaml", att_loss="ce", tau=0.2, epochs=1, limit=64, device="cpu")
    res = run(cfg, tmp_path, vectors=fake_vectors)
    assert res["run_id"] == "birnn_hatexplain_3c_lam100_s42_lim64_ep1_ce_tau0.2"
    stored = json.loads((tmp_path / "result.json").read_text(encoding="utf8"))["config"]
    assert (stored["mode"], stored["att_loss"], stored["tau"]) == ("faithful", "ce", 0.2)
    epoch = res["epochs"][0]
    assert all(math.isfinite(epoch[name]) for name in ("train_loss", "train_loss_cls", "train_loss_att"))
    assert epoch["train_loss_att"] > 0


@pytest.mark.data("word_cache")
def test_a_non_finite_training_loss_stops_the_run_before_anything_is_written(tmp_path, monkeypatch, fake_vectors):
    real_total_loss = train.total_loss

    def diverging(out, batch, cfg, class_weights):  # the loss of a diverged run
        loss, parts = real_total_loss(out, batch, cfg, class_weights)
        return loss * float("nan"), {**parts, "att": float("nan"), "total": float("nan")}

    monkeypatch.setattr(train, "total_loss", diverging)
    monkeypatch.setattr(train, "evaluate", lambda *args, **kwargs: pytest.fail("the diverged model was scored"))
    cfg = load_config(CONFIGS / "birnn_hatexplain.yaml", att_loss="ce", tau=0.2, epochs=2, limit=32, device="cpu")
    with pytest.raises(FloatingPointError, match=f"{cfg.run_id}: epoch 1 .*nan"):
        run(cfg, tmp_path, vectors=fake_vectors)
    assert list(tmp_path.iterdir()) == []  # no file of the diverged model: no result.json, model or predictions


@pytest.mark.data("word_cache")
def test_two_class_run(tmp_path, word_posts, split_of, fake_vectors):
    cfg = load_config(CONFIGS / "birnn_attn.yaml", num_classes=2, epochs=1, limit=64, device="cpu")
    res = run(cfg, tmp_path, vectors=fake_vectors)
    assert res["run_id"] == "birnn_attn_2c_lam0_s42_lim64_ep1"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.pt", "result.json", "test_predictions.jsonl"]
    rows = _predictions(tmp_path)
    test_ids = [pid for pid, s in split_of.items() if s == "test"][:64]
    assert [r["post_id"] for r in rows] == test_ids
    probs = np.array([r["probs"] for r in rows])
    assert probs.shape == (64, 2) and np.allclose(probs.sum(1), 1.0)  # column 1 = toxic, what bias reads
    labels = [r["label"] for r in rows]
    assert labels == [LABELS[2].index(word_posts[pid].label2) for pid in test_ids]  # class indices only
    assert res["test"]["auroc"] == roc_auc_score(labels, probs[:, 1])
    assert np.array(res["test"]["confusion"]).shape == (2, 2) and len(res["test_ci"]["auroc"]) == 2


@pytest.mark.data("word_cache")
def test_training_removes_the_files_derived_from_an_earlier_model(tmp_path, fake_vectors):
    # what hx explain / hx bias wrote from the model this run replaces
    for name in ("explanations_top5.jsonl", "attention_normal.jsonl", "eraser_scores.json", "bias_scores.json",
                 "result.json"):
        (tmp_path / name).write_text("{}\n", encoding="utf8")
    cfg = load_config(CONFIGS / "birnn_attn.yaml", epochs=1, limit=32, device="cpu")
    run(cfg, tmp_path, vectors=fake_vectors)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.pt", "result.json", "test_predictions.jsonl"]
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf8"))["run_id"] == cfg.run_id


@pytest.mark.data("word_cache")
def test_same_seed_same_first_loss(tmp_path, fake_vectors):
    def first_loss(seed, name):
        cfg = load_config(CONFIGS / "birnn_hatexplain.yaml", epochs=1, limit=64, seed=seed, device="cpu")
        return run(cfg, tmp_path / name, vectors=fake_vectors)["epochs"][0]["train_loss"]

    loss = first_loss(42, "a")
    assert first_loss(42, "b") == pytest.approx(loss, abs=1e-6)
    assert first_loss(43, "c") != pytest.approx(loss, abs=1e-6)


@pytest.mark.data("word_cache")
def test_selects_on_val_and_scores_best_state_on_test_once(tmp_path, monkeypatch, split_of, fake_vectors):
    scripted_val_f1 = iter([0.6, 0.5, 0.6])  # epoch 1 is best; the tie in epoch 3 does not replace it
    seen = []  # (split, model weights at the time it was scored)
    real_evaluate = train.evaluate

    def scripted_evaluate(model, loader, *args, **kwargs):
        result = real_evaluate(model, loader, *args, **kwargs)
        split = split_of[loader.dataset[0].post_id]
        seen.append((split, {k: v.detach().clone() for k, v in model.state_dict().items()}))
        if split == "val":
            result.metrics["macro_f1"] = next(scripted_val_f1)
        return result

    monkeypatch.setattr(train, "evaluate", scripted_evaluate)
    cfg = load_config(CONFIGS / "birnn_attn.yaml", epochs=3, limit=64, device="cpu")
    res = run(cfg, tmp_path, vectors=fake_vectors)
    assert [split for split, _ in seen] == ["val", "val", "val", "test"]
    assert [e["val"]["macro_f1"] for e in res["epochs"]] == [0.6, 0.5, 0.6] and res["best_epoch"] == 1
    # no attention supervision in BiRNN-Attn: the loss is the classification loss alone
    assert all(e["train_loss_att"] == 0.0 and e["train_loss"] == e["train_loss_cls"] for e in res["epochs"])
    epoch1, epoch3, tested = seen[0][1], seen[2][1], seen[3][1]
    assert not all(torch.equal(epoch3[k], epoch1[k]) for k in epoch1)  # training went on after epoch 1
    assert all(torch.equal(tested[k], epoch1[k]) for k in epoch1)  # yet test saw the epoch-1 weights
    saved = torch.load(tmp_path / "model.pt", weights_only=True)
    assert saved.keys() == epoch1.keys() and all(torch.equal(saved[k], epoch1[k]) for k in epoch1)


def _spy_on_the_optimiser_and_clipping(monkeypatch):
    """Record the AdamW optimisers a run builds (with their keyword arguments) and, in call order, every
    gradient clipping (``"clip"``) and optimiser step (``"step"``); returns ``(optimisers, clips, events)``."""
    optimisers, clips, events = [], [], []
    real_clip = torch.nn.utils.clip_grad_norm_

    class RecordingAdamW(torch.optim.AdamW):
        def __init__(self, params, **kwargs):
            super().__init__(params, **kwargs)
            optimisers.append((self, kwargs))

        def step(self, *args, **kwargs):
            events.append("step")
            return super().step(*args, **kwargs)

    def recording_clip(parameters, max_norm, *args, **kwargs):
        parameters = list(parameters)
        clips.append((parameters, max_norm, args, kwargs))
        events.append("clip")
        return real_clip(parameters, max_norm, *args, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", RecordingAdamW)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recording_clip)
    return optimisers, clips, events


def _check_the_original_optimiser_protocol(optimisers, clips, learning_rate):
    """``manual_training_inference.py``: AdamW with eps 1e-8 and transformers' default weight decay 0 (L223-226),
    over every parameter; the gradient norm of every parameter clipped to 1.0 (L326)."""
    (optimiser, kwargs), = optimisers
    assert kwargs == {"lr": learning_rate, "eps": 1e-8, "weight_decay": 0.0}  # torch's own default would be 0.01
    group, = optimiser.param_groups
    assert group["weight_decay"] == 0.0 and group["eps"] == 1e-8
    assert all(max_norm == 1.0 and not args and not kwargs for _, max_norm, args, kwargs in clips)
    assert all(len(parameters) == len(group["params"]) and all(p is q for p, q in zip(parameters, group["params"]))
               for parameters, *_ in clips)


@pytest.mark.data("word_cache")
def test_birnn_runs_follow_the_original_optimiser_protocol(tmp_path, monkeypatch, fake_vectors):
    optimization = importlib.import_module("transformers.optimization")
    monkeypatch.setattr(optimization, "get_linear_schedule_with_warmup",
                        lambda *args, **kwargs: pytest.fail("a learning-rate schedule outside BERT"))
    optimisers, clips, events = _spy_on_the_optimiser_and_clipping(monkeypatch)
    cfg = load_config(CONFIGS / "birnn_attn.yaml", epochs=2, limit=64, device="cpu")
    run(cfg, tmp_path, vectors=fake_vectors)
    _check_the_original_optimiser_protocol(optimisers, clips, 1e-3)
    assert events == ["clip", "step"] * 4  # clipped before every step, also without BERT: 2 batches x 2 epochs


@pytest.mark.data("bert_cache")
def test_bert_run_with_tiny_model(tmp_path, monkeypatch):
    from transformers import BertConfig, BertModel

    # patched where it is defined: the lazy top-level transformers module may be replaced in sys.modules
    optimization = importlib.import_module("transformers.optimization")
    torch.manual_seed(0)
    tiny = BertConfig(vocab_size=30522, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                      intermediate_size=37)
    BertModel(tiny).save_pretrained(tmp_path / "tiny_bert")
    optimisers, clips, events = _spy_on_the_optimiser_and_clipping(monkeypatch)
    schedules = []
    real_schedule = optimization.get_linear_schedule_with_warmup

    def recording_schedule(optimizer, num_warmup_steps, num_training_steps, *args, **kwargs):
        schedules.append((optimizer, num_warmup_steps, num_training_steps))
        scheduler = real_schedule(optimizer, num_warmup_steps, num_training_steps, *args, **kwargs)
        real_step = scheduler.step

        def recording_step(*step_args, **step_kwargs):
            events.append("schedule")
            return real_step(*step_args, **step_kwargs)

        scheduler.step = recording_step
        return scheduler

    monkeypatch.setattr(optimization, "get_linear_schedule_with_warmup", recording_schedule)
    # the tiny model shares bert-base-uncased's vocabulary, which the cache was cut with; only its name differs
    monkeypatch.setattr(train, "_check_cache_tokenizer", lambda report, cfg: None)
    cfg = load_config(CONFIGS / "bert_hatexplain.yaml", bert_name=str(tmp_path / "tiny_bert"),
                      supervised_layer_pos=1, num_supervised_heads=2, epochs=3, limit=80, device="cpu")
    res = run(cfg, tmp_path / "run")
    (optimizer, *steps), = schedules
    assert steps == [1, 15]  # 5 batches of 16 x 3 epochs, warmup int(15 / 10)
    assert optimizer is optimisers[0][0]
    _check_the_original_optimiser_protocol(optimisers, clips, 2e-5)
    assert events == ["clip", "step", "schedule"] * 15  # the schedule advances after every step (L330-333)
    assert all(math.isfinite(e["train_loss"]) for e in res["epochs"]) and len(res["epochs"]) == 3
    assert res["best_epoch"] == select_best([e["val"]["macro_f1"] for e in res["epochs"]]) + 1
    assert res["config"]["model"] == "bert" and res["env"]["device"] == "cpu"
    rows = _predictions(tmp_path / "run")
    assert len(rows) == 80 and all(len(r["probs"]) == 3 for r in rows)


def test_the_environment_names_the_libraries_threads_and_cuda():
    from hxrepro.models import factory

    env = train._environment(torch.device("cpu"))
    assert set(env) == ENV_KEYS
    assert {key: env[key] for key in LIBRARIES} == {key: version(name) for key, name in LIBRARIES.items()}
    assert (env["torch"], env["cuda"], env["torch_threads"]) == (torch.__version__, torch.version.cuda,
                                                                 torch.get_num_threads())
    assert (env["device"], env["code"]) == ("cpu", provenance.code_version())
    # with the configuration of a model build_model loaded: the bert-base revision it was pinned to, if any
    bert = load_config(CONFIGS / "bert_hatexplain.yaml")
    assert train._environment(torch.device("cpu"), bert) == {**env, "bert_revision": factory.BERT_REVISION}
    for other in (load_config(CONFIGS / "bert.yaml", bert_name="some/other-bert"),
                  load_config(CONFIGS / "birnn_hatexplain.yaml")):
        assert train._environment(torch.device("cpu"), other) == env


def _hatexplain_bert_cache(n=8):
    """A made-up HateXplain BERT cache and report of ``n`` posts per split (ids of a 200-id tiny BERT within [CLS] ...
    [SEP], the three labels in turn, a rationale on the first id of a toxic post), cut with bert-base's tokenizer."""
    from hxrepro.data import align

    rng = np.random.default_rng(2)
    posts = []
    for i in range(3 * n):
        label3 = LABELS[3][i % 3]
        ids = [int(k) for k in rng.integers(103, 200, int(rng.integers(3, 9)))]
        mask = (0, *(int(label3 != "normal" and j == 0) for j in range(len(ids))), 0)
        posts.append(align.AlignedPost(post_id=f"{i}_gab", split=SPLITS[i // n], label3=label3,
                                       label2="non-toxic" if label3 == "normal" else "toxic",
                                       tokens=(101, *ids, 102), masks=(mask,) * 3,
                                       n_rationales=0 if label3 == "normal" else 3))
    paths.cache_dir().mkdir(parents=True, exist_ok=True)
    sha = align.write_cache(paths.cache_dir() / "aligned_bert.jsonl.gz", posts)
    report = {"mode": "bert", "tokenizer": "google-bert/bert-base-uncased", "cache_sha256": sha,
              "data_sha256": {"dataset.json": "d" * 64, "post_id_divisions.json": "p" * 64}}
    (paths.cache_dir() / "aligned_bert.report.json").write_text(json.dumps(report), encoding="utf8")


def test_a_bert_run_records_the_pinned_bert_revision_only_for_the_default_name(tmp_path, monkeypatch):
    from transformers import BertConfig, BertModel

    from hxrepro.models import factory
    from hxrepro.models.bert import SupervisedAttentionBert

    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path / "data"))
    _hatexplain_bert_cache()
    tiny = tmp_path / "tiny_bert"
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=200, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=37)).save_pretrained(tiny)
    real_from_pretrained = SupervisedAttentionBert.from_pretrained
    loads = []

    def from_pretrained(name, **kwargs):  # any name: the tiny model's weights
        loads.append((name, kwargs.pop("revision", None)))
        return real_from_pretrained(str(tiny), **kwargs)

    monkeypatch.setattr(SupervisedAttentionBert, "from_pretrained", staticmethod(from_pretrained))
    monkeypatch.setattr(train, "_check_cache_tokenizer", lambda report, cfg: None)  # the other name cut no cache
    tiny_run = dict(supervised_layer_pos=1, num_supervised_heads=2, epochs=1, limit=8, device="cpu")
    pinned = run(load_config(CONFIGS / "bert_hatexplain.yaml", **tiny_run), tmp_path / "pinned")
    other = run(load_config(CONFIGS / "bert_hatexplain.yaml", bert_name=str(tiny), **tiny_run), tmp_path / "other")
    assert loads == [("google-bert/bert-base-uncased", factory.BERT_REVISION), (str(tiny), None)]
    assert pinned["env"]["bert_revision"] == factory.BERT_REVISION == "86b5e0934494bd15c9632b12f734a8a67f723594"
    assert set(pinned["env"]) == ENV_KEYS | {"bert_revision"} and set(other["env"]) == ENV_KEYS
    for name, res in (("pinned", pinned), ("other", other)):
        assert json.loads((tmp_path / name / "result.json").read_text(encoding="utf8"))["env"] == res["env"]


@pytest.mark.data("word_cache")
def test_written_artifacts_use_lf(tmp_path, fake_vectors):
    cfg = load_config(CONFIGS / "birnn_attn.yaml", epochs=1, limit=32, device="cpu")
    run(cfg, tmp_path, vectors=fake_vectors)
    for name in ("result.json", "test_predictions.jsonl"):
        raw = (tmp_path / name).read_bytes()
        assert raw.endswith(b"\n") and b"\r" not in raw, name  # "\n" on Windows too


def test_prepare_without_cache_says_run_hx_data(tmp_path, monkeypatch):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    cfg = load_config(CONFIGS / "birnn_attn.yaml", limit=4)
    with pytest.raises(FileNotFoundError, match="not found; run `hx data`"):
        train.prepare(cfg)
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr("hxrepro.data.align.load_cache", lambda mode: {})  # cache present, its report is not
    with pytest.raises(FileNotFoundError, match="report.json not found; run `hx data`"):
        train.prepare(cfg)


def test_bert_cache_tokenizer_must_match_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    cache = tmp_path / "cache"
    cache.mkdir()
    report = {"tokenizer": "google-bert/bert-base-uncased", "data_sha256": {"dataset.json": "d",
              "post_id_divisions.json": "p"}, "cache_sha256": "c"}
    (cache / "aligned_bert.report.json").write_text(json.dumps(report), encoding="utf8")
    monkeypatch.setattr("hxrepro.data.align.load_cache", lambda mode: {})
    monkeypatch.setattr(train, "make_loader", lambda *args, **kwargs: None)  # there is no post to load
    cfg = load_config(CONFIGS / "bert_hatexplain.yaml", bert_name="some/other-bert")
    with pytest.raises(ValueError, match="google-bert/bert-base-uncased.*some/other-bert|some/other-bert.*google-bert"):
        train.prepare(cfg)
    ok = train.prepare(load_config(CONFIGS / "bert_hatexplain.yaml"))  # the default name matches the cache
    assert ok.data_provenance["cache_sha256"] == "c"


def test_a_bert_cache_report_without_its_tokenizer_is_refused_naming_the_configured_one():
    cfg = load_config(CONFIGS / "bert_hatexplain.yaml")
    for report in ({"mode": "bert", "cache_sha256": "c"}, {"mode": "bert", "tokenizer": None}):  # it names none
        with pytest.raises(ValueError) as refused:
            train._check_cache_tokenizer(report, cfg)
        message = str(refused.value)
        assert "records no tokenizer" in message and repr(cfg.bert_name) in message and "None" not in message


def _davidson_cache(data_dir, mode="word", tokenizer="google-bert/bert-base-uncased", n=24):
    """A made-up Davidson cache and report of ``n`` tweets per split in ``data_dir`` (random words, no rationales)."""
    from hxrepro.data import align, davidson

    rng = np.random.default_rng(1)
    labels = list(davidson.LABEL3.values())
    posts = []
    for i in range(3 * n):
        length = int(rng.integers(3, 9))
        tokens = ([f"w{int(k)}" for k in rng.integers(0, 40, length)] if mode == "word"
                  else [101, *[int(k) for k in rng.integers(1000, 1040, length)], 102])
        label3 = labels[i % 3]
        posts.append(align.AlignedPost(post_id=f"davidson_{i}", split=SPLITS[i // n], label3=label3,
                                       label2=davidson.LABEL2[label3], tokens=tuple(tokens),
                                       masks=((0,) * len(tokens),) * 3, n_rationales=0))
    (data_dir / "cache").mkdir(parents=True, exist_ok=True)
    sha = align.write_cache(davidson.cache_path(mode), posts)
    report = {"mode": mode, "source_sha256": "s" * 64, "divisions_sha256": "d" * 64, "cache_sha256": sha}
    if mode == "bert":
        report["tokenizer"] = tokenizer
    davidson._report_path(mode).write_text(json.dumps(report), encoding="utf8")
    return report


def test_davidson_config_names_its_run_and_cannot_supervise_attention():
    yaml = CONFIGS / "birnn_attn.yaml"
    cfg = load_config(yaml, dataset="davidson")
    assert cfg.run_id == "birnn_attn_3c_lam0_s42_davidson" and cfg.nondefault_settings() == {"dataset": "davidson"}
    assert list(load_config(yaml, dataset="davidson", limit=5, epochs=1, mode="paper", tau=0.5, class_weights="test")
                .nondefault_settings()) == ["limit", "epochs", "mode", "tau", "class_weights", "dataset"]
    assert load_config(yaml, dataset="davidson", limit=5).run_id == "birnn_attn_3c_lam0_s42_lim5_davidson"
    assert load_config(yaml).dataset == "hatexplain" and load_config(yaml).run_id == "birnn_attn_3c_lam0_s42"
    assert load_config(yaml, dataset="hatexplain").nondefault_settings() == {}
    with pytest.raises(ValueError, match="train_att"):
        load_config(CONFIGS / "birnn_hatexplain.yaml", dataset="davidson")
    with pytest.raises(ValueError, match="dataset"):
        load_config(yaml, dataset="gab")


def test_hatexplain_run_ids_do_not_change_with_the_dataset_field():
    for yaml in sorted(CONFIGS.glob("*.yaml")):
        cfg = load_config(yaml)
        assert cfg.dataset == "hatexplain" and "dataset" not in cfg.nondefault_settings()
        assert not cfg.run_id.endswith("davidson")


@pytest.mark.data("word_cache")  # fake_vectors: random vectors for the words of the real word cache
def test_smoke_run_on_davidson_cache(tmp_path, monkeypatch, fake_vectors):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    report = _davidson_cache(tmp_path)
    cfg = load_config(CONFIGS / "birnn_attn.yaml", dataset="davidson", epochs=1, limit=16, device="cpu")
    out = tmp_path / "run"
    res = run(cfg, out, vectors=fake_vectors)
    assert res["run_id"] == "birnn_attn_3c_lam0_s42_lim16_ep1_davidson"
    assert res["data"] == {"source_sha256": "s" * 64, "divisions_sha256": "d" * 64,
                           "cache_sha256": report["cache_sha256"], "token_mode": "word", "dataset": "davidson"}
    assert sorted(p.name for p in out.iterdir()) == ["model.pt", "result.json", "test_predictions.jsonl"]
    result = json.loads((out / "result.json").read_text(encoding="utf8"))
    assert result == res and TrainConfig(**result["config"]) == cfg and result["config"]["dataset"] == "davidson"
    rows = _predictions(out)
    assert {r["post_id"] for r in rows} <= {f"davidson_{i}" for i in range(48, 72)}
    assert len(rows) == 16 and math.isfinite(res["epochs"][0]["train_loss"])


@pytest.mark.data("word_cache")  # fake_vectors: random vectors for the words of the real word cache
def test_davidson_prepare_builds_its_vocabulary_from_the_davidson_train_split(tmp_path, monkeypatch, fake_vectors):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    _davidson_cache(tmp_path)
    seen = {}

    def fake_subset(words):
        seen["words"] = set(words)
        known = sorted(words)[1:]  # one word without a vector stands for "unk", as in GloVe
        return {**{w: np.zeros(300, np.float32) for w in known}, "unk": np.zeros(300, np.float32)}

    monkeypatch.setattr(glove, "cached_subset", fake_subset)
    data = train.prepare(load_config(CONFIGS / "birnn_attn.yaml", dataset="davidson"))
    from hxrepro.data import davidson

    cache = davidson.load_cache("word")
    assert seen["words"] == {w for p in cache.values() if p.split == "train" for w in p.tokens}
    assert {s: len(e) for s, e in data.examples.items()} == {"train": 24, "val": 24, "test": 24}
    # paper mode cannot build ground truth for toxic posts without rationales; Davidson needs none
    assert train.prepare(load_config(CONFIGS / "birnn_attn.yaml", dataset="davidson", mode="paper"),
                         vectors=fake_vectors).data_provenance["dataset"] == "davidson"


def test_davidson_bert_cache_tokenizer_must_match_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    _davidson_cache(tmp_path, "bert", tokenizer="google-bert/bert-base-uncased")
    cfg = load_config(CONFIGS / "bert.yaml", dataset="davidson", bert_name="some/other-bert")
    with pytest.raises(ValueError, match="some/other-bert"):
        train.prepare(cfg)
    ok = train.prepare(load_config(CONFIGS / "bert.yaml", dataset="davidson"))
    assert ok.data_provenance["token_mode"] == "bert" and ok.vocab is None


def test_a_missing_davidson_cache_or_report_names_the_command_that_builds_it(tmp_path, monkeypatch):
    from hxrepro.data import davidson

    data = tmp_path / "data dir"  # a path with a space, as D:\ML KHMT2\Lab 03\data: the command quotes it
    monkeypatch.setenv("HX_DATA_DIR", str(data))
    command = f'hx data --cache-from "{data / "cache"}" --davidson'  # the safe rebuild: HateXplain's caches are kept
    assert davidson.build_command() == command
    cfg = load_config(CONFIGS / "birnn_attn.yaml", dataset="davidson")
    with pytest.raises(FileNotFoundError) as missing:  # no cache
        train.prepare(cfg)
    assert str(missing.value) == f"{davidson.cache_path('word')} not found; run `{command}`"
    _davidson_cache(data)
    davidson._report_path("word").unlink()  # the cache is there, its report is not: the same command
    with pytest.raises(FileNotFoundError) as missing:
        train.prepare(cfg)
    assert str(missing.value) == f"{davidson._report_path('word')} not found; run `{command}`"
