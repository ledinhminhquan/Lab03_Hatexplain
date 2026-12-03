"""R0: the released BERT-HateXplain checkpoint, loaded and scored through our pipeline.

The slow tests need the checkpoint; the adapter's attention slice is also checked on a tiny model.
"""
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from hxrepro.data.batching import LABELS, make_examples, make_loader


@pytest.fixture(scope="module")
def released():
    from hxrepro import r0_checkpoint

    return r0_checkpoint.load()


MAIN_COMMIT = "e487c81b768c7532bf474bd5e486dedea4cf3848"  # the checkpoint repo's main branch used for R0


def test_load_pins_the_checkpoint_revision(monkeypatch):
    from hxrepro import r0_checkpoint

    calls = []

    class FakeModel:
        config = type("Config", (), {"id2label": {0: "hate speech", 1: "normal", 2: "offensive"}, "num_labels": 3})

    def from_pretrained(result):
        def load(name, **kwargs):
            calls.append((name, kwargs))
            return result
        return load

    monkeypatch.setattr(r0_checkpoint, "AutoModelForSequenceClassification",
                        type("Models", (), {"from_pretrained": staticmethod(from_pretrained(FakeModel()))}))
    monkeypatch.setattr(r0_checkpoint, "AutoTokenizer",
                        type("Tokenizers", (), {"from_pretrained": staticmethod(from_pretrained(object()))}))
    r0_checkpoint.load()
    (model_name, model_kwargs), (tokenizer_name, tokenizer_kwargs) = calls
    assert model_name == tokenizer_name == r0_checkpoint.CHECKPOINT
    assert model_kwargs["revision"] == tokenizer_kwargs["revision"] == MAIN_COMMIT
    assert model_kwargs["use_safetensors"] is False  # main holds pytorch_model.bin only


def test_result_names_the_checkpoint_revision_and_file():
    from hxrepro import r0_checkpoint

    model = type("Model", (), {"config": type("Config", (), {"_commit_hash": MAIN_COMMIT})})
    assert r0_checkpoint.checkpoint_provenance(model) == {
        "checkpoint": "Hate-speech-CNERG/bert-base-uncased-hatexplain",
        "checkpoint_revision": MAIN_COMMIT,
        "checkpoint_file": "pytorch_model.bin",
    }


def test_adapter_returns_the_cls_row_of_every_head_of_the_last_layer():
    from transformers import BertConfig, BertForSequenceClassification

    from hxrepro.r0_checkpoint import HFBertAdapter

    torch.manual_seed(0)
    config = BertConfig(vocab_size=200, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                        intermediate_size=37, num_labels=3, attn_implementation="eager", initializer_range=0.1)
    model = BertForSequenceClassification(config).eval()
    ids = torch.randint(103, 200, (3, 128), generator=torch.Generator().manual_seed(0))
    for row, n in enumerate([128, 20, 5]):  # [CLS] ... [SEP], then padding
        ids[row, 0], ids[row, n - 1], ids[row, n:] = 101, 102, 0
    mask = ids > 0
    with torch.no_grad():
        out = HFBertAdapter(model)(ids, mask)
        ref = model(ids, attention_mask=mask.long(), output_attentions=True)
    assert torch.equal(out.logits, ref.logits)
    assert out.attention.shape == (3, 4, 128) and torch.equal(out.attention, ref.attentions[-1][:, :, 0, :])
    # a wrong layer, query row or axis would differ
    for wrong in (ref.attentions[0][:, :, 0, :], ref.attentions[-1][:, :, 1, :], ref.attentions[-1][:, :, :, 0]):
        assert not torch.allclose(out.attention, wrong)
    visible = (out.attention * mask[:, None, :]).sum(-1)  # each [CLS] row is a distribution over visible ids
    assert torch.allclose(visible, torch.ones_like(visible), atol=1e-5)


@pytest.fixture
def tiny_r0(monkeypatch):
    """``hxrepro.r0_checkpoint`` with a tiny random BERT in place of the released checkpoint, the first 40 posts
    of every split, and stubbed explanations and ERASER scores (they have their own tests)."""
    from transformers import BertConfig, BertForSequenceClassification

    from hxrepro import r0_checkpoint, train
    from hxrepro.evaluate import eraser, explain

    torch.manual_seed(0)
    tiny = BertForSequenceClassification(BertConfig(vocab_size=30522, hidden_size=32, num_hidden_layers=2,
                                                    num_attention_heads=2, intermediate_size=37, num_labels=3,
                                                    attn_implementation="eager")).eval()
    monkeypatch.setattr(r0_checkpoint, "load", lambda: (tiny, None))
    monkeypatch.setattr(r0_checkpoint, "prepare", lambda cfg: train.prepare(replace(cfg, limit=40)))
    monkeypatch.setattr(explain, "explanation_records", lambda model, cfg, examples: ([], {"n_posts": 0}))
    monkeypatch.setattr(eraser, "write_ground_truth", lambda posts, out_dir: None)
    monkeypatch.setattr(eraser, "score_explanations",
                        lambda records, stats, gt_dir, out_dir: {"summary": {}, "explanation_stats": stats})
    monkeypatch.setattr("hxrepro.evaluate.performance.CI_RESAMPLES", 20)  # 1,000 in the real run
    return r0_checkpoint


@pytest.mark.data("bert_cache")
def test_r0_result_holds_bootstrap_cis_and_the_data_and_code_it_used(tiny_r0, tmp_path):
    from hxrepro import paths, provenance
    from hxrepro.evaluate.performance import performance_ci

    result = tiny_r0.run(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "test_predictions.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(rows) == 40
    assert result["test_ci"] == performance_ci([r["label"] for r in rows], np.array([r["probs"] for r in rows]))
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf8"))["test_ci"] == result["test_ci"]
    report = json.loads((paths.cache_dir() / "aligned_bert.report.json").read_text(encoding="utf8"))
    assert (result["data"]["token_mode"], result["data"]["cache_sha256"]) == ("bert", report["cache_sha256"])
    assert result["env"]["code"] == provenance.code_version()


@pytest.mark.data("bert_cache")
def test_r0_removes_the_results_of_an_earlier_evaluation_before_writing(tiny_r0, monkeypatch, tmp_path):
    from hxrepro.evaluate import eraser, explain

    stale = ("bias_scores.json", "eraser_scores.json", "explanations_top5.jsonl", "result.json")
    for name in stale:
        (tmp_path / name).write_text('{"test": {}}' if name == "result.json" else "{}", encoding="utf8")
    listing = {}

    def explanation_records(model, cfg, examples):  # the long part: a crash here leaves the earlier result whole
        listing["while evaluating"] = sorted(p.name for p in tmp_path.iterdir())
        return [], {"n_posts": 0}

    def score_explanations(records, stats, gt_dir, out_dir):  # the first step that writes into the directory
        listing["before writing"] = sorted(p.name for p in out_dir.iterdir())
        (out_dir / "eraser_scores.json").write_text('{"summary": {}}', encoding="utf8")
        return {"summary": {}, "explanation_stats": stats}

    monkeypatch.setattr(explain, "explanation_records", explanation_records)
    monkeypatch.setattr(eraser, "score_explanations", score_explanations)
    result = tiny_r0.run(tmp_path)
    assert listing == {"while evaluating": list(stale), "before writing": []}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["eraser_scores.json", "result.json", "test_predictions.jsonl"]
    new = json.loads((tmp_path / "result.json").read_text(encoding="utf8"))
    assert new["run_id"] == result["run_id"]  # the stale one had no run id


@pytest.mark.slow
@pytest.mark.data("bert_cache")
def test_id2label_matches_class_order(released):
    model, _ = released
    labels = [model.config.id2label[i].replace(" ", "") for i in range(model.config.num_labels)]
    assert labels == LABELS[3]


@pytest.mark.slow
@pytest.mark.data("bert_cache")
def test_probabilities_and_attentions_on_test_posts(released):
    from hxrepro.data.align import load_cache

    model, _ = released
    posts = [p for p in load_cache("bert").values() if p.split == "test"][:8]
    batch = next(iter(make_loader(make_examples(posts, 3, "faithful", "bert", None), 8, 128)))
    model.eval()
    with torch.no_grad():
        out = model(batch["input_ids"], attention_mask=batch["mask"].long(), output_attentions=True)
    probs = torch.softmax(out.logits, dim=-1).numpy()
    assert probs.shape == (8, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)
    assert out.attentions is not None and all(a is not None for a in out.attentions)


@pytest.mark.slow
@pytest.mark.data("bert_cache")
def test_adapter_returns_last_layer_cls_attention(released):
    from hxrepro.data.align import load_cache
    from hxrepro.r0_checkpoint import HFBertAdapter

    model, _ = released
    posts = [p for p in load_cache("bert").values() if p.split == "test"][:4]
    batch = next(iter(make_loader(make_examples(posts, 3, "faithful", "bert", None), 4, 128)))
    model.eval()
    with torch.no_grad():
        out = HFBertAdapter(model)(batch["input_ids"], batch["mask"])
        ref = model(batch["input_ids"], attention_mask=batch["mask"].long(), output_attentions=True)
    assert out.logits.shape == (4, 3)
    assert out.attention.shape == (4, 12, 128)  # every head of the last of 12 layers, [CLS] query row
    assert torch.equal(out.attention, ref.attentions[-1][:, :, 0, :])
