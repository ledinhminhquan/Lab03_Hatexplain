"""Model ports: interface, the original's quirks, equivalence with the verbatim originals, BERT attention."""
import warnings
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel

from hxrepro.models import ModelOutput
from hxrepro.models.bert import SupervisedAttentionBert
from hxrepro.models.factory import build_model
from _original import models as original

VOCAB, EMBED, HIDDEN, BATCH, T = 50, 300, 8, 4, 128
LENGTHS = [128, 60, 7, 1]  # real tokens per row of the test batch, then "post" padding
RNN_MODELS = ["birnn", "birnn_attn", "cnn_gru"]


@dataclass
class _Cfg:
    """Stand-in for ``hxrepro.config.TrainConfig`` (Task 10): the fields ``build_model`` reads,
    with the plan's names and defaults (``batch_size`` and ``hidden_size`` made tiny)."""

    model: str = "birnn"
    num_classes: int = 3
    batch_size: int = BATCH
    hidden_size: int | None = HIDDEN
    seq_model: str = "lstm"
    drop_embed: float = 0.0
    drop_fc: float = 0.0
    drop_hidden: float = 0.0
    train_embed: bool = False
    dropout_bert: float = 0.1
    bert_name: str = "google-bert/bert-base-uncased"
    supervised_layer_pos: int = 11


@pytest.fixture
def tiny_cfgs():
    return {name: _Cfg(model=name) for name in RNN_MODELS}


@pytest.fixture
def emb():
    return np.random.default_rng(0).normal(size=(VOCAB, EMBED)).astype(np.float32)


@pytest.fixture
def ids():
    x = torch.randint(1, VOCAB, (BATCH, T), generator=torch.Generator().manual_seed(0))
    for row, n in enumerate(LENGTHS):
        x[row, n:] = 0
    return x


@pytest.fixture
def mask(ids):
    return ids > 0


def _input_of(module, model, ids, mask):
    """The tensor ``module`` receives during ``model(ids, mask)``."""
    seen = []
    handle = module.register_forward_hook(lambda mod, args, out: seen.append(args[0].detach()))
    try:
        model(ids, mask)
    finally:
        handle.remove()
    return seen[0]


def _quiet(fn, *args):
    """Run original code, hiding the warnings it triggers on a modern PyTorch."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args)


def test_shapes_all_models(tiny_cfgs, emb, ids, mask):
    for name in RNN_MODELS:
        out = build_model(tiny_cfgs[name], emb)(ids, mask)
        assert isinstance(out, ModelOutput) and out.logits.shape == (BATCH, 3)
        if name == "birnn_attn":
            assert out.attention.shape == (BATCH, T)
        else:
            assert out.attention is None


def test_single_post_batch_keeps_batch_axis(tiny_cfgs, emb, ids, mask):
    # the original CNN_GRU squeezes every size-1 axis, so one post gave logits of shape [C]
    for name in RNN_MODELS:
        assert build_model(tiny_cfgs[name], emb)(ids[:1], mask[:1]).logits.shape == (1, 3)


def test_attention_masked_and_normalised(tiny_cfgs, emb, ids, mask):
    a = build_model(tiny_cfgs["birnn_attn"], emb).eval()(ids, mask).attention
    assert torch.allclose(a.sum(1), torch.ones(BATCH)) and (a[~mask] == 0).all()


def test_attention_follows_given_mask(tiny_cfgs, emb):
    # paper-mode explanations feed an emptied post as all-pad ids with the mask switched on at position 0
    ids = torch.zeros(1, T, dtype=torch.long)
    mask = torch.zeros(1, T, dtype=torch.bool)
    mask[0, 0] = True
    out = build_model(tiny_cfgs["birnn_attn"], emb).eval()(ids, mask)
    assert out.attention[0, 0] == 1 and torch.isfinite(out.logits).all()


def test_fc_width_quirk(tiny_cfgs, emb):
    model = build_model(tiny_cfgs["birnn_attn"], emb)
    assert model.linear.out_features == tiny_cfgs["birnn_attn"].batch_size == model.out.in_features


@pytest.mark.parametrize("name", ["birnn", "birnn_attn"])
def test_sample_level_embedding_dropout(name, emb):
    ids = torch.randint(1, VOCAB, (16, T), generator=torch.Generator().manual_seed(1))
    clean = torch.from_numpy(emb)[ids]

    def rnn_input(p):
        model = build_model(_Cfg(model=name, drop_embed=p), emb).train()
        torch.manual_seed(0)
        return _input_of(model.seq_model, model, ids, ids > 0)

    assert (rnn_input(1.0) == 0).all()
    assert torch.equal(rnn_input(0.0), clean)
    x = rnn_input(0.5)
    dropped = [bool((x[i] == 0).all()) for i in range(len(ids))]
    assert all(d or torch.equal(x[i], 2 * clean[i]) for i, d in enumerate(dropped))
    assert 0 < sum(dropped) < len(ids)


def test_cnn_gru_drops_whole_token_vectors(emb):
    # the original applies Dropout2d straight to [B, T, E]: PyTorch drops each (post, position) vector
    ids = torch.randint(1, VOCAB, (2, T), generator=torch.Generator().manual_seed(1))
    clean = torch.from_numpy(emb)[ids]
    model = build_model(_Cfg(model="cnn_gru", drop_embed=0.5), emb).train()
    torch.manual_seed(0)
    x = _input_of(model.conv1, model, ids, ids > 0).permute(0, 2, 1)  # conv input is [B, E, T]
    dropped = (x == 0).all(-1)
    assert torch.equal(x[~dropped], 2 * clean[~dropped])
    assert dropped.any(1).all() and (~dropped).any(1).all()


@pytest.mark.parametrize("train_embed", [False, True])
def test_embedding_starts_from_matrix(train_embed, emb):
    for name in RNN_MODELS:
        weight = build_model(_Cfg(model=name, train_embed=train_embed), emb).embedding.weight
        assert torch.equal(weight, torch.from_numpy(emb)) and weight.requires_grad is train_embed


_UNUSED_IN_ORIGINAL = {"linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias"}


def _original_model(cfg, emb):
    """The verbatim original of ``build_model(cfg, emb)`` (weights not loaded yet)."""
    params = {
        "hidden_size": cfg.hidden_size, "batch_size": cfg.batch_size, "drop_embed": cfg.drop_embed,
        "drop_fc": cfg.drop_fc, "drop_hidden": cfg.drop_hidden, "embed_size": EMBED, "vocab_size": VOCAB,
        "seq_model": cfg.seq_model, "weights": [1.0, 1.0, 1.0], "train_embed": False, "num_classes": 3,
        "attention": "softmax", "max_length": T, "att_lambda": 0.0, "train_att": False,
    }
    if cfg.model == "birnn":
        return _quiet(original.BiRNN, params, emb)
    if cfg.model == "birnn_attn":
        return _quiet(original.BiAtt_RNN, params, emb, False)
    return _quiet(original.CNN_GRU, params, emb)


@pytest.mark.parametrize(
    "name,seq_model",
    [("birnn", "lstm"), ("birnn", "gru"), ("birnn_attn", "lstm"), ("birnn_attn", "gru"), ("cnn_gru", "gru")],
)
def test_matches_original(name, seq_model, emb, ids, mask):
    cfg = _Cfg(model=name, seq_model=seq_model, drop_embed=0.5, drop_fc=0.3, drop_hidden=0.2)
    port = build_model(cfg, emb)
    orig = _original_model(cfg, emb)
    missing, unexpected = orig.load_state_dict(port.state_dict(), strict=False)
    # BiAtt_RNN and CNN_GRU inherit BiRNN's linear1/linear2 but never use them
    assert not unexpected and set(missing) == (set() if name == "birnn" else _UNUSED_IN_ORIGINAL)
    for training in (False, True):  # train mode: same seed -> same dropout masks
        port.train(training)
        orig.train(training)
        torch.manual_seed(1)
        got = port(ids, mask)
        torch.manual_seed(1)
        want = _quiet(orig, ids, mask)
        assert torch.allclose(got.logits, want[0], atol=1e-6)
        if name == "birnn_attn":
            assert torch.allclose(got.attention, want[1], atol=1e-6)


def test_birnn_attn_gives_nan_without_a_visible_token_like_the_original(emb):
    # the original masks with eij[~mask] = -inf, so a row whose mask is all False has a softmax over no
    # position: NaN attention, NaN logits (the faithful explanation path depends on it)
    cfg = _Cfg(model="birnn_attn")
    port = build_model(cfg, emb).eval()
    orig = _original_model(cfg, emb)
    orig.load_state_dict(port.state_dict(), strict=False)
    orig.eval()
    ids = torch.zeros(2, T, dtype=torch.long)  # row 0: all padding; row 1: three tokens
    ids[1, :3] = torch.tensor([5, 6, 7])
    with torch.no_grad():
        got = port(ids, ids > 0)
        want = _quiet(orig, ids, ids > 0)
    assert torch.isnan(got.logits[0]).all() and torch.isnan(got.attention[0]).all()
    assert torch.isnan(want[0][0]).all() and torch.isnan(want[1][0]).all()
    assert torch.isfinite(got.logits[1]).all() and torch.allclose(got.logits[1], want[0][1], atol=1e-6)


def test_build_model_rejects_bad_config(emb):
    with pytest.raises(ValueError, match="model must be one of"):
        build_model(_Cfg(model="lstm_bad"), emb)
    with pytest.raises(ValueError, match="embedding"):
        build_model(_Cfg(model="birnn"), None)
    with pytest.raises(ValueError, match="hidden_size"):
        build_model(_Cfg(model="birnn_attn", hidden_size=None), emb)
    with pytest.raises(ValueError, match="seq_model"):
        build_model(_Cfg(model="birnn", seq_model="rnn"), emb)


def _tiny_bert_config(**kwargs):
    return BertConfig(
        vocab_size=VOCAB, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=37, **kwargs
    )


def _tiny_bert(supervised_layer_pos=1):
    torch.manual_seed(0)
    config = _tiny_bert_config(num_labels=3, attn_implementation="eager")
    return SupervisedAttentionBert(config, supervised_layer_pos=supervised_layer_pos)


def test_bert_tiny_returns_cls_attention(ids, mask):
    model = _tiny_bert().eval()
    out = model(ids, mask)
    assert out.logits.shape == (BATCH, 3) and out.attention.shape == (BATCH, 2, T)
    ref = model.bert(ids, attention_mask=mask.long(), output_attentions=True)
    assert torch.allclose(out.attention, ref.attentions[1][:, :, 0, :])  # [CLS] row of every head, layer 1
    assert torch.allclose(out.logits, model.classifier(ref.pooler_output))  # eval: dropout is the identity
    assert torch.allclose(out.attention.sum(-1), torch.ones(BATCH, 2), atol=1e-5)
    assert (out.attention.permute(0, 2, 1)[~mask] == 0).all()  # padding receives no attention


@pytest.mark.parametrize("missing", [None, ()], ids=["none", "empty"])  # () is what transformers 5 gives under SDPA
def test_bert_fails_loudly_without_attentions(monkeypatch, missing, ids, mask):
    model = _tiny_bert()
    forward = model.bert.forward

    def forward_without_attentions(*args, **kwargs):
        out = forward(*args, **kwargs)
        out.attentions = missing
        return out

    monkeypatch.setattr(model.bert, "forward", forward_without_attentions)
    with pytest.raises(RuntimeError, match="eager"):
        model(ids, mask)


def test_bert_rejects_missing_supervised_layer():
    with pytest.raises(ValueError, match="supervised_layer_pos"):
        _tiny_bert(supervised_layer_pos=2)


def test_build_model_loads_bert_with_eager_attention(tmp_path, ids, mask):
    torch.manual_seed(0)
    BertModel(_tiny_bert_config()).save_pretrained(tmp_path)
    cfg = _Cfg(model="bert", bert_name=str(tmp_path), num_classes=2, dropout_bert=0.3, supervised_layer_pos=1)
    model = build_model(cfg, None)
    assert isinstance(model, SupervisedAttentionBert) and model.supervised_layer_pos == 1
    assert model.config._attn_implementation == "eager" and model.config.num_labels == 2
    assert model.config.hidden_dropout_prob == 0.3 and model.dropout.p == 0.3
    out = model.eval()(ids, mask)
    assert out.logits.shape == (BATCH, 2) and out.attention.shape == (BATCH, 2, T)


def test_build_model_pins_the_revision_of_bert_base_only(monkeypatch):
    from hxrepro.models import factory

    loads = []
    monkeypatch.setattr(SupervisedAttentionBert, "from_pretrained",
                        staticmethod(lambda name, **kwargs: loads.append((name, kwargs)) or "loaded"))
    assert build_model(_Cfg(model="bert"), None) == build_model(_Cfg(model="bert", bert_name="some/other-bert"),
                                                                None) == "loaded"
    (default_name, pinned), (other_name, unpinned) = loads
    # the snapshot that data/hf_cache holds, so that a run that downloads bert-base (Colab) starts from the same weights
    assert factory.BERT_REVISION == "86b5e0934494bd15c9632b12f734a8a67f723594"
    assert (default_name, pinned.pop("revision")) == ("google-bert/bert-base-uncased", factory.BERT_REVISION)
    assert other_name == "some/other-bert" and "revision" not in unpinned and pinned == unpinned  # nothing else differs
    assert factory.bert_revision(_Cfg(model="bert")) == factory.BERT_REVISION
    assert factory.bert_revision(_Cfg(model="bert", bert_name="some/other-bert")) is None
    assert factory.bert_revision(_Cfg(model="birnn_attn")) is None  # no BERT, no revision


@pytest.mark.slow
def test_bert_base_checkpoint(ids, mask):
    _, info = SupervisedAttentionBert.from_pretrained(
        _Cfg().bert_name, num_labels=3, attn_implementation="eager", output_loading_info=True
    )
    assert sorted(info["missing_keys"]) == ["classifier.bias", "classifier.weight"]  # pooler comes from the checkpoint
    with torch.no_grad():
        out = build_model(_Cfg(model="bert"), None).eval()(ids[:2], mask[:2])
    assert out.logits.shape == (2, 3) and out.attention.shape == (2, 12, T)
