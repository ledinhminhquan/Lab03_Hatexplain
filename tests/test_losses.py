"""Classification and attention losses: known values and equivalence with the original code."""
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from hxrepro.config import load_config
from hxrepro.data.gt_attention import gt_attention
from hxrepro.losses import attention_loss, classification_loss, total_loss
from hxrepro.models import ModelOutput
from hxrepro.models.factory import build_model
from hxrepro.paths import REPO_ROOT
from _original import losses as original_losses
from _original import models as original_models
from _original.losses import masked_cross_entropy

BERT_HATEXPLAIN = REPO_ROOT / "configs" / "bert_hatexplain.yaml"
BIRNN_HATEXPLAIN = REPO_ROOT / "configs" / "birnn_hatexplain.yaml"


def _gt23():  # 23 tokens, 5 of them selected by all three annotators
    m = np.array([1] * 5 + [0] * 18, dtype=float)
    e = np.exp(m - m.max())
    return e / e.sum()


def _gt_and_mask():
    gt = torch.tensor(_gt23()).unsqueeze(0)
    return gt, torch.ones(1, 23, dtype=torch.bool)


def test_faithful_known_values():
    gt, mask = _gt_and_mask()
    uniform = torch.full((1, 23), 1 / 23)
    concentrated = torch.tensor([[0.2] * 5 + [0.0] * 18])
    assert attention_loss(uniform, gt, mask, "faithful").item() == pytest.approx(3.1355, abs=1e-3)
    assert attention_loss(concentrated, gt, mask, "faithful").item() == pytest.approx(3.0965, abs=1e-3)


def test_paper_minimum_at_gt():
    gt, mask = _gt_and_mask()
    assert attention_loss(gt.float(), gt, mask, "paper").item() == pytest.approx(3.0227, abs=1e-3)


def test_faithful_matches_original():
    g = torch.Generator().manual_seed(0)
    b, t = 5, 12
    att = torch.softmax(torch.randn(b, t, generator=g), dim=-1)
    target = torch.softmax(torch.randn(b, t, generator=g), dim=-1)
    lengths = torch.tensor([12, 7, 3, 10, 5])
    mask = torch.arange(t)[None, :] < lengths[:, None]
    expected = masked_cross_entropy(att, target, mask)
    assert attention_loss(att, target, mask, "faithful").item() == pytest.approx(expected.item(), rel=1e-6)


def test_heads_sum_vs_mean():
    gt, mask = _gt_and_mask()
    one = torch.softmax(torch.randn(1, 23, generator=torch.Generator().manual_seed(1)), dim=-1)
    six = one.unsqueeze(1).repeat(1, 6, 1)
    faithful_one = attention_loss(one, gt, mask, "faithful").item()
    assert attention_loss(six, gt, mask, "faithful", num_heads=6).item() == pytest.approx(6 * faithful_one, rel=1e-6)
    paper_one = attention_loss(one, gt, mask, "paper").item()
    assert attention_loss(six, gt, mask, "paper", num_heads=6).item() == pytest.approx(paper_one, rel=1e-6)


def test_only_first_num_heads_used():
    gt, mask = _gt_and_mask()
    heads = torch.softmax(torch.randn(1, 6, 23, generator=torch.Generator().manual_seed(2)), dim=-1)
    two = attention_loss(heads, gt, mask, "faithful", num_heads=2).item()
    expected = sum(attention_loss(heads[:, h], gt, mask, "faithful").item() for h in range(2))
    assert two == pytest.approx(expected, rel=1e-6)


def test_padding_does_not_matter():
    gt, _ = _gt_and_mask()
    att = torch.softmax(torch.randn(1, 23, generator=torch.Generator().manual_seed(3)), dim=-1)
    pad = lambda x, v: torch.cat([x, torch.full((1, 5), v, dtype=x.dtype)], dim=1)
    mask = torch.cat([torch.ones(1, 23, dtype=torch.bool), torch.zeros(1, 5, dtype=torch.bool)], dim=1)
    for mode in ("faithful", "paper"):
        assert attention_loss(pad(att, 0.7), pad(gt, 0.3), mask, mode).item() == pytest.approx(
            attention_loss(att, gt, torch.ones(1, 23, dtype=torch.bool), mode).item(), rel=1e-6
        )


def test_bad_mode_raises():
    gt, mask = _gt_and_mask()
    with pytest.raises(ValueError):
        attention_loss(gt, gt, mask, "bogus")


def test_classification_loss_weights():
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 0.2, 0.3]])
    labels = torch.tensor([0, 2])
    w = torch.tensor([1.0, 2.0, 3.0])
    assert classification_loss(logits, labels, None).item() == pytest.approx(F.cross_entropy(logits, labels).item())
    assert classification_loss(logits, labels, w).item() == pytest.approx(
        F.cross_entropy(logits, labels, weight=w).item()
    )


def test_total_loss_combines():
    b, t = 2, 6
    logits = torch.randn(b, 3)
    att = torch.softmax(torch.randn(b, t), dim=-1)
    batch = {
        "labels": torch.tensor([0, 1]),
        "att_vals": torch.softmax(torch.randn(b, t), dim=-1),
        "mask": torch.ones(b, t, dtype=torch.bool),
    }
    out = ModelOutput(logits=logits, attention=att)
    cls = classification_loss(logits, batch["labels"], None).item()
    att_l = attention_loss(att, batch["att_vals"], batch["mask"], "faithful").item()

    cfg = SimpleNamespace(train_att=True, att_lambda=100.0, mode="faithful", attention_loss_kind="faithful",
                          num_supervised_heads=6)
    loss, parts = total_loss(out, batch, cfg, None)
    assert loss.item() == pytest.approx(cls + 100.0 * att_l, rel=1e-5)
    assert parts["cls"] == pytest.approx(cls, rel=1e-5)
    assert parts["att"] == pytest.approx(att_l, rel=1e-5)
    assert parts["total"] == pytest.approx(loss.item(), rel=1e-6)

    cfg_off = SimpleNamespace(train_att=False, att_lambda=100.0, mode="faithful", attention_loss_kind="faithful",
                              num_supervised_heads=6)
    loss_off, parts_off = total_loss(out, batch, cfg_off, None)
    assert loss_off.item() == pytest.approx(cls, rel=1e-5)
    assert parts_off["att"] == 0.0


def _bert_batch(seed):
    """BERT-shaped model output and batch: [CLS] attention rows ``[4, 12, 20]`` of 12 distinct heads, posts of
    20, 13, 7 and 2 real tokens (the attention rows also weigh the padding, as BERT's do before masking)."""
    g = torch.Generator().manual_seed(seed)
    mask = torch.arange(20)[None, :] < torch.tensor([20, 13, 7, 2])[:, None]
    out = ModelOutput(logits=torch.randn(4, 3, generator=g),
                      attention=torch.softmax(torch.randn(4, 12, 20, generator=g), dim=-1))
    batch = {"labels": torch.tensor([0, 1, 2, 1]), "mask": mask,
             "att_vals": torch.softmax(torch.randn(4, 20, generator=g), dim=-1)}
    return out, batch


@pytest.mark.parametrize("lam", [100.0, 0.001])
def test_bert_hatexplain_loss_is_the_original_sum_over_six_heads(lam):
    cfg = load_config(BERT_HATEXPLAIN, att_lambda=lam)
    out, batch = _bert_batch(seed=0)
    weights = torch.tensor([1.0795518, 0.82139814, 1.1678787])  # the class weights of the original's JSON
    loss, parts = total_loss(out, batch, cfg, weights)
    # SC_weighted_BERT.forward (Models/bertModels.py L49-58): weighted cross entropy, then lambda times
    # masked_cross_entropy of each of the num_supervised_heads first heads, summed
    loss_att = 0
    for i in range(cfg.num_supervised_heads):
        loss_att += lam * masked_cross_entropy(out.attention[:, i], batch["att_vals"], batch["mask"])
    expected = torch.nn.CrossEntropyLoss(weight=weights)(out.logits, batch["labels"]) + loss_att
    assert cfg.num_supervised_heads == 6 and cfg.mode == "faithful"
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)
    assert parts["att"] == pytest.approx(loss_att.item() / lam, rel=1e-5)  # the unweighted attention loss


def test_paper_mode_averages_the_supervised_heads():
    cfg = load_config(BERT_HATEXPLAIN, mode="paper")
    out, batch = _bert_batch(seed=1)
    loss, parts = total_loss(out, batch, cfg, None)

    def paper_head(i):  # the paper's loss: -sum of target * log(attention) over the real tokens, batch mean
        per_post = [-(batch["att_vals"][b][m] * torch.log(out.attention[b, i][m])).sum()
                    for b, m in enumerate(batch["mask"])]
        return torch.stack(per_post).mean()

    att = torch.stack([paper_head(i) for i in range(6)]).mean()
    assert parts["att"] == pytest.approx(att.item(), rel=1e-5)
    assert loss.item() == pytest.approx((F.cross_entropy(out.logits, batch["labels"]) + 100 * att).item(), rel=1e-5)


def test_ce_kind_sums_heads_of_true_cross_entropy():
    # Option 2 on BERT: the true cross entropy of each head, the heads still summed as in faithful mode
    g = torch.Generator().manual_seed(4)
    t = 9
    attention = torch.softmax(torch.randn(2, 12, t, generator=g), dim=-1)  # 12 heads; the second post is padded
    mask = torch.arange(t)[None, :] < torch.tensor([9, 4])[:, None]
    target = torch.softmax(torch.randn(2, t, generator=g), dim=-1)

    def true_cross_entropy(h):  # -sum of target * log(attention) over the real tokens, batch mean
        per_post = [-(target[b][m] * torch.log(attention[b, h][m])).sum() for b, m in enumerate(mask)]
        return torch.stack(per_post).mean()

    want = sum(true_cross_entropy(h) for h in range(6))
    got = attention_loss(attention, target, mask, "faithful", num_heads=6, kind="ce")
    assert got.item() == pytest.approx(want.item(), rel=1e-6)
    # total_loss takes the kind from the config (att_loss "ce" in faithful mode: Option 2's B1 fix)
    cfg = load_config(BERT_HATEXPLAIN, att_loss="ce")
    out = ModelOutput(logits=torch.randn(2, 3, generator=g), attention=attention)
    batch = {"labels": torch.tensor([0, 2]), "att_vals": target, "mask": mask}
    loss, parts = total_loss(out, batch, cfg, None)
    assert parts["att"] == pytest.approx(want.item(), rel=1e-6)
    assert loss.item() == pytest.approx((F.cross_entropy(out.logits, batch["labels"]) + 100 * want).item(), rel=1e-5)


@pytest.mark.parametrize("mode, other", [("faithful", "ce"), ("paper", "faithful")])
def test_kind_none_keeps_old_losses(mode, other):
    out, batch = _bert_batch(seed=3)
    args = (out.attention, batch["att_vals"], batch["mask"], mode, 6)
    old = attention_loss(*args)  # no kind: what every run before att_loss computed
    assert torch.equal(attention_loss(*args, kind=None), old)
    assert torch.equal(attention_loss(*args, kind={"faithful": "faithful", "paper": "ce"}[mode]), old)
    if mode == "faithful":  # the original: masked_cross_entropy of each head, summed
        want = sum(masked_cross_entropy(out.attention[:, h], batch["att_vals"], batch["mask"]) for h in range(6))
    else:  # the paper: -sum of target * log(attention) of each head, averaged over the heads
        want = torch.stack([torch.stack([-(batch["att_vals"][b][m] * torch.log(out.attention[b, h][m])).sum()
                                         for b, m in enumerate(batch["mask"])]).mean() for h in range(6)]).mean()
    assert old.item() == pytest.approx(want.item(), rel=1e-6)
    assert attention_loss(*args, kind=other).item() != pytest.approx(old.item(), rel=1e-3)  # the switch acts
    with pytest.raises(ValueError, match="kind"):
        attention_loss(*args, kind="kl")


def test_ce_loss_finite_with_zero_attention():
    # a real token with exactly 0 attention: log 0 is -inf where the target weighs it, and 0 x log 0 is NaN where
    # it does not (a [CLS] of paper-mode ground truth); the clamp at 1e-12 keeps loss and gradient finite
    att = torch.tensor([[0.0, 0.0, 0.5, 0.5]], requires_grad=True)
    target = torch.tensor([[0.0, 0.5, 0.25, 0.25]])
    mask = torch.ones(1, 4, dtype=torch.bool)
    want = -(0.5 * math.log(1e-12) + 0.5 * math.log(0.5))
    for mode in ("faithful", "paper"):
        loss = attention_loss(att, target, mask, mode, kind="ce")
        assert loss.item() == pytest.approx(want, rel=1e-6)
        att.grad = None
        loss.backward()
        assert torch.isfinite(att.grad).all()
    # lambda 100 and a sharp ground truth: Option 2's proposed arm, whose target gt_attention builds at the
    # configuration's tau 0.2 (total_loss itself reads no tau), the 0 attention on a token two annotators chose
    cfg = load_config(BIRNN_HATEXPLAIN, att_loss="ce", tau=0.2)
    sharp = torch.tensor(gt_attention([[0, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], "offensive", cfg.mode, tau=cfg.tau),
                         dtype=torch.float32)[None]
    assert sharp[0, 1] > 0.5  # sharper than tau 1 would make it
    want = -sum(t * math.log(max(a, 1e-12)) for t, a in zip(sharp[0].tolist(), att[0].tolist()))
    out = ModelOutput(logits=torch.zeros(1, 3, requires_grad=True), attention=att)
    loss, parts = total_loss(out, {"labels": torch.tensor([0]), "att_vals": sharp, "mask": mask}, cfg, None)
    loss.backward()
    assert all(math.isfinite(value) for value in parts.values()) and parts["att"] == pytest.approx(want, rel=1e-6)
    assert torch.isfinite(att.grad).all() and torch.isfinite(out.logits.grad).all()


def test_supervision_needs_an_attention_output():
    out, batch = _bert_batch(seed=2)
    with pytest.raises(ValueError, match="no attention"):
        total_loss(ModelOutput(logits=out.logits, attention=None), batch, load_config(BERT_HATEXPLAIN), None)


def test_birnn_hatexplain_total_loss_matches_original_forward(monkeypatch):
    # the original BiAtt_RNN.forward reaches masked_cross_entropy through ``from .utils import ...``, which the
    # verbatim copy leaves out: inject the verbatim copy of that function into the oracle module
    monkeypatch.setattr(original_models, "masked_cross_entropy", original_losses.masked_cross_entropy, raising=False)
    cfg = load_config(BIRNN_HATEXPLAIN, att_lambda=100.0, batch_size=4, hidden_size=8)
    assert cfg.train_att and cfg.mode == "faithful"
    weights = [1.0795518, 0.82139814, 1.1678787]
    vocab, t = 30, 12
    emb = np.random.default_rng(0).normal(size=(vocab, 300)).astype(np.float32)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, vocab, (4, t), generator=g)
    for row, n in enumerate([12, 9, 5, 2]):
        ids[row, n:] = 0
    mask = ids > 0
    batch = {"labels": torch.tensor([0, 1, 2, 1]), "mask": mask,
             "att_vals": torch.softmax(torch.randn(4, t, generator=g), dim=-1)}

    port = build_model(cfg, emb).eval()
    params = {"hidden_size": cfg.hidden_size, "batch_size": cfg.batch_size, "drop_embed": cfg.drop_embed,
              "drop_fc": cfg.drop_fc, "drop_hidden": cfg.drop_hidden, "embed_size": 300, "vocab_size": vocab,
              "seq_model": cfg.seq_model, "weights": weights, "train_embed": cfg.train_embed, "num_classes": 3,
              "attention": "softmax", "max_length": t, "att_lambda": cfg.att_lambda, "train_att": True}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        orig = original_models.BiAtt_RNN(params, emb, False).eval()
        missing, unexpected = orig.load_state_dict(port.state_dict(), strict=False)
        assert not unexpected and all(name.startswith(("linear1", "linear2")) for name in missing)
        want = orig(ids, mask, attention_vals=batch["att_vals"], labels=batch["labels"], device="cpu")[0]
    loss, parts = total_loss(port(ids, mask), batch, cfg, torch.tensor(weights))
    assert loss.item() == pytest.approx(want.item(), abs=1e-5) and parts["att"] > 0
