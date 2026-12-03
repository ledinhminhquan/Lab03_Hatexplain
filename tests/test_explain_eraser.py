"""[Attn] explanations, contrast inputs and ERASER scoring.

Equivalence is checked against verbatim copies of the original code (``tests/_original/explain.py``).
The models are tiny and randomly initialised, so no checkpoint or GloVe file is needed; the scorer is
the vendored, unmodified ``metrics.py``. The runs that ``hx explain`` reads live in a data directory of
made-up caches (words ``t*`` or ids of the tiny BERT, never a real post).
"""
import copy
import json
import math
import zlib
from dataclasses import asdict, replace
from functools import partial

import numpy as np
import pandas as pd
import pytest
import torch
import transformers
from torch import nn
from transformers import BertConfig, BertModel

from hxrepro import cli, paths, train
from hxrepro.config import TrainConfig
from hxrepro.data import align, glove
from hxrepro.data.align import AlignedPost
from hxrepro.data.batching import LABELS, Example, make_loader
from hxrepro.evaluate import eraser, explain
from hxrepro.evaluate.explain import (Prediction, contrast_inputs, explanation_records, nan_guarded_softmax,
                                      token_scores, topk_indices)
from hxrepro.evaluate.performance import softmax_np
from hxrepro.models import ModelOutput
from hxrepro.models.bert import SupervisedAttentionBert
from hxrepro.models.factory import build_model
from _original import explain as original
from _original import model_utils as original_utils

VOCAB = 50  # word ids of the tiny BiRNN-Attn (0 = <pad>)
BERT_VOCAB = 200  # ids of the tiny BERT; 101/102 are [CLS]/[SEP]
SCORE_KEYS = ("classification_scores", "sufficiency_classification_scores", "comprehensiveness_classification_scores")
SPLITS = ("train", "val", "test")


def _rnn_cfg(batch_size=4):
    return TrainConfig(variant="tiny_birnn_attn", model="birnn_attn", learning_rate=1e-3, batch_size=batch_size,
                       hidden_size=8)


def _bert_cfg(batch_size=4):
    return TrainConfig(variant="tiny_bert", model="bert", learning_rate=2e-5, batch_size=batch_size,
                       supervised_layer_pos=1)


def _birnn_attn(cfg, embeddings):
    torch.manual_seed(0)
    return build_model(cfg, embeddings).eval()


def _tiny_bert(supervised_layer_pos=1, vocab_size=BERT_VOCAB, initializer_range=0.02):
    torch.manual_seed(0)
    config = BertConfig(vocab_size=vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=37, num_labels=3, attn_implementation="eager",
                        initializer_range=initializer_range)
    return SupervisedAttentionBert(config, supervised_layer_pos=supervised_layer_pos).eval()


@pytest.fixture(autouse=True)
def _no_progress_bars(monkeypatch):
    """``convert_data`` loops through ``tqdm``; an identity wrapper keeps its bars out of the captured output."""
    monkeypatch.setattr(original, "tqdm", lambda iterable, **kwargs: iterable)


@pytest.fixture
def rnn_cfg():
    return _rnn_cfg()


@pytest.fixture
def bert_cfg():
    return _bert_cfg()


@pytest.fixture
def tiny_birnn_attn(rnn_cfg):
    return _birnn_attn(rnn_cfg, np.random.default_rng(0).normal(size=(VOCAB, 300)).astype(np.float32))


@pytest.fixture
def tiny_bert():
    return _tiny_bert()


def _word_examples(lengths, seed=0):
    rng = np.random.default_rng(seed)
    return [Example(f"w{i}", rng.integers(1, VOCAB, n).tolist(), [1.0 / n] * n, (0, 2)[i % 2])
            for i, n in enumerate(lengths)]


def _bert_examples(lengths, seed=0):
    """``lengths`` = word pieces between [CLS] and [SEP]."""
    rng = np.random.default_rng(seed)
    out = []
    for i, n in enumerate(lengths):
        ids = [101] + rng.integers(103, BERT_VOCAB, n).tolist() + [102]
        out.append(Example(f"b{i}", ids, [1.0 / len(ids)] * len(ids), (0, 2)[i % 2]))
    return out


def _probs(model, ids, mask):
    with torch.no_grad():
        return torch.softmax(model(ids, mask).logits[0], -1).tolist()


# --- the original's softmax of the explanation path ----------------------------------------------

def _original_softmax_rows(logits):
    """``Models/utils.softmax`` of every row (``inf - inf`` warns in the rows it guards, as in the original)."""
    with np.errstate(invalid="ignore"):
        return np.array([original_utils.softmax(row) for row in logits], dtype=np.float64)


def test_nan_guarded_softmax_matches_the_original():
    finite = np.random.default_rng(0).normal(scale=10.0, size=(500, 3))
    edge = np.array([
        [np.nan, np.nan, np.nan],  # BiRNN-Attn on a row without visible token
        [np.nan, 1.0, 2.0],
        [np.inf, 0.0, 1.0],
        [-np.inf, -np.inf, -np.inf],
        [-np.inf, 0.0, 1.0],  # a finite softmax
        [1e30, -1e30, 0.0],
        [3.0, 3.0, 3.0],
    ])
    logits = np.concatenate([finite, edge])
    probs, guarded = nan_guarded_softmax(logits)
    assert probs.dtype == np.float64 and probs.shape == logits.shape
    assert probs.tolist() == _original_softmax_rows(logits).tolist()  # float64 logits: the same numbers
    assert guarded.tolist() == [False] * 500 + [True, True, True, True, False, False, False]
    assert probs[guarded].tolist() == [[0.0, 1.0, 0.0]] * 4
    # the original's logits are float32 and so is its softmax; ours is computed in float64
    probs32, guarded32 = nan_guarded_softmax(logits.astype(np.float32))
    np.testing.assert_allclose(probs32, _original_softmax_rows(logits.astype(np.float32)), rtol=1e-6, atol=1e-7)
    assert guarded32.tolist() == guarded.tolist()
    with pytest.raises(ValueError, match="3-class"):
        nan_guarded_softmax(np.zeros((4, 2)))  # [0.0, 1.0, 0.0] only makes sense for 3 classes


def test_the_guard_leaves_a_finite_row_of_an_all_padding_input_alone():
    # only a NaN row is replaced: a BiRNN without attention reads the padding and stays finite where
    # BiRNN-Attn, which attends over no position, gives NaN
    cfg = TrainConfig(variant="tiny_birnn", model="birnn", learning_rate=1e-3, batch_size=4, hidden_size=8)
    model = build_model(cfg, np.random.default_rng(0).normal(size=(VOCAB, 300)).astype(np.float32)).eval()
    ids = torch.zeros(1, 128, dtype=torch.long)
    with torch.no_grad():
        logits = model(ids, ids > 0).logits.numpy()
    assert np.isfinite(logits).all()
    probs, guarded = nan_guarded_softmax(logits)
    assert not guarded.any() and probs[0].tolist() != [0.0, 1.0, 0.0]
    np.testing.assert_allclose(probs, softmax_np(logits), rtol=1e-12)


# --- top-k and contrast inputs -------------------------------------------------------------------

def test_topk_ties_like_original():
    s = [0.1, 0.3, 0.3, 0.2, 0.3, 0.05]
    assert topk_indices(s, 2) == sorted(range(6), key=lambda i: s[i])[-2:] == [2, 4]
    assert topk_indices(s) == [0, 3, 1, 2, 4]  # k = 5 by default, in ascending score order like the original
    assert topk_indices([0.2, 0.1], 5) == [1, 0]  # fewer tokens than k: every position
    with pytest.raises(ValueError, match="k"):
        topk_indices(s, 0)  # the original's [-0:] would silently select every token


def _convert_data(tokens, scores, k, bert, rational_present):
    """The original ``convert_data`` on one post whose soft rationale predictions are ``scores``."""
    test_data = pd.DataFrame([["p", list(tokens), [0.5] * len(tokens), "hatespeech"]],
                             columns=["Post_id", "Text", "Attention", "Label"])
    list_dict = [{"annotation_id": "p", "rationales": [{"soft_rationale_predictions": list(scores)}]}]
    out = original.convert_data(test_data, {"bert_tokens": bert}, list_dict, rational_present=rational_present, topk=k)
    return list(out["Text"][0])


@pytest.mark.parametrize("tokens, scores, k, bert", [
    ([101, 7, 8, 9, 102], [0.3, 0.1, 0.05, 0.05, 0.5], 2, True),  # the top 2 are [CLS] (0) and [SEP] (4)
    ([101, 7, 8, 9, 102], [0.1, 0.4, 0.2, 0.25, 0.1], 3, True),
    ([101, 7, 8, 9, 102], [0.1, 0.4, 0.2, 0.2, 0.1], 5, True),  # every position
    (["a", "b", "c", "d", "e", "f"], [0.1, 0.5, 0.2, 0.6, 0.0, 0.3], 2, False),
    (["a", "b", "c"], [0.2, 0.5, 0.3], 5, False),  # fewer tokens than k: nothing is left
])
def test_contrast_inputs_match_original(tokens, scores, k, bert):
    sufficiency, comprehensiveness = contrast_inputs(tokens, topk_indices(scores, k), is_bert=bert)
    assert sufficiency == _convert_data(tokens, scores, k, bert, rational_present=True)
    assert comprehensiveness == _convert_data(tokens, scores, k, bert, rational_present=False)


def test_contrast_inputs_bert_special_tokens():
    # [CLS] and [SEP] in the top k appear twice in the sufficiency input and are gone from the other one
    assert contrast_inputs([101, 7, 8, 9, 102], [0, 4], is_bert=True) == ([101, 101, 102, 102], [7, 8, 9])
    assert contrast_inputs(["a", "b", "c"], [2, 0], is_bert=False) == (["a", "c"], ["b"])  # original order


# --- token scores --------------------------------------------------------------------------------

def test_bert_scores_average_every_head_of_the_last_layer(tiny_bert, bert_cfg):
    examples = _bert_examples([3, 10, 1, 125])  # 125 + 2 = 127 ids, the longest post of the BERT cache
    preds = token_scores(tiny_bert, examples, bert_cfg)
    assert list(preds) == [e.post_id for e in examples]
    batch = next(iter(make_loader(examples, len(examples))))
    with torch.no_grad():
        ref = tiny_bert.bert(batch["input_ids"], attention_mask=batch["mask"].long(), output_attentions=True)
        logits = tiny_bert(batch["input_ids"], batch["mask"]).logits
    cls_rows = ref.attentions[-1][:, :, 0, :].mean(dim=1)  # [CLS] row of the last layer, mean of its heads
    for row, e in enumerate(examples):
        p = preds[e.post_id]
        assert isinstance(p, Prediction)
        assert len(p.scores) == len(e.input_ids)  # padding dropped, [CLS] and [SEP] kept
        assert p.scores == pytest.approx(cls_rows[row, : len(e.input_ids)].tolist(), abs=1e-6)
        assert p.probs.shape == (3,) and p.probs == pytest.approx(torch.softmax(logits[row], -1).tolist())


def test_birnn_attn_scores_are_the_attention_of_visible_tokens(tiny_birnn_attn, rnn_cfg):
    examples = _word_examples([5, 128, 200, 1])  # 200 tokens are cut "post" at 128
    preds = token_scores(tiny_birnn_attn, examples, rnn_cfg)
    batch = next(iter(make_loader(examples, len(examples))))
    with torch.no_grad():
        out = tiny_birnn_attn(batch["input_ids"], batch["mask"])
    for row, e in enumerate(examples):
        p, n = preds[e.post_id], min(len(e.input_ids), 128)
        assert p.scores == pytest.approx(out.attention[row, :n].tolist(), abs=1e-6)
        assert sum(p.scores) == pytest.approx(1.0, abs=1e-5)
        assert p.probs == pytest.approx(torch.softmax(out.logits[row], -1).tolist())


def test_models_without_attention_are_rejected():
    cfg = TrainConfig(variant="tiny_birnn", model="birnn", learning_rate=1e-3, batch_size=4, hidden_size=8)
    model = build_model(cfg, np.zeros((VOCAB, 300), dtype=np.float32)).eval()
    with pytest.raises(ValueError, match="attention"):
        token_scores(model, _word_examples([4]), cfg)


def test_bert_explanations_need_the_last_layer(bert_cfg):
    model = _tiny_bert(supervised_layer_pos=0)  # its ModelOutput carries layer 0 of 2
    with pytest.raises(ValueError, match="last layer"):
        token_scores(model, _bert_examples([3]), bert_cfg)


# --- explanation records -------------------------------------------------------------------------

@pytest.fixture
def classes_npy(tmp_path, monkeypatch):
    """The original fragment loads the label encoder classes from ``Data/classes.npy`` in the working directory."""
    (tmp_path / "Data").mkdir()
    np.save(tmp_path / "Data" / "classes.npy", np.array(LABELS[3]))
    monkeypatch.chdir(tmp_path)


def _run_like_original(model, examples, cfg, bert):
    """Probabilities, predicted classes, attention vectors and masks as ``standaloneEval_with_rational``
    collects them.

    Batches padded "post" with mask ``ids > 0`` (an empty input is all padding, every position masked);
    BERT vectors are ``np.mean(outputs[1][11][:, :, 0, :], axis=1)``; the predicted class is the argmax of
    the logits and the probabilities are ``Models/utils.softmax`` of every logits row (applied to float64
    logits here, to the float32 ones in the original).
    """
    probs, pred, attention, masks = [], [], [], []
    for batch in make_loader(examples, cfg.batch_size, cfg.max_length):
        with torch.no_grad():
            out = model(batch["input_ids"], batch["mask"])
        logits = out.logits.numpy()
        att = out.attention.numpy()
        attention += list(np.mean(att, axis=1) if bert else att)
        pred += list(np.argmax(logits, axis=1).flatten())
        probs += [original_utils.softmax(row) for row in logits.astype(np.float64)]
        masks += list(batch["mask"].numpy())
    return probs, pred, attention, masks


def _original_records(model, examples, cfg, bert):
    """``get_final_dict_with_rational``: explanation dicts plus the scores of both contrast inputs."""
    probs, pred, attention, masks = _run_like_original(model, examples, cfg, bert)
    records = original.topk_explanations([e.post_id for e in examples], attention, masks, probs, pred,
                                         [e.label for e in examples], 5)
    test_data = pd.DataFrame([[e.post_id, e.input_ids, e.att_vals, e.label] for e in examples],
                             columns=["Post_id", "Text", "Attention", "Label"])
    contrast_keys = (("sufficiency_classification_scores", True), ("comprehensiveness_classification_scores", False))
    for key, present in contrast_keys:
        df = original.convert_data(test_data, {"bert_tokens": bert}, records, rational_present=present, topk=5)
        contrast = [Example(pid, list(text), [0.0] * len(text), int(label))
                    for pid, text, label in zip(df["Post_id"], df["Text"], df["Label"])]
        for rec, p in zip(records, _run_like_original(model, contrast, cfg, bert)[0]):
            rec[key] = {"hatespeech": p[0], "normal": p[1], "offensive": p[2]}
    return json.loads(json.dumps(records, default=lambda o: o.item()))  # numpy scalars -> Python


@pytest.mark.parametrize("kind", ["word", "bert"])
def test_records_match_original_pipeline(classes_npy, kind):
    if kind == "word":
        cfg = _rnn_cfg()
        model = _birnn_attn(cfg, np.random.default_rng(0).normal(size=(VOCAB, 300)).astype(np.float32))
        # w6 and w7 have at most 5 tokens: nothing is left once their top 5 are gone
        examples = _word_examples([6, 12, 165, 30, 7, 9, 3, 5])
        empty = ["w6", "w7"]
    else:
        cfg, model = _bert_cfg(), _tiny_bert()
        examples = _bert_examples([4, 10, 25, 125, 6, 5])  # every post keeps an id once its top 5 are gone
        empty = []
    records, stats = explanation_records(model, cfg, examples)
    assert json.loads(json.dumps(records)) == records  # plain JSON values, ready for metrics.py
    assert records == _original_records(model, examples, cfg, bert=kind == "bert")
    # BiRNN-Attn gives NaN logits for an empty input, which the original's softmax turns into [0, 1, 0]
    assert stats == {"n_posts": len(examples), "n_empty_contrast": len(empty), "empty_post_ids": empty,
                     "n_nan_guarded": len(empty), "nan_guarded_post_ids": empty}


def test_empty_contrast_policy(classes_npy, tiny_birnn_attn, rnn_cfg):
    post = _word_examples([3])[0]  # its top 5 is every token: the comprehensiveness input is empty
    # faithful, as the original: all padding with every position masked, so BiRNN-Attn's logits are NaN
    # and the original's softmax answers "normal" with certainty
    ids = torch.zeros(1, 128, dtype=torch.long)
    with torch.no_grad():
        assert torch.isnan(tiny_birnn_attn(ids, ids > 0).logits).all()
    recs, stats = explanation_records(tiny_birnn_attn, rnn_cfg, [post])
    assert recs[0]["comprehensiveness_classification_scores"] == {"hatespeech": 0.0, "normal": 1.0, "offensive": 0.0}
    assert recs == _original_records(tiny_birnn_attn, [post], rnn_cfg, bert=False)
    assert stats == {"n_posts": 1, "n_empty_contrast": 1, "empty_post_ids": [post.post_id],
                     "n_nan_guarded": 1, "nan_guarded_post_ids": [post.post_id]}
    # the sufficiency input is the whole post again
    assert recs[0]["sufficiency_classification_scores"] == pytest.approx(recs[0]["classification_scores"])
    # paper mode keeps the plan's empty rule: one <pad> (id 0) whose mask is switched on, a finite input
    recs, stats = explanation_records(tiny_birnn_attn, replace(rnn_cfg, mode="paper"), [post])
    mask = torch.zeros(1, 128, dtype=torch.bool)
    mask[0, 0] = True
    comp = recs[0]["comprehensiveness_classification_scores"]
    assert list(comp.values()) == pytest.approx(_probs(tiny_birnn_attn, ids, mask))
    assert all(math.isfinite(v) for v in comp.values())
    assert stats == {"n_posts": 1, "n_empty_contrast": 1, "empty_post_ids": [post.post_id],
                     "n_nan_guarded": 0, "nan_guarded_post_ids": []}


def _probs_given_additive_mask(model, ids, additive_mask):
    """Class probabilities of a ``SupervisedAttentionBert`` whose BERT gets a ready 4-D additive mask."""
    with torch.no_grad():
        pooled = model.bert(ids, attention_mask=additive_mask, return_dict=True).pooler_output
        return torch.softmax(model.classifier(model.dropout(pooled))[0], -1).tolist()


def _empty_bert_input_scores(cfg):
    """Comprehensiveness probabilities of a ``[CLS] x [SEP]`` post (its top 5 is every position, so its
    comprehensiveness input is empty) on a tiny BERT whose attention is clearly far from uniform."""
    model = _tiny_bert(initializer_range=0.1)  # wider than BERT's 0.02
    post = _bert_examples([1])[0]
    recs, stats = explanation_records(model, cfg, [post])
    # the empty input stays finite: nothing for the guard to replace
    assert stats == {"n_posts": 1, "n_empty_contrast": 1, "empty_post_ids": [post.post_id],
                     "n_nan_guarded": 0, "nan_guarded_post_ids": []}
    return model, list(recs[0]["comprehensiveness_classification_scores"].values())


def test_bert_empty_input_is_computed_with_every_position_visible(bert_cfg):
    # any transformers version: the original's input is all padding with nothing unmasked, which 2.5.1 turned
    # into the same -10000 added to every position, i.e. the all-visible computation; the installed version
    # adds the dtype's minimum to an all-masked row instead (a uniform attention row)
    model, comp = _empty_bert_input_scores(bert_cfg)
    ids = torch.zeros(1, 128, dtype=torch.long)
    assert comp == pytest.approx(_probs(model, ids, torch.ones_like(ids, dtype=torch.bool)))
    assert comp != pytest.approx(_probs(model, ids, ids > 0), abs=1e-5)
    # paper mode feeds the all-masked row to the installed transformers as it is
    model, comp = _empty_bert_input_scores(replace(bert_cfg, mode="paper"))
    assert comp == pytest.approx(_probs(model, ids, ids > 0))


@pytest.mark.skipif(int(transformers.__version__.split(".")[0]) < 5,
                    reason="the reference needs transformers >= 5, which takes a 4-D attention mask as it is")
def test_bert_empty_input_is_computed_as_transformers_2_5_1_did(bert_cfg):
    model, comp = _empty_bert_input_scores(bert_cfg)
    # transformers 2.5.1's own rule, as a ready 4-D additive mask: -10000 at every position
    ids = torch.zeros(1, 128, dtype=torch.long)
    assert comp == pytest.approx(_probs_given_additive_mask(model, ids, torch.full((1, 1, 128, 128), -10000.0)),
                                 abs=1e-5)


def test_indices_within_visible_window(tiny_birnn_attn, rnn_cfg):
    post = _word_examples([165])[0]  # longer than the 128-token window, like 27545060_gab
    rec = explanation_records(tiny_birnn_attn, rnn_cfg, [post])[0][0]
    rationale = rec["rationales"][0]
    assert len(rationale["soft_rationale_predictions"]) == 128
    hard = rationale["hard_rationale_predictions"]
    assert len(hard) == 5 and all(h["start_token"] < 128 and h["end_token"] == h["start_token"] + 1 for h in hard)
    # as in the original, the comprehensiveness input is the whole post without the top 5, cut at 128
    top = {h["start_token"] for h in hard}
    rest = [t for i, t in enumerate(post.input_ids) if i not in top]
    ids = torch.tensor([rest[:128]])
    assert list(rec["comprehensiveness_classification_scores"].values()) == pytest.approx(
        _probs(tiny_birnn_attn, ids, ids > 0))


def test_explanations_need_three_classes(tiny_birnn_attn):
    cfg = TrainConfig(variant="t", model="birnn_attn", learning_rate=1e-3, batch_size=4, hidden_size=8, num_classes=2)
    with pytest.raises(ValueError, match="3 classes"):
        explanation_records(tiny_birnn_attn, cfg, _word_examples([6]))
    with pytest.raises(ValueError, match="3 classes"):
        token_scores(tiny_birnn_attn, _word_examples([6]), cfg)


def test_a_post_without_visible_token_is_scored_like_the_original(classes_npy, tiny_birnn_attn, rnn_cfg):
    # BiRNN-Attn gives NaN logits for the post itself: the original's softmax answers [0, 1, 0], while its
    # predicted class is the argmax of the NaN logits, index 0
    posts = [Example("all_pad", [0, 0, 0], [0.0] * 3, 0), *_word_examples([6])]
    recs, stats = explanation_records(tiny_birnn_attn, rnn_cfg, posts)
    assert recs == _original_records(tiny_birnn_attn, posts, rnn_cfg, bert=False)
    assert recs[0]["classification"] == "hatespeech"
    assert recs[0]["classification_scores"] == {"hatespeech": 0.0, "normal": 1.0, "offensive": 0.0}
    assert stats["empty_post_ids"] == stats["nan_guarded_post_ids"] == ["all_pad"]  # no token to keep or score


def test_non_finite_scores_fail_loudly(tiny_birnn_attn, rnn_cfg):
    # paper mode has no NaN guard: NaN probabilities must not reach the ERASER averages
    no_visible_token = Example("all_pad", [0, 0, 0], [0.0] * 3, 0)
    with pytest.raises(RuntimeError, match="all_pad"):
        explanation_records(tiny_birnn_attn, replace(rnn_cfg, mode="paper"), [no_visible_token, *_word_examples([6])])
    # faithful mode guards the probabilities, never the token scores
    broken = copy.deepcopy(tiny_birnn_attn)
    with torch.no_grad():
        broken.seq_attention.context_vector.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="w0"):
        explanation_records(broken, rnn_cfg, _word_examples([6]))


# --- every head of BERT's layer, kept on request -------------------------------------------------

def _visible_heads(model, examples, cfg):
    """Per example, in input order, every head's ``[CLS]`` attention at its visible positions, batched as the
    explanations are."""
    rows = []
    for batch in make_loader(examples, cfg.batch_size, cfg.max_length):
        with torch.no_grad():
            attention = model(batch["input_ids"], batch["mask"]).attention  # [B, heads, T]
        rows += [[head[mask].tolist() for head in heads] for heads, mask in zip(attention, batch["mask"])]
    return rows


def _six_digits(values):
    """Each value written with 6 significant digits, as ``float(f"{v:.6g}")`` writes it."""
    return all(v == float(f"{v:.6g}") for v in values)


def test_bert_records_keep_every_head_of_the_layer_only_when_asked(tiny_bert, bert_cfg):
    cfg = replace(bert_cfg, num_supervised_heads=2)  # the tiny BERT's layer has 2 heads
    examples = _bert_examples([4, 10, 25, 125, 6, 5])
    plain, plain_stats = explanation_records(tiny_bert, cfg, examples)
    assert not any("attention_heads" in record for record in plain)  # absent by default
    records, stats = explanation_records(tiny_bert, cfg, examples, attention_heads=True)
    assert stats == plain_stats and json.loads(json.dumps(records)) == records
    assert [{k: v for k, v in r.items() if k != "attention_heads"} for r in records] == plain  # nothing else moves
    for record, want in zip(records, _visible_heads(tiny_bert, examples, cfg)):
        heads, soft = record["attention_heads"], record["rationales"][0]["soft_rationale_predictions"]
        assert len(heads) == 2 and all(len(head) == len(soft) for head in heads)  # [H][n]
        assert heads == [[float(f"{v:.6g}") for v in head] for head in want]  # the model's heads, 6 digits
        np.testing.assert_allclose(np.mean(heads, axis=0), soft, rtol=1e-5)  # the soft scores stay their mean


def test_birnn_records_never_carry_heads(tiny_birnn_attn, rnn_cfg):
    examples = _word_examples([6, 12, 3])
    records, _ = explanation_records(tiny_birnn_attn, rnn_cfg, examples, attention_heads=True)
    assert records == explanation_records(tiny_birnn_attn, rnn_cfg, examples)[0]


class _SharpFirstHead(nn.Module):
    """A tiny BERT whose first head is replaced by ``2^-min(i, 60)`` at visible position ``i``, renormalised: most of
    its values lie far below 5e-7, which rounding to 6 decimals would write as 0, and none below about 4e-19, far
    above float32's subnormals (under 1.2e-38), which a process that flushes denormals to zero would make 0."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, mask):
        out = self.model(input_ids, mask)
        exponents = torch.arange(mask.shape[1], dtype=torch.float32).clamp(max=60)  # the 128 padded positions too
        sharp = torch.where(mask, 0.5 ** exponents, 0.0)
        attention = out.attention.clone()
        attention[:, 0] = sharp / sharp.sum(dim=1, keepdim=True)
        return ModelOutput(logits=out.logits, attention=attention)


def test_heads_keep_every_positive_attention_positive(tiny_bert, bert_cfg):
    cfg = replace(bert_cfg, num_supervised_heads=2)
    records, _ = explanation_records(_SharpFirstHead(tiny_bert), cfg, _bert_examples([30, 60, 125]),
                                     attention_heads=True)
    first = [v for record in records for v in record["attention_heads"][0]]
    assert min(first) < 5e-7  # round(v, 6) would give 0 here, and log(0) to an entropy or KL
    assert all(v > 0 for record in records for head in record["attention_heads"] for v in head)
    assert all(_six_digits(head) for record in records for head in record["attention_heads"])


def test_eraser_scores_are_the_same_with_the_heads(tmp_path, tiny_bert, bert_cfg):
    cfg = replace(bert_cfg, num_supervised_heads=2)
    examples = _bert_examples([4, 10, 25, 6, 5, 30, 12, 8])  # hatespeech and offensive in turn
    posts = [AlignedPost(e.post_id, "test", LABELS[3][e.label], "toxic", tuple(e.input_ids),
                         (tuple(int(j == 1) for j in range(len(e.input_ids))),) * 3, 3) for e in examples]
    eraser.write_ground_truth(posts, tmp_path / "gt")
    scores = {}
    for heads in (False, True):
        records, stats = explanation_records(tiny_bert, cfg, examples, attention_heads=heads)
        assert all(("attention_heads" in record) == heads for record in records)
        scores[heads] = eraser.score_explanations(records, stats, tmp_path / "gt", tmp_path / f"run_{heads}")
    assert scores[True]["summary"] == scores[False]["summary"]
    assert scores[True] == scores[False]  # every number metrics.py writes: it ignores the extra key


# --- a run's explanations: hx explain and the attention on the normal test posts -------------------

def _made_up_posts(kind, n=10):
    """``n`` posts per split of a made-up HateXplain cache, the three labels in turn: words ``t<k>`` (``word``) or ids
    of the tiny BERT within [CLS] ... [SEP] (``bert``); a toxic post has 3 rationales on its first token."""
    rng = np.random.default_rng(3)
    posts = []
    for i in range(3 * n):
        label3 = LABELS[3][i % 3]
        length = int(rng.integers(3, 12))
        first = [int(label3 != "normal" and j == 0) for j in range(length)]
        if kind == "word":
            tokens, mask = tuple(f"t{k}" for k in rng.integers(0, 15, length)), tuple(first)
        else:
            tokens, mask = (101, *(int(k) for k in rng.integers(103, BERT_VOCAB, length)), 102), (0, *first, 0)
        posts.append(AlignedPost(f"{kind}{i}_gab", SPLITS[i // n], label3, "non-toxic" if label3 == "normal" else "toxic",
                                 tokens, (mask,) * 3, 0 if label3 == "normal" else 3))
    return posts


def _vectors(words):
    """GloVe stand-in: a fixed random vector for ``unk`` and every word of ``words`` but those ending in 9 (so ``unk``
    joins every vocabulary, as with GloVe)."""
    return {w: np.random.default_rng(zlib.crc32(w.encode())).normal(size=300).astype(np.float32)
            for w in [*words, "unk"] if not w.endswith("9")}


@pytest.fixture
def made_up_run(tmp_path, monkeypatch):
    """``make(kind)``: a finished run of a tiny randomly initialised BiRNN-Attn (``word``) or BERT with 2 heads
    (``bert``), as training leaves it (``result.json`` and ``model.pt``), in a data directory of made-up HateXplain
    caches; returns its directory, configuration, ``train.prepare`` data and model."""
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path / "data"))
    paths.cache_dir().mkdir(parents=True)
    monkeypatch.setattr(glove, "cached_subset", _vectors)

    def make(kind):
        if kind == "word":
            cfg = TrainConfig(variant="birnn_attn", model="birnn_attn", learning_rate=1e-3, batch_size=4,
                              hidden_size=8, device="cpu")
        else:
            torch.manual_seed(0)
            BertModel(BertConfig(vocab_size=BERT_VOCAB, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                 intermediate_size=37)).save_pretrained(tmp_path / "tiny_bert")
            cfg = TrainConfig(variant="bert_hatexplain", model="bert", learning_rate=2e-5, batch_size=4,
                              bert_name=str(tmp_path / "tiny_bert"), supervised_layer_pos=1, num_supervised_heads=2,
                              device="cpu")
        sha = align.write_cache(paths.cache_dir() / f"aligned_{kind}.jsonl.gz", _made_up_posts(kind))
        report = {"mode": kind, "data_sha256": {"dataset.json": "d" * 64, "post_id_divisions.json": "p" * 64},
                  "cache_sha256": sha, **({"tokenizer": cfg.bert_name} if kind == "bert" else {})}
        (paths.cache_dir() / f"aligned_{kind}.report.json").write_text(json.dumps(report), encoding="utf8")
        data = train.prepare(cfg)
        torch.manual_seed(0)
        model = build_model(cfg, None if data.vocab is None else data.vocab.embeddings).eval()
        run = tmp_path / kind
        run.mkdir()
        torch.save(model.state_dict(), run / train.MODEL_FILE)
        result = {"run_id": cfg.run_id, "config": asdict(cfg), "data": data.data_provenance, "test": {}}
        (run / train.RESULT_FILE).write_text(json.dumps(result), encoding="utf8")
        return run, cfg, data, model

    return make


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


@pytest.mark.parametrize("kind", ["word", "bert"])
def test_normal_attention_run_writes_a_line_per_normal_test_post(made_up_run, kind):
    run, cfg, data, model = made_up_run(kind)
    path = cli.normal_attention_run(run)
    assert path == run / explain.NORMAL_ATTENTION_FILE == run / "attention_normal.jsonl"
    raw = path.read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw  # "\n" on Windows too
    lines = _jsonl(path)
    normal = [e for e in data.examples["test"] if e.label == LABELS[3].index("normal")]
    assert normal and [line["post_id"] for line in lines] == [e.post_id for e in normal]
    assert {line["label"] for line in lines} == {LABELS[3].index("normal")}  # the class index
    want = token_scores(model, normal, cfg)  # the full-post pass that gives soft_rationale_predictions
    for line in lines:
        scores = want[line["post_id"]].scores
        assert _six_digits(line["scores"]) and len(line["scores"]) == len(scores)
        np.testing.assert_allclose(line["scores"], scores, rtol=1e-5)
        if kind == "bert":
            heads = line["attention_heads"]
            assert len(heads) == 2 and all(len(head) == len(scores) and _six_digits(head) for head in heads)
            np.testing.assert_allclose(np.mean(heads, axis=0), scores, rtol=1e-5)
        else:
            assert set(line) == {"post_id", "label", "scores"}


def test_normal_attention_run_refuses_an_existing_file_without_force(made_up_run):
    run, _, _, _ = made_up_run("word")
    path = run / explain.NORMAL_ATTENTION_FILE
    path.write_bytes(b"{}\n")
    with pytest.raises(FileExistsError, match="force"):
        cli.normal_attention_run(run)
    assert path.read_bytes() == b"{}\n"  # not a byte changed
    assert cli.normal_attention_run(run, force=True) == path and path.read_bytes() != b"{}\n"


@pytest.mark.parametrize("kind", ["word", "bert"])
def test_explain_run_writes_the_normal_attention_before_its_marker(made_up_run, monkeypatch, kind):
    run, _, data, _ = made_up_run(kind)
    path = run / explain.NORMAL_ATTENTION_FILE
    path.write_bytes(b"{}\n")  # left by an explain step that stopped before eraser_scores.json: written again
    seen = {}
    real_score_explanations = eraser.score_explanations

    def score_explanations(records, stats, gt_dir, out_dir):  # writes eraser_scores.json, the step's marker, last
        seen["normal attention"] = (out_dir / explain.NORMAL_ATTENTION_FILE).read_bytes()
        seen["marker"] = (out_dir / eraser.SCORES_FILE).exists()
        return real_score_explanations(records, stats, gt_dir, out_dir)

    monkeypatch.setattr(eraser, "score_explanations", score_explanations)
    scores = cli.explain_run(run)
    assert seen == {"normal attention": path.read_bytes(), "marker": False} and path.read_bytes() != b"{}\n"
    assert (run / eraser.SCORES_FILE).is_file() and scores["explanation_stats"]["n_posts"] > 0
    explained = _jsonl(run / eraser.EXPLANATIONS_FILE)
    assert explained and all(("attention_heads" in record) == (kind == "bert") for record in explained)
    written = path.read_bytes()
    assert cli.normal_attention_run(run, force=True) == path and path.read_bytes() == written  # one way to score them


def test_explain_run_refuses_a_run_trained_on_another_cache(made_up_run):
    run, _, _, _ = made_up_run("word")
    result = json.loads((run / train.RESULT_FILE).read_text(encoding="utf8"))
    stale = {**result, "data": {**result["data"], "cache_sha256": "0" * 64}}
    (run / train.RESULT_FILE).write_text(json.dumps(stale), encoding="utf8")
    for step in (cli.explain_run, cli.normal_attention_run):
        with pytest.raises(ValueError, match="cache_sha256"):
            step(run)
    assert sorted(p.name for p in run.iterdir()) == [train.MODEL_FILE, train.RESULT_FILE]  # nothing written
    # a run trained before result.json recorded its cache (R1) has nothing to compare: explained as before
    r1_like = {**result, "data": {k: v for k, v in result["data"].items() if k != "cache_sha256"}}
    (run / train.RESULT_FILE).write_text(json.dumps(r1_like), encoding="utf8")
    assert cli.explain_run(run)["explanation_stats"]["n_posts"] > 0


def test_training_again_removes_the_normal_attention_of_the_earlier_model(tmp_path):
    for name in (explain.NORMAL_ATTENTION_FILE, train.RESULT_FILE):
        (tmp_path / name).write_text("{}\n", encoding="utf8")
    train.remove_run_results(tmp_path)  # what training (and hx r0) calls before it writes a run's new files
    assert list(tmp_path.iterdir()) == []


# --- ERASER ground truth -------------------------------------------------------------------------

WORDS = ["you", "are", "a", "café", "“q”", "\U0001f602", "<user>", "go", "home", "now"]


def _toy_posts(kind, n=20):
    """``n`` posts of every label and split; random masks give runs at both ends and masks that merge
    into one span; post 2 is toxic without any rationale, every 4th toxic post has 2 rationales."""
    rng = np.random.default_rng(1)
    posts = []
    for i in range(n):
        length = int(rng.integers(1, 15))
        label3 = ("hatespeech", "normal", "offensive")[i % 3]
        n_rat = 0 if label3 == "normal" else (2 if i % 4 == 0 else 3)
        masks = [rng.integers(0, 2, length).tolist() if r < n_rat and i != 2 else [0] * length for r in range(3)]
        if kind == "word":
            tokens = tuple(WORDS[j] for j in rng.integers(0, len(WORDS), length))
        else:
            tokens = (101, *(int(t) for t in rng.integers(1000, 30000, length)), 102)
            masks = [[0, *m, 0] for m in masks]
        label2 = "non-toxic" if label3 == "normal" else "toxic"
        posts.append(AlignedPost(f"{kind}{i}_gab", SPLITS[(i // 3) % 3], label3, label2, tokens,
                                 tuple(tuple(m) for m in masks), n_rat))
    return posts


def _original_ground_truth(posts, out_dir, monkeypatch):
    """``convert_to_eraser_format(..., "union", save_split=True, ...)`` on ``posts``.

    The original writes with the platform's default encoding and newlines; they are pinned to UTF-8 and
    ``\\n`` so that both versions can be compared byte for byte.
    """
    monkeypatch.setattr(original, "open", partial(open, encoding="utf8", newline="\n"), raising=False)
    out_dir.mkdir()
    rows = [[p.post_id, p.label3, list(p.tokens), [list(m) for m in p.masks], ["x"] * 3] for p in posts]
    division = {s: [p.post_id for p in posts if p.split == s] for s in SPLITS}
    original.convert_to_eraser_format(rows, "union", True, str(out_dir) + "/", division)


def _ground_truth_mismatches(posts, ours, theirs):
    """``post_id``s whose document or annotation line differs (never the text itself)."""
    bad = []
    for split in SPLITS:
        a = (ours / f"{split}.jsonl").read_bytes().splitlines()
        b = (theirs / f"{split}.jsonl").read_bytes().splitlines()
        if len(a) != len(b):
            bad.append(f"{split}.jsonl: {len(a)} vs {len(b)} lines")
        bad += [json.loads(x)["annotation_id"] for x, y in zip(a, b) if x != y]
    toxic = [p.post_id for p in posts if p.label3 != "normal"]
    if sorted(f.name for f in (ours / "docs").iterdir()) != sorted(toxic):
        bad.append("docs/ holds other posts than the non-normal ones")
    bad += [pid for pid in toxic if (ours / "docs" / pid).read_bytes() != (theirs / "docs" / pid).read_bytes()]
    return bad


@pytest.mark.parametrize("kind", ["word", "bert"])
def test_ground_truth_matches_original(tmp_path, monkeypatch, kind):
    posts = _toy_posts(kind)
    eraser.write_ground_truth(posts, tmp_path / "ours")
    _original_ground_truth(posts, tmp_path / "theirs", monkeypatch)
    assert not _ground_truth_mismatches(posts, tmp_path / "ours", tmp_path / "theirs")
    lines = {s: (tmp_path / "ours" / f"{s}.jsonl").read_text(encoding="utf8").splitlines() for s in SPLITS}
    toxic_per_split = [sum(p.split == s and p.label3 != "normal" for p in posts) for s in SPLITS]
    assert [len(lines[s]) for s in SPLITS] == toxic_per_split
    no_rationale = json.loads(next(x for x in lines["train"] if f'"{kind}2_gab"' in x))
    assert no_rationale["evidences"] == [[]]  # a toxic post without rationale keeps one empty evidence group


# --- ERASER scoring ------------------------------------------------------------------------------

def _gt_post(post_id, split, label3, tokens, positions):
    """A post whose rationale union is ``positions``: the first one from annotator 1, the rest from annotator 2."""
    first = [int(i in positions[:1]) for i in range(len(tokens))]
    rest = [int(i in positions[1:]) for i in range(len(tokens))]
    label2 = "non-toxic" if label3 == "normal" else "toxic"
    masks = (tuple(first), tuple(rest), (0,) * len(tokens))
    return AlignedPost(post_id, split, label3, label2, tuple(tokens), masks, 2)


def _record(post_id, classification, scores, sufficiency, comprehensiveness, positions, soft):
    """A result dict of the original schema with one 1-token span per position."""
    return {
        "annotation_id": post_id,
        "classification": classification,
        "classification_scores": dict(zip(LABELS[3], scores)),
        "rationales": [{
            "docid": post_id,
            "hard_rationale_predictions": [{"end_token": i + 1, "start_token": i} for i in positions],
            "soft_rationale_predictions": soft,
            "truth": 0,
        }],
        "sufficiency_classification_scores": dict(zip(LABELS[3], sufficiency)),
        "comprehensiveness_classification_scores": dict(zip(LABELS[3], comprehensiveness)),
    }


def _perfect_case(tmp_path):
    """Ground truth of 3 test posts (single-token spans) plus a normal and a training post, and
    predictions that hit every span; the three predicted classes all occur, as ``metrics.py`` needs."""
    posts = [
        _gt_post("a_gab", "test", "hatespeech", ("w0", "w1", "w2", "w3", "w4", "w5"), [1, 3]),
        _gt_post("b_gab", "test", "offensive", ("“x”", "x1", "x2", "x3"), [0, 2]),  # UTF-8 document
        _gt_post("c_gab", "test", "offensive", ("y0", "y1", "y2", "y3", "y4"), [4]),
        _gt_post("d_gab", "test", "normal", ("z0", "z1"), []),
        _gt_post("e_gab", "train", "hatespeech", ("v0", "v1"), [0]),
    ]
    eraser.write_ground_truth(posts, tmp_path / "gt")
    records = [
        _record("a_gab", "hatespeech", [0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [1, 3],
                [0.1, 0.9, 0.1, 0.8, 0.2, 0.0]),
        _record("b_gab", "offensive", [0.1, 0.3, 0.6], [0.1, 0.2, 0.7], [0.3, 0.4, 0.3], [0, 2], [0.9, 0.1, 0.7, 0.3]),
        _record("c_gab", "normal", [0.2, 0.5, 0.3], [0.3, 0.2, 0.5], [0.1, 0.4, 0.5], [4], [0.1, 0.2, 0.0, 0.3, 0.6]),
    ]
    # m(x)_j - m(x \ r)_j and m(x)_j - m(r)_j for the predicted class j, averaged over the posts
    expected = {"comprehensiveness": (0.5 + 0.3 + 0.1) / 3, "sufficiency": (0.1 - 0.1 + 0.3) / 3}
    return tmp_path / "gt", records, expected


def test_metrics_roundtrip_perfect(tmp_path):
    gt_dir, records, expected = _perfect_case(tmp_path)
    preds = tmp_path / "preds.jsonl"
    preds.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")
    s = eraser.summarize(eraser.run_metrics(gt_dir, preds, tmp_path / "score.json"))
    assert set(s) == {"iou_f1", "token_f1", "auprc", "comprehensiveness", "sufficiency"}
    assert s["token_f1"] == pytest.approx(1.0) and s["iou_f1"] == pytest.approx(1.0)
    assert s["auprc"] == pytest.approx(1.0)  # every rationale token outscores every other token
    assert s["comprehensiveness"] == pytest.approx(expected["comprehensiveness"])
    assert s["sufficiency"] == pytest.approx(expected["sufficiency"])
    assert json.loads((tmp_path / "score.json").read_text(encoding="utf8"))["iou_scores"][0]["threshold"] == 0.5


def test_metrics_survives_a_model_that_never_predicts_normal(tmp_path):
    """A collapsed (1-epoch) model: no predicted ``normal`` and no ``normal`` in the ground truth used to make
    ``classification_report`` fail on 2 classes vs 3 target names."""
    gt_dir, records, _ = _perfect_case(tmp_path)
    records[2]["classification"] = "offensive"
    preds = tmp_path / "preds.jsonl"
    preds.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")
    score = eraser.run_metrics(gt_dir, preds, tmp_path / "score.json")
    assert score["classification_scores"]["accuracy"] == pytest.approx(1.0)


def test_score_explanations_writes_the_run_artifacts(tmp_path):
    gt_dir, records, expected = _perfect_case(tmp_path)
    stats = {"n_posts": 3, "n_empty_contrast": 1, "empty_post_ids": ["c_gab"], "n_nan_guarded": 1,
             "nan_guarded_post_ids": ["c_gab"]}
    run = tmp_path / "run"
    scores = eraser.score_explanations(records, stats, gt_dir, run)
    lines = (run / eraser.EXPLANATIONS_FILE).read_text(encoding="utf8").splitlines()
    assert eraser.EXPLANATIONS_FILE == "explanations_top5.jsonl" and [json.loads(x) for x in lines] == records
    assert eraser.SCORES_FILE == "eraser_scores.json"
    assert json.loads((run / eraser.SCORES_FILE).read_text(encoding="utf8")) == scores
    # the raw metrics.py output, plus the summary and the explanation statistics
    assert {"iou_scores", "token_prf", "token_soft_metrics", "classification_scores"} <= set(scores)
    assert scores["summary"] == eraser.summarize(scores)
    assert scores["summary"]["comprehensiveness"] == pytest.approx(expected["comprehensiveness"])
    assert scores["explanation_stats"] == stats
    assert sorted(f.name for f in run.iterdir()) == [eraser.SCORES_FILE, eraser.EXPLANATIONS_FILE]


def test_score_explanations_needs_exactly_the_test_posts(tmp_path):
    gt_dir, records, _ = _perfect_case(tmp_path)
    stats = {"n_posts": 2, "n_empty_contrast": 0, "empty_post_ids": [], "n_nan_guarded": 0,
             "nan_guarded_post_ids": []}
    with pytest.raises(ValueError, match="1 missing"):
        eraser.score_explanations(records[:2], stats, gt_dir, tmp_path / "run")  # metrics.py would crash on it
    extra = _record("d_gab", "normal", [0.2, 0.5, 0.3], [0.2, 0.5, 0.3], [0.2, 0.5, 0.3], [0], [0.5, 0.5])
    with pytest.raises(ValueError, match="1 extra"):
        eraser.score_explanations([*records, extra], stats, gt_dir, tmp_path / "run")  # it would count silently
    assert not list(tmp_path.glob("run/*"))  # nothing written


def test_scorer_failure_is_reported_and_leaves_no_stale_scores(tmp_path):
    gt_dir, records, _ = _perfect_case(tmp_path)
    records[0]["rationales"][0]["soft_rationale_predictions"] = [0.5, 0.5]  # 2 scores for a 6-token document
    run = tmp_path / "run"
    run.mkdir()
    (run / eraser.SCORES_FILE).write_text("{}", encoding="utf8")  # left by an earlier explain run
    stats = {"n_posts": 3, "n_empty_contrast": 0, "empty_post_ids": [], "n_nan_guarded": 0,
             "nan_guarded_post_ids": []}
    with pytest.raises(RuntimeError, match="Some instances are invalid"):  # the end of metrics.py's stderr
        eraser.score_explanations(records, stats, gt_dir, run)
    assert not (run / eraser.SCORES_FILE).exists()  # it no longer pretends to score the new explanations


# --- real data -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def caches():
    from hxrepro.data.align import load_cache

    return {mode: load_cache(mode) for mode in ("word", "bert")}


@pytest.mark.data("word_cache", "bert_cache")  # the caches fixture loads both
@pytest.mark.parametrize("mode", ["word", "bert"])
def test_ground_truth_matches_original_on_the_test_split(tmp_path, monkeypatch, caches, mode):
    posts = [p for p in caches[mode].values() if p.split == "test"]
    eraser.write_ground_truth(posts, tmp_path / "ours")
    _original_ground_truth(posts, tmp_path / "theirs", monkeypatch)
    # real posts: failures report post_ids and counts only, never their text
    mismatches = _ground_truth_mismatches(posts, tmp_path / "ours", tmp_path / "theirs")
    assert not mismatches, mismatches[:10]
    n_annotations = len((tmp_path / "ours" / "test.jsonl").read_bytes().splitlines())
    assert n_annotations == 1142  # 594 hate + 548 offensive


def _fits_document(record, n_tokens):
    """One finite soft score per document token, and every hard rationale inside the document."""
    rationale = record["rationales"][0]
    soft = rationale["soft_rationale_predictions"]
    return (len(soft) == n_tokens and all(math.isfinite(v) for v in soft)
            and all(h["start_token"] < n_tokens for h in rationale["hard_rationale_predictions"]))


def _real_explanation_stats(cfg, model, posts, token_mode, vocab):
    """Faithful explanations of the real toxic test posts; failures report post_ids and counts only, never
    their text.

    Returns the statistics and the ids of the posts whose comprehensiveness scores are the guard's [0, 1, 0].
    """
    from hxrepro.data.batching import make_examples

    recs, stats = explanation_records(model, cfg, make_examples(posts, 3, "faithful", token_mode, vocab))
    n_posts, short_ids = len(posts), [p.post_id for p in posts if len(p.tokens) <= 5]
    assert stats["n_posts"] == n_posts == 1142
    assert stats["empty_post_ids"] == short_ids  # at most 5 tokens: the comprehensiveness input is empty
    not_finite = [r["annotation_id"] for r in recs
                  if not all(math.isfinite(v) for key in SCORE_KEYS for v in r[key].values())]
    assert not not_finite, not_finite[:10]
    outside = [p.post_id for p, r in zip(posts, recs) if not _fits_document(r, len(p.tokens))]
    assert not outside, outside[:10]  # every test post fits the 128-token window
    fallback = [r["annotation_id"] for r in recs
                if list(r["comprehensiveness_classification_scores"].values()) == [0.0, 1.0, 0.0]]
    return stats, fallback


@pytest.mark.data("word_cache", "bert_cache")
def test_empty_contrast_on_the_real_toxic_test_posts(caches):
    from hxrepro.data.vocab import build_vocab

    word = [p for p in caches["word"].values() if p.split == "test" and p.label3 != "normal"]
    rng = np.random.default_rng(0)
    words = sorted({w for p in word for w in p.tokens} | {"unk"})
    vectors = {w: rng.normal(size=300).astype(np.float32) for w in words}
    vocab = build_vocab([("unk",), *(p.tokens for p in word)], vectors)  # encode() needs "unk" in the vocabulary
    cfg = _rnn_cfg(batch_size=64)
    stats, fallback = _real_explanation_stats(cfg, _birnn_attn(cfg, vocab.embeddings), word, "word", vocab)
    # the 71 posts of 3-5 words, fed as in the original: BiRNN-Attn gives NaN logits, the guard [0, 1, 0]
    assert (stats["n_empty_contrast"], stats["n_nan_guarded"]) == (71, 71)
    assert stats["nan_guarded_post_ids"] == stats["empty_post_ids"] == fallback

    bert = [p for p in caches["bert"].values() if p.split == "test" and p.label3 != "normal"]
    stats, fallback = _real_explanation_stats(_bert_cfg(batch_size=64), _tiny_bert(vocab_size=30522), bert, "bert",
                                              None)
    # the 2 posts of 5 ids, [CLS] and [SEP] included: BERT stays finite, nothing for the guard to replace
    assert (stats["n_empty_contrast"], stats["n_nan_guarded"], len(fallback)) == (2, 0, 0)
