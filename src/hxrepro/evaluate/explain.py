"""[Attn] explanations: token scores, top-5 rationales and the sufficiency / comprehensiveness inputs.

Port of the explanation part of the original evaluation: ``standaloneEval_with_rational`` and
``get_final_dict_with_rational`` (``testing_with_rational.py`` L92-283) with ``convert_data``
(``Preprocess/dataCollect.py`` L166-205). The [Attn] score of a token is the attention the model gives
it: the attention vector of BiRNN-Attn, or for BERT the ``[CLS]`` row of the last layer averaged over
its heads. Scores cover the positions the model sees (mask True; at most ``max_length``, padding
dropped, BERT's ``[CLS]``/``[SEP]`` kept). The 5 best-scored tokens are the hard rationale; the model
then scores the post again from those tokens alone (sufficiency) and without them (comprehensiveness).

Inputs are model inputs, ``batching.Example`` (word ids or WordPiece ids, e.g. the test examples of
``train.prepare``), batched as in training (``make_loader``: cut and padded "post" to
``cfg.max_length``, mask ``ids > 0``).

Kept beyond the original, because a BERT run's ``model.pt`` never comes back from Colab: on request, every
head of BERT's layer at the same positions (``explanation_records(..., attention_heads=True)``; the loss
supervises only the first ``num_supervised_heads``, which their mean blurs), and the scores of posts that are
not explained, such as the normal test posts (``attention_records``, the run's ``NORMAL_ATTENTION_FILE``).
These values are written with 6 significant digits (``_significant``), so that none of them becomes 0.

Empty contrast inputs: once its top 5 are removed, a post of at most 5 tokens (BERT: ids, ``[CLS]`` and
``[SEP]`` included) leaves an empty comprehensiveness input. ``cfg.mode`` decides how it is fed:

- ``faithful``, as ``testing_with_rational.py``: the empty list is padded to ``max_length`` with id 0, so
  its mask is all False. In word mode the padding embeds row 0, which holds the first vocabulary word's
  vector (the off-by-one of ``vocab.build_vocab``); BiRNN-Attn attends over no position and returns NaN
  logits. Every class probability of the explanation path goes through the original's row softmax
  (``Models/utils.py`` L122-130, here ``nan_guarded_softmax``), which turns a row holding a NaN into
  ``[0.0, 1.0, 0.0]``, and the predicted class is the argmax of the logits, as in the original. BERT's
  all-padding input stays finite: transformers 2.5.1, the original's version, added -10000 to every
  masked position, a constant shift for a row without visible position, so such a row is fed with every
  position visible (equal up to float rounding; the versions used here, 4.4x on Kaggle and 5.x locally,
  add the dtype's minimum instead, which would make the row's attention uniform).
- ``paper`` (the plan's empty rule): in word mode the input is one ``<pad>`` (id 0, the zero vector in paper
  mode) whose mask is switched on; BERT's input is fed as all padding, nothing unmasked. Probabilities are
  the plain softmax of the logits.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, NamedTuple, Sequence

import numpy as np
import torch
from torch import nn

from hxrepro.config import TrainConfig
from hxrepro.data.batching import LABELS, Example, make_loader
from hxrepro.evaluate.performance import softmax_np

TOPK = 5  # tokens per hard rationale, as the original's topk=5
CLS_ID, SEP_ID = 101, 102  # bert-base-uncased, written as numbers in convert_data too
PAD_ID = 0
CLASS_NAMES = LABELS[3]  # keys of the ERASER classification scores
NAN_FALLBACK = (0.0, 1.0, 0.0)  # what Models/utils.softmax returns for a row with a NaN: "normal", certainly
#: The [Attn] scores of a run's normal test posts (``attention_records``), written beside the run by ``hx explain``.
NORMAL_ATTENTION_FILE = "attention_normal.jsonl"


@dataclass(frozen=True)
class Prediction:
    """Class probabilities ``[C]`` of one post and the [Attn] score of every token the model sees."""

    probs: np.ndarray
    scores: list[float]


class _Scored(NamedTuple):
    """What ``_run`` returns for N examples, in their order."""

    probs: np.ndarray  # [N, 3] class probabilities
    guarded: np.ndarray  # [N] the rows nan_guarded_softmax replaced (faithful mode)
    predicted: np.ndarray  # [N] the argmax of the logits, the original's predicted class
    scores: list[list[float]]  # [Attn] score of every visible token
    # BERT: per example, every head's attention at the positions of its scores (whose mean they are); else None
    heads: list[list[list[float]]] | None = None


def _significant(value: float) -> float:
    """``value`` with 6 significant digits, ``float(f"{value:.6g}")``: unlike a rounding to decimals, it never turns a
    small positive attention into 0, whose logarithm an entropy or a KL would take."""
    return float(f"{value:.6g}")


def _significant_heads(heads: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[_significant(v) for v in head] for head in heads]


def nan_guarded_softmax(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The original explanation path's row softmax (``Models/utils.py`` L122-130) and the rows it replaced.

    Each row ``x`` of the 3-class ``logits`` ``[N, 3]`` becomes ``exp(x - max(x)) / sum(exp(x - max(x)))``,
    computed in float64 (the original computes in its logits' float32). A row whose result holds a NaN (a
    NaN or ``+inf`` logit, or every logit ``-inf``) becomes ``[0.0, 1.0, 0.0]`` instead, the original's
    fallback; a finite row never does. Returns the probabilities ``[N, 3]`` and a boolean ``[N]`` that
    marks the replaced rows. Raises ``ValueError`` unless ``logits`` has 3 columns.
    """
    rows = np.asarray(logits, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != len(NAN_FALLBACK):
        raise ValueError(f"the original's guarded softmax is 3-class: expected logits [N, 3], got {rows.shape}")
    probs = np.empty_like(rows)
    guarded = np.zeros(len(rows), dtype=bool)
    with np.errstate(invalid="ignore"):  # inf - inf in a row the guard replaces
        for i, x in enumerate(rows):  # row by row, the original's very operations
            e_x = np.exp(x - np.max(x))
            p = e_x / e_x.sum(axis=0)
            guarded[i] = np.isnan(p).any()
            probs[i] = NAN_FALLBACK if guarded[i] else p
    return probs, guarded


def topk_indices(scores: Sequence[float], k: int = TOPK) -> list[int]:
    """Positions of the ``k`` highest ``scores``, as the original's ``sorted(range(len(s)), key=lambda i: s[i])[-k:]``.

    The order is by ascending score; of equal scores the later position ranks higher; a post shorter
    than ``k`` gives every position.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")  # [-0:] would select every position
    return sorted(range(len(scores)), key=lambda i: scores[i])[-k:]


def contrast_inputs(tokens: Sequence, topk: Sequence[int], is_bert: bool) -> tuple[list, list]:
    """``(sufficiency, comprehensiveness)`` inputs of a post, built as ``convert_data`` builds them.

    Sufficiency keeps the tokens at ``topk`` in their original order, BERT wrapping them in 101 ... 102
    again (a ``[CLS]``/``[SEP]`` among the top k then appears twice); comprehensiveness keeps every other
    token (there a ``[CLS]``/``[SEP]`` among the top k is gone). ``tokens`` is the whole post, also past
    the model window: the loader cuts the result at ``max_length`` afterwards, as in the original.
    """
    top = set(topk)
    kept = [t for i, t in enumerate(tokens) if i in top]
    rest = [t for i, t in enumerate(tokens) if i not in top]
    if is_bert:
        kept = [CLS_ID, *kept, SEP_ID]
    return kept, rest


def token_scores(model: nn.Module, posts: Sequence[Example], cfg: TrainConfig) -> dict[str, Prediction]:
    """Class probabilities and [Attn] token scores of every post, keyed by ``post_id`` in input order.

    ``posts`` are run in eval mode on the model's device, batched by ``cfg.batch_size`` and cut at
    ``cfg.max_length``. ``scores`` are the attention at the positions whose mask is True: the
    attention vector of BiRNN-Attn, or the mean over the heads of the last BERT layer's ``[CLS]`` row
    (``[CLS]`` and ``[SEP]`` included). Probabilities follow ``cfg.mode`` (module docstring). Models
    without attention, and configurations that are not 3-class, raise ``ValueError``.
    """
    scored = _run(model, posts, cfg)
    preds: dict[str, Prediction] = {}
    for post, p, s in zip(posts, scored.probs, scored.scores):
        if post.post_id in preds:
            raise ValueError(f"duplicate post_id {post.post_id!r}")
        preds[post.post_id] = Prediction(probs=p, scores=s)
    return preds


def explanation_records(
    model: nn.Module, cfg: TrainConfig, posts_toxic_test: Sequence[Example], *, attention_heads: bool = False
) -> tuple[list[dict], dict]:
    """ERASER result dicts of the toxic test posts, in the original schema, and statistics.

    One dict per post, in input order: ``annotation_id``, ``classification`` (predicted class),
    ``classification_scores`` (probability per class name), ``rationales`` (one entry: ``docid``,
    ``hard_rationale_predictions`` = the top 5 as 1-token spans ``{end_token, start_token}`` in
    ascending score order, ``soft_rationale_predictions`` = the token scores, ``truth`` = the true class
    index), ``sufficiency_classification_scores`` and ``comprehensiveness_classification_scores``.
    With ``attention_heads`` and a model whose attention has heads (BERT), each dict also holds
    ``attention_heads``: one list per head of the layer (12 for bert-base), each as long as
    ``soft_rationale_predictions``, which stays their mean, with 6 significant digits (``_significant``);
    the ERASER scorer ignores the key. A BiRNN record never holds it.
    The statistics, post ids in input order: ``n_posts``, every post; ``n_empty_contrast`` and
    ``empty_post_ids``, the posts whose sufficiency or comprehensiveness input is empty, in every mode
    (how such an input is fed: module docstring); ``n_nan_guarded`` and ``nan_guarded_post_ids``, the
    posts with a class-probability row (the post's, or its sufficiency or comprehensiveness input's) that
    the original's NaN guard replaced by ``[0.0, 1.0, 0.0]`` (faithful mode only, so none in paper mode).

    Needs a 3-class configuration. Raises ``RuntimeError`` if a token score, or in paper mode a class
    probability, is not finite, so that no NaN reaches the ERASER averages.
    """
    is_bert = cfg.model == "bert"
    full = _run(model, posts_toxic_test, cfg)
    with_heads = attention_heads and full.heads is not None
    tops = [topk_indices(s) for s in full.scores]

    contrast: dict[str, list[Example]] = {"sufficiency": [], "comprehensiveness": []}
    unmask_first: dict[str, set[int]] = {name: set() for name in contrast}  # paper mode's empty rule
    empty_post_ids: list[str] = []
    for row, (post, top) in enumerate(zip(posts_toxic_test, tops)):
        inputs = dict(zip(contrast, contrast_inputs(post.input_ids, top, is_bert)))
        if not all(inputs.values()):
            empty_post_ids.append(post.post_id)
        for name, ids in inputs.items():
            if not ids and cfg.mode == "paper" and not is_bert:  # the empty rule
                ids = [PAD_ID]
                unmask_first[name].add(row)
            contrast[name].append(Example(post.post_id, list(ids), [0.0] * len(ids), post.label))  # att_vals unused
    sufficiency = _run(model, contrast["sufficiency"], cfg, unmask_first["sufficiency"])
    comprehensiveness = _run(model, contrast["comprehensiveness"], cfg, unmask_first["comprehensiveness"])
    runs = (full, sufficiency, comprehensiveness)

    bad = [post.post_id for i, post in enumerate(posts_toxic_test)
           if not (np.isfinite(full.scores[i]).all() and all(np.isfinite(run.probs[i]).all() for run in runs))]
    if bad:
        raise RuntimeError(f"non-finite class probabilities or [Attn] scores for {len(bad)} posts: {bad[:10]}")
    nan_guarded_post_ids = [post.post_id for i, post in enumerate(posts_toxic_test)
                            if any(run.guarded[i] for run in runs)]

    records = []
    for i, (post, top) in enumerate(zip(posts_toxic_test, tops)):
        record = {
            "annotation_id": post.post_id,
            "classification": CLASS_NAMES[int(full.predicted[i])],
            "classification_scores": _by_class(full.probs[i]),
            "rationales": [{
                "docid": post.post_id,
                "hard_rationale_predictions": [{"end_token": j + 1, "start_token": j} for j in top],
                "soft_rationale_predictions": full.scores[i],
                "truth": int(post.label),
            }],
            "sufficiency_classification_scores": _by_class(sufficiency.probs[i]),
            "comprehensiveness_classification_scores": _by_class(comprehensiveness.probs[i]),
        }
        if with_heads:
            record["attention_heads"] = _significant_heads(full.heads[i])
        records.append(record)
    stats = {
        "n_posts": len(records),
        "n_empty_contrast": len(empty_post_ids),
        "empty_post_ids": empty_post_ids,
        "n_nan_guarded": len(nan_guarded_post_ids),
        "nan_guarded_post_ids": nan_guarded_post_ids,
    }
    return records, stats


def attention_records(model: nn.Module, cfg: TrainConfig, posts: Sequence[Example]) -> list[dict]:
    """The [Attn] scores of ``posts`` (e.g. the normal test posts, which are not explained), from the pass over the whole
    posts that gives the explanations' ``soft_rationale_predictions``.

    One dict per post, in input order: ``post_id``, ``label`` (the true class index), ``scores`` (the quantity of
    ``soft_rationale_predictions``) and, for a model whose attention has heads (BERT), ``attention_heads`` as
    ``explanation_records(..., attention_heads=True)`` writes it; every value with 6 significant digits
    (``_significant``). Needs a 3-class configuration. Raises ``RuntimeError`` if a score is not finite.
    """
    scored = _run(model, posts, cfg)
    bad = [post.post_id for post, scores in zip(posts, scored.scores) if not np.isfinite(scores).all()]
    if bad:
        raise RuntimeError(f"non-finite [Attn] scores for {len(bad)} posts: {bad[:10]}")
    records = []
    for i, post in enumerate(posts):
        record = {"post_id": post.post_id, "label": int(post.label),
                  "scores": [_significant(v) for v in scored.scores[i]]}
        if scored.heads is not None:
            record["attention_heads"] = _significant_heads(scored.heads[i])
        records.append(record)
    return records


def _by_class(probs: np.ndarray) -> dict[str, float]:
    return {name: float(p) for name, p in zip(CLASS_NAMES, probs, strict=True)}


@torch.no_grad()
def _run(
    model: nn.Module,
    examples: Sequence[Example],
    cfg: TrainConfig,
    unmask_first: Collection[int] = (),
) -> _Scored:
    """Class probabilities, predicted classes and visible-token scores of ``examples``, in order.

    The examples at the indices in ``unmask_first`` get their mask switched on at position 0 (paper mode's
    empty rule). In faithful mode a BERT row without visible position is fed with every position visible,
    as transformers 2.5.1 computed it (module docstring); its scores stay empty. The probabilities are
    ``nan_guarded_softmax`` of the logits in faithful mode, their plain softmax in paper mode; the
    predicted class is the argmax of the logits, as in the original. For an attention with heads (BERT),
    ``heads`` also holds each head's attention at the positions of the scores, which are their mean.
    """
    if cfg.num_classes != len(CLASS_NAMES):
        raise ValueError(
            f"[Attn] explanations are scored on {len(CLASS_NAMES)} classes, got num_classes={cfg.num_classes}")
    _check_attention_layer(model)
    model.eval()
    device = next(model.parameters()).device
    as_transformers_2_5_1 = cfg.mode == "faithful" and cfg.model == "bert"
    logits: list[np.ndarray] = []
    scores: list[list[float]] = []
    heads: list[list[list[float]]] | None = None
    start = 0
    for batch in make_loader(examples, cfg.batch_size, cfg.max_length):
        mask = batch["mask"]
        for row in range(mask.shape[0]):
            if start + row in unmask_first:
                mask[row, 0] = True
        start += mask.shape[0]
        model_mask = mask
        no_visible = ~mask.any(dim=1)
        if as_transformers_2_5_1 and no_visible.any():
            model_mask = mask.clone()
            model_mask[no_visible] = True
        out = model(batch["input_ids"].to(device), model_mask.to(device))
        if out.attention is None:
            raise ValueError("the model returns no attention; [Attn] explanations need BiRNN-Attn or BERT")
        attention = out.attention.float().cpu().numpy()
        row_masks = mask.numpy()
        if attention.ndim == 3:  # BERT: [B, heads, T], the original's np.mean(outputs[1][11][:, :, 0, :], axis=1)
            heads = [] if heads is None else heads
            heads += [[[float(v) for v in head[row_mask]] for head in row_heads]
                      for row_heads, row_mask in zip(attention, row_masks)]
            attention = np.mean(attention, axis=1)
        logits.append(out.logits.float().cpu().numpy())
        scores += [[float(v) for v in row_scores[row_mask]] for row_scores, row_mask in zip(attention, row_masks)]
    all_logits = np.concatenate(logits) if logits else np.zeros((0, len(CLASS_NAMES)), dtype=np.float32)
    if cfg.mode == "faithful":
        probs, guarded = nan_guarded_softmax(all_logits)
    else:
        probs, guarded = softmax_np(all_logits), np.zeros(len(all_logits), dtype=bool)
    return _Scored(probs, guarded, np.argmax(all_logits, axis=1), scores, heads)


def _check_attention_layer(model: nn.Module) -> None:
    """BERT explanations read the last layer; ``SupervisedAttentionBert`` returns layer ``supervised_layer_pos``."""
    layer = getattr(model, "supervised_layer_pos", None)
    n_layers = getattr(getattr(model, "config", None), "num_hidden_layers", None)
    if layer is not None and n_layers is not None and layer != n_layers - 1:
        raise ValueError(
            f"[Attn] explanations average the heads of the last layer ({n_layers - 1}), but this model "
            f"returns the attention of layer {layer} (supervised_layer_pos)"
        )
