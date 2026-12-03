"""Attention statistics of a finished run (spec sections 4.4 and 12.1), and the floor of its cross-entropy loss.

``attention_stats`` reads the toxic test posts that a 3-class run explains (``explanations_top5.jsonl``) and, when the
run has the file, its attention on the normal test posts (``attention_normal.jsonl``). It compares each post's attention
a with two references:

- g, the ground-truth attention the run trained towards. ``train.prepare`` rebuilds it from the run's configuration
  (mode, tau, max_length) at the positions the model sees; there it is renormalised to sum to 1, which changes only a
  post cut at max_length;
- the human rationale, the union of the annotators' masks: the ERASER ground truth.

Every statistic is a mean over the posts, in nats. An attention is renormalised over its positions too, which only
removes rounding (BERT's heads are stored with 6 significant digits). A logarithm of the attention takes it clamped at
the training loss's 1e-12, so a position the model gives 0 costs a large finite amount instead of an infinite one.
Per toxic post (``STATISTICS``):

- ``entropy_attention``: H(a);
- ``entropy_gt``: H(g);
- ``kl_gt_attention``: KL(g || a), the part of the cross entropy -sum g log a that training can remove;
- ``mass_on_rationale``: the attention on the human-rationale tokens;
- ``max_gt``: the largest weight of g (spec section 4.1: about 0.116 at tau 1 against 0.430 at tau 0.2).

For BERT the explanation is the mean of the 12 heads of the supervised layer's [CLS] row. Since the loss supervises
only the first ``num_supervised_heads`` of them, a record that keeps every head (``attention_heads``) also gives
``HEAD_STATISTICS`` per supervised head, and their mean over those heads. Per normal post (``NORMAL_STATISTICS``),
against the uniform distribution u over the post's positions, which is the faithful ground truth of a normal post:
H(a), ln n (the entropy of u), and KL(u || a).

``loss_floor`` is the floor of a cross-entropy attention loss (``att_loss`` ce). With g the ground truth at the visible
positions (unnormalised: its mass s is 1 unless the post is cut at max_length), the loss of a post is
-sum g log a = H(g) + s log s + s KL(g/s || a), where H(g) = -sum g log g. It cannot go below H(g) + s log s, which
it reaches at a = g/s. The floor is averaged as training averages its loss (per batch, then per epoch, over the run's
own batches), so that ``train_loss_att`` minus the floor is the KL part of the loss.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from hxrepro import train
from hxrepro.config import TrainConfig
from hxrepro.data import align
from hxrepro.data.batching import LABELS, Example, make_loader
from hxrepro.data.vocab import DIM
from hxrepro.evaluate.eraser import EXPLANATIONS_FILE
from hxrepro.evaluate.explain import NORMAL_ATTENTION_FILE
from hxrepro.evaluate.paired import read_jsonl
from hxrepro.losses import _MIN_ATTENTION as MIN_ATTENTION

STATISTICS = ("entropy_attention", "entropy_gt", "kl_gt_attention", "mass_on_rationale", "max_gt")
HEAD_STATISTICS = ("entropy_attention", "kl_gt_attention", "mass_on_rationale")
NORMAL_STATISTICS = ("entropy_attention", "entropy_uniform", "kl_uniform_attention")
NORMAL_HEAD_STATISTICS = ("entropy_attention", "kl_uniform_attention")
# The ground truth needs no word vector: every word gets unk's, a word model's ids then are all 1, and the mask
# (ids > 0) and the batches are those of training.
_NO_VECTORS = {"unk": np.zeros(DIM, dtype=np.float32)}


@dataclass(frozen=True)
class RunTruth:
    """What the statistics and the floor of the runs of one configuration read (``truth_key``): ``data``, the
    ``train.prepare`` examples (ground truth, ids) of every split, and ``rationales``, the union of the annotators'
    masks of every post of the cache."""

    data: train.PreparedData
    rationales: Mapping[str, tuple[bool, ...]]


def truth_key(cfg: TrainConfig) -> tuple:
    """The settings of ``cfg`` that its ``RunTruth`` depends on: runs that share them share it."""
    bert = cfg.model == "bert"
    return (cfg.dataset, bert, cfg.bert_name if bert else None, cfg.mode, cfg.tau, cfg.max_length, cfg.limit,
            cfg.num_classes)


def run_truth(cfg: TrainConfig) -> RunTruth:
    """The ``RunTruth`` of ``cfg``, from the aligned cache of its token mode. Raises ``FileNotFoundError`` when the
    cache is missing."""
    token_mode = "bert" if cfg.model == "bert" else "word"
    data = train.prepare(cfg, None if token_mode == "bert" else _NO_VECTORS)
    rationales = {post.post_id: tuple(any(values) for values in zip(*post.masks))
                  for post in align.load_cache(token_mode).values()}
    return RunTruth(data, rationales)


def run_file(run_dir: Path, name: str) -> Path | None:
    """``run_dir/name``, or its gzip archive ``name.gz`` (as ``results/`` keeps a run's per-post files); None when
    neither is there."""
    for path in (Path(run_dir) / name, Path(run_dir) / f"{name}.gz"):
        if path.is_file():
            return path
    return None


def _run(run_dir: Path, truth: RunTruth | None) -> tuple[dict, TrainConfig, RunTruth]:
    result = json.loads((Path(run_dir) / train.RESULT_FILE).read_text(encoding="utf8"))
    cfg = TrainConfig(**result["config"])
    truth = truth if truth is not None else run_truth(cfg)
    train.check_run_cache(result, truth.data)  # the ground truth must be the one the run trained with
    return result, cfg, truth


def _visible(example: Example, max_length: int) -> list[int]:
    """The positions of ``example`` that the model sees: the first ``max_length``, where the mask (id > 0) holds."""
    return [i for i, token in enumerate(example.input_ids[:max_length]) if token > 0]


def _example(examples: Mapping[str, Example], post_id: str, path: Path) -> Example:
    if post_id not in examples:
        raise ValueError(f"{path} holds post {post_id}, which is no test post of the run's cache")
    return examples[post_id]


def _distribution(values: Sequence[float], what: str) -> np.ndarray:
    p = np.asarray(values, dtype=np.float64)
    if not len(p) or not np.isfinite(p).all() or p.min() < 0 or p.sum() <= 0:
        raise ValueError(f"{what} is no distribution")
    return p / p.sum()


def _entropy(p: np.ndarray) -> float:
    positive = p[p > 0]
    return float(-(positive * np.log(positive)).sum())


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q), the logarithm of q clamped at ``MIN_ATTENTION``."""
    keep = p > 0
    return float((p[keep] * (np.log(p[keep]) - np.log(np.maximum(q[keep], MIN_ATTENTION)))).sum())


def _means(rows: Sequence[Mapping[str, float]], names: Sequence[str]) -> dict[str, float]:
    return {name: float(np.mean([row[name] for row in rows])) for name in names}


def _heads(record: Mapping, cfg: TrainConfig, n: int, post_id: str) -> list[np.ndarray] | None:
    """The supervised heads of a BERT record (``attention_heads``, their first ``num_supervised_heads``), or None for a
    record without heads."""
    if "attention_heads" not in record:
        return None
    heads = record["attention_heads"]
    if len(heads) < cfg.num_supervised_heads or any(len(head) != n for head in heads):
        raise ValueError(f"{post_id}: attention_heads holds {len(heads)} heads, not {cfg.num_supervised_heads} or more "
                         f"of {n} positions")
    return [_distribution(head, f"{post_id}: head {h + 1}") for h, head in enumerate(heads[:cfg.num_supervised_heads])]


def _head_summary(per_post_heads: list[list[dict]] | None, names: Sequence[str]) -> tuple[list | None, dict | None]:
    """Per supervised head the means over the posts, and the mean of those over the heads; (None, None) when the
    records keep no head. Raises ``ValueError`` when only some records keep them."""
    if not per_post_heads or all(heads is None for heads in per_post_heads):
        return None, None
    if any(heads is None for heads in per_post_heads):
        raise ValueError("only some records keep attention_heads")
    by_head = [_means([heads[h] for heads in per_post_heads], names) for h in range(len(per_post_heads[0]))]
    return by_head, _means(by_head, names)


def attention_stats(run_dir: Path, *, truth: RunTruth | None = None) -> dict:
    """The attention statistics of the finished 3-class run in ``run_dir`` (module docstring).

    ``truth`` is the run's ``RunTruth`` when the caller already has it (``truth_key``); by default it is rebuilt from
    the cache. Returns ``run_id``; ``n_posts`` (the explained toxic test posts) with the means of ``STATISTICS``;
    ``supervised_heads`` (one dict of ``HEAD_STATISTICS`` per supervised head) and ``supervised_heads_mean`` for a BERT
    run whose records keep every head, else None; and ``normal``: ``n_posts`` and the means of ``NORMAL_STATISTICS``
    (with ``supervised_heads`` and ``supervised_heads_mean`` of ``NORMAL_HEAD_STATISTICS`` likewise) when the run has
    ``attention_normal.jsonl``, else None. Raises ``FileNotFoundError`` without explanations or cache, and
    ``ValueError`` when the run was trained on another cache (``train.check_run_cache``), or an attention does not
    cover the positions its post shows the model.
    """
    run_dir = Path(run_dir)
    result, cfg, truth = _run(run_dir, truth)
    if cfg.num_classes != 3:
        raise ValueError(f"attention statistics read a 3-class run's explanations, {run_dir} has num_classes="
                         f"{cfg.num_classes}")
    explanations = run_file(run_dir, EXPLANATIONS_FILE)
    if explanations is None:
        raise FileNotFoundError(f"{run_dir / EXPLANATIONS_FILE} not found; run `hx explain --run {run_dir}`")
    examples = {example.post_id: example for example in truth.data.examples["test"]}
    rows, head_rows = [], []
    for record in read_jsonl(explanations):
        post_id = record["annotation_id"]
        positions = _visible(_example(examples, post_id, explanations), cfg.max_length)
        a = _distribution(record["rationales"][0]["soft_rationale_predictions"], f"{post_id}: the attention")
        if len(a) != len(positions):
            raise ValueError(f"{post_id}: {len(a)} attention scores for the {len(positions)} positions the model sees")
        g = _distribution([examples[post_id].att_vals[i] for i in positions], f"{post_id}: the ground truth")
        rationale = np.array([truth.rationales[post_id][i] for i in positions])
        rows.append({"entropy_attention": _entropy(a), "entropy_gt": _entropy(g), "kl_gt_attention": _kl(g, a),
                     "mass_on_rationale": float(a[rationale].sum()), "max_gt": float(g.max())})
        heads = _heads(record, cfg, len(a), post_id)
        head_rows.append(None if heads is None else [
            {"entropy_attention": _entropy(h), "kl_gt_attention": _kl(g, h),
             "mass_on_rationale": float(h[rationale].sum())} for h in heads])
    if not rows:
        raise ValueError(f"{explanations} holds no explanation")
    supervised, supervised_mean = _head_summary(head_rows, HEAD_STATISTICS)
    return {"run_id": cfg.run_id, "n_posts": len(rows), **_means(rows, STATISTICS), "supervised_heads": supervised,
            "supervised_heads_mean": supervised_mean, "normal": _normal_stats(run_dir, cfg, examples)}


def _normal_stats(run_dir: Path, cfg: TrainConfig, examples: Mapping[str, Example]) -> dict | None:
    """``attention_stats``' block of the normal test posts, or None without ``attention_normal.jsonl``."""
    path = run_file(run_dir, NORMAL_ATTENTION_FILE)
    if path is None:
        return None
    normal = LABELS[3].index("normal")
    rows, head_rows = [], []
    for line in read_jsonl(path):
        post_id = line["post_id"]
        if line["label"] != normal:
            raise ValueError(f"{path}: post {post_id} is not labelled normal")
        positions = _visible(_example(examples, post_id, path), cfg.max_length)
        a = _distribution(line["scores"], f"{post_id}: the attention")
        if len(a) != len(positions):
            raise ValueError(f"{post_id}: {len(a)} attention scores for the {len(positions)} positions the model sees")
        uniform = np.full(len(a), 1.0 / len(a))
        rows.append({"entropy_attention": _entropy(a), "entropy_uniform": math.log(len(a)),
                     "kl_uniform_attention": _kl(uniform, a)})
        heads = _heads(line, cfg, len(a), post_id)
        head_rows.append(None if heads is None else [
            {"entropy_attention": _entropy(h), "kl_uniform_attention": _kl(uniform, h)} for h in heads])
    if not rows:
        return None
    supervised, supervised_mean = _head_summary(head_rows, NORMAL_HEAD_STATISTICS)
    return {"n_posts": len(rows), **_means(rows, NORMAL_STATISTICS), "supervised_heads": supervised,
            "supervised_heads_mean": supervised_mean}


def _post_floor(example: Example, max_length: int) -> float:
    """-sum g log g + s log s of a post over the positions a training batch keeps (the first ``max_length``, where the
    id is not 0), g as the batch holds it (float32)."""
    g = np.array([example.att_vals[i] for i in _visible(example, max_length)], dtype=np.float32).astype(np.float64)
    positive = g[g > 0]
    s = float(g.sum())
    return float(-(positive * np.log(positive)).sum() + (s * math.log(s) if s > 0 else 0.0))


def loss_floor(run_dir: Path, *, truth: RunTruth | None = None) -> list[float]:
    """Per epoch, the floor of the cross-entropy attention loss of the finished run in ``run_dir``: the value its
    ``train_loss_att`` would take with the attention equal to the ground truth (module docstring), so that
    ``train_loss_att`` minus it is KL(g || a), averaged as the loss is.

    Each post's floor is averaged per batch, then over the epoch's batches, as training averages the loss. The batches
    are the run's own: a train loader made like ``train.prepare``'s, with the run's batch size and seed, is drawn
    once per epoch (with this machine's torch; a run trained under another version of torch could have drawn others).
    A BERT run's floor counts every supervised head in faithful mode, which sums them. ``truth`` is the run's
    ``RunTruth`` when the caller has it. Raises ``ValueError`` for a run whose attention loss is not the cross entropy:
    the original's loss cannot reach H(g), so the loss minus H(g) is no KL there.
    """
    run_dir = Path(run_dir)
    result, cfg, truth = _run(run_dir, truth)
    if not cfg.train_att or cfg.attention_loss_kind != "ce":
        raise ValueError(f"{cfg.run_id} trains no ce attention loss (att_loss {cfg.att_loss!r}, mode {cfg.mode!r}): "
                         "only the cross entropy has the floor H(g)")
    examples = truth.data.examples["train"]
    floors = np.array([_post_floor(example, cfg.max_length) for example in examples])
    loader = make_loader(examples, cfg.batch_size, cfg.max_length, shuffle=True, seed=cfg.seed)
    heads = cfg.num_supervised_heads if cfg.model == "bert" and cfg.mode == "faithful" else 1
    epochs = []
    for _ in range(cfg.epochs):  # every epoch draws the sampler through to its end, as a training epoch does
        batch_means = [floors[list(indices)].mean() for indices in loader.batch_sampler]
        epochs.append(heads * float(np.mean(batch_means)))
    return epochs
