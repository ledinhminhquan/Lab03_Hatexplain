"""Examples and DataLoaders: ground-truth attention plus "post" padding/truncation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch
from torch.utils.data import DataLoader, RandomSampler

from hxrepro.data.align import AlignedPost
from hxrepro.data.gt_attention import gt_attention
from hxrepro.data.vocab import Vocab, encode

LABELS = {3: ["hatespeech", "normal", "offensive"], 2: ["non-toxic", "toxic"]}


def encode_label(label: str, num_classes: int) -> int:
    """Class index of ``label`` in ``LABELS[num_classes]``."""
    if num_classes not in LABELS:
        raise ValueError(f"num_classes must be one of {sorted(LABELS)}, got {num_classes}")
    if label not in LABELS[num_classes]:
        raise ValueError(f"label {label!r} is not one of {LABELS[num_classes]}")
    return LABELS[num_classes].index(label)


@dataclass
class Example:
    """One model input: token ids, ground-truth attention (same length) and class index."""

    post_id: str
    input_ids: list[int]
    att_vals: list[float]
    label: int


def make_examples(
    posts: Sequence[AlignedPost],
    num_classes: int,
    mode: str,
    token_mode: Literal["word", "bert"],
    vocab: Vocab | None,
    *,
    tau: float = 1.0,
    max_length: int | None = None,
) -> list[Example]:
    """Turn aligned posts into examples.

    ``mode`` is the ground-truth attention mode (``faithful``/``paper``). In
    ``word`` token mode ``vocab`` encodes the words; in ``bert`` mode the tokens
    already are ids and [CLS]/[SEP] are the special positions (paper mode only).
    Paper mode averages each post's real rationale masks (``n_rationales``),
    faithful mode the three zero-padded masks; both divide the mean by ``tau``
    before the softmax (``gt_attention``; faithful ``tau`` 1 is the original). A post
    whose ground truth cannot be built (e.g. a toxic post without rationale in
    paper mode) raises ``ValueError`` naming its ``post_id``.

    In paper mode ``max_length`` keeps only the first positions of each post and the ground truth
    is built on them, so it sums to 1 over what the model sees ([CLS]/[SEP] get 0 for normal and
    toxic posts alike; a cut-off [SEP] is no longer special). Faithful mode ignores ``max_length``
    and keeps the original, which cuts after the softmax (``make_loader``).
    """
    if token_mode not in ("word", "bert"):
        raise ValueError(f"token_mode must be 'word' or 'bert', got {token_mode!r}")
    if token_mode == "word" and vocab is None:
        raise ValueError("token_mode 'word' needs a vocab")
    out = []
    for p in posts:
        label = p.label3 if num_classes == 3 else p.label2
        tokens, masks = p.tokens, p.masks
        if mode == "paper" and max_length is not None:
            tokens, masks = tokens[:max_length], [m[:max_length] for m in masks]
        if token_mode == "word":
            ids, special = encode(tokens, vocab), ()
        else:
            ids = [int(t) for t in tokens]
            special = tuple(i for i in (0, len(p.tokens) - 1) if i < len(tokens))  # a cut-off [SEP] is not visible
        try:  # faithful mode ignores n_rationales and special_positions
            att = gt_attention(masks, label, mode, tau=tau, n_rationales=p.n_rationales, special_positions=special)
        except ValueError as err:
            raise ValueError(f"{p.post_id}: {err}") from err
        out.append(Example(p.post_id, ids, [float(v) for v in att], encode_label(label, num_classes)))
    return out


def make_loader(
    examples: Sequence[Example],
    batch_size: int,
    max_length: int = 128,
    shuffle: bool = False,
    seed: int = 0,
) -> DataLoader:
    """DataLoader that pads/truncates at the end ("post") to ``max_length``.

    Every batch is padded to exactly ``max_length``; ``mask = input_ids > 0``.
    ``shuffle`` uses a ``RandomSampler`` seeded with ``seed``.
    """
    def collate(batch: list[Example]) -> dict:
        t = max_length
        ids = torch.zeros(len(batch), t, dtype=torch.long)
        att = torch.zeros(len(batch), t, dtype=torch.float32)
        for i, e in enumerate(batch):
            n = min(t, len(e.input_ids))
            ids[i, :n] = torch.tensor(e.input_ids[:n], dtype=torch.long)
            att[i, :n] = torch.tensor(e.att_vals[:n], dtype=torch.float32)
        return {
            "input_ids": ids,
            "att_vals": att,
            "mask": ids > 0,
            "labels": torch.tensor([e.label for e in batch], dtype=torch.long),
            "post_ids": [e.post_id for e in batch],
        }

    sampler = None
    if shuffle:
        sampler = RandomSampler(examples, generator=torch.Generator().manual_seed(seed))
    return DataLoader(examples, batch_size=batch_size, sampler=sampler, collate_fn=collate)
