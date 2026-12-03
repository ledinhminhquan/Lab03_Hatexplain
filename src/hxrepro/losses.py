"""Classification loss and attention-supervision loss (``faithful`` = original code, ``paper`` = text of the paper)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from hxrepro.config import DEFAULT_ATTENTION_LOSS
from hxrepro.models import ModelOutput

if TYPE_CHECKING:
    from hxrepro.config import TrainConfig

# The cross entropy takes the log of the attention clamped at this value: a real token with 0 attention then costs a
# large finite loss instead of inf (or NaN, 0 x log 0, where its target is 0 too).
_MIN_ATTENTION = 1e-12


def classification_loss(logits: Tensor, labels: Tensor, class_weights: Tensor | None) -> Tensor:
    """Weighted cross entropy, mean-reduced (PyTorch divides by the summed weights of the batch)."""
    return F.cross_entropy(logits, labels, weight=class_weights, reduction="mean")


def _single_head_loss(att: Tensor, target: Tensor, mask: Tensor, kind: str) -> Tensor:
    """Per-sample sum over unmasked positions of ``-target * log(...)``, averaged over the batch."""
    mask = mask.bool()
    if kind == "faithful":
        # Original masked_cross_entropy: log-softmax over the (already softmaxed) attention of the real tokens.
        per_sample = [(-target[i][mask[i]] * F.log_softmax(att[i][mask[i]], dim=0)).sum() for i in range(att.shape[0])]
    else:
        # The true cross entropy (the paper's formula): plain log of the attention probabilities.
        per_sample = [
            (-target[i][mask[i]] * torch.log(att[i][mask[i]].clamp_min(_MIN_ATTENTION))).sum()
            for i in range(att.shape[0])
        ]
    return torch.stack(per_sample).sum() / att.shape[0]


def attention_loss(
    attention: Tensor,
    target: Tensor,
    mask: Tensor,
    mode: Literal["faithful", "paper"],
    num_heads: int = 1,
    *,
    kind: Literal["faithful", "ce"] | None = None,
) -> Tensor:
    """Cross entropy between the model attention and the ground-truth attention.

    ``attention``: ``[B, T]`` or ``[B, H, T]`` (only the first ``num_heads`` heads are used);
    ``target``: ``[B, T]``; ``mask``: ``[B, T]`` bool, True = real token.
    ``kind`` is the loss of each head, summed over the real tokens and averaged over the batch:
    ``faithful`` is the original's ``-sum target * log_softmax(attention)`` (a log-softmax of
    probabilities), ``ce`` the true cross entropy ``-sum target * log(attention)``, the attention
    clamped at 1e-12; ``None`` takes the loss of ``mode`` (faithful for ``faithful``, ce for
    ``paper``). The heads are combined by ``mode`` whatever ``kind``: ``faithful`` sums them
    (original code), ``paper`` averages them.
    """
    if mode not in ("faithful", "paper"):
        raise ValueError(f"mode must be 'faithful' or 'paper', got {mode!r}")
    if kind is None:
        kind = DEFAULT_ATTENTION_LOSS[mode]
    elif kind not in ("faithful", "ce"):
        raise ValueError(f"kind must be 'faithful', 'ce' or None, got {kind!r}")
    if attention.dim() == 2:
        attention = attention.unsqueeze(1)
    if num_heads > attention.shape[1]:
        raise ValueError(f"num_heads={num_heads} exceeds the {attention.shape[1]} available heads")
    losses = torch.stack([_single_head_loss(attention[:, h], target, mask, kind) for h in range(num_heads)])
    return losses.sum() if mode == "faithful" else losses.mean()


def total_loss(
    out: ModelOutput, batch: dict, cfg: TrainConfig, class_weights: Tensor | None
) -> tuple[Tensor, dict[str, float]]:
    """Classification loss plus ``cfg.att_lambda`` x attention loss when ``cfg.train_att``.

    The attention loss is ``cfg.attention_loss_kind``, its heads combined by ``cfg.mode`` (``attention_loss``).
    Returns the loss tensor and a dict with the float parts ``cls``, ``att`` and ``total``.
    """
    cls = classification_loss(out.logits, batch["labels"], class_weights)
    if cfg.train_att:
        if out.attention is None:
            raise ValueError("train_att is set but the model returned no attention")
        # BiRNN-Attn has a single [B, T] attention; BERT supervises the first num_supervised_heads heads.
        heads = 1 if out.attention.dim() == 2 else cfg.num_supervised_heads
        att = attention_loss(out.attention, batch["att_vals"], batch["mask"], cfg.mode, heads,
                             kind=cfg.attention_loss_kind)
        total = cls + cfg.att_lambda * att
        att_value = float(att.detach())
    else:
        total, att_value = cls, 0.0
    return total, {"cls": float(cls.detach()), "att": att_value, "total": float(total.detach())}
