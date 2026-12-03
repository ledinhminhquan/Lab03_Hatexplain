"""Classifiers ported from the original HateXplain code (``third_party/HateXplain/Models``).

Every model is called as ``model(input_ids, mask)`` with ``input_ids`` ``[B, T]`` (long) and
``mask`` ``[B, T]`` (bool, True = real token) and returns a :class:`ModelOutput`. Unlike the
original, the models compute no loss (see ``hxrepro.losses``). Build them with
``hxrepro.models.factory.build_model``.
"""
from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass
class ModelOutput:
    """Class scores plus the attention used for supervision and [Attn] explanations.

    ``logits``: ``[B, C]``, before softmax.
    ``attention``: ``None`` for BiRNN and CNN-GRU; ``[B, T]`` softmax weights for BiRNN-Attn;
    ``[B, H, T]`` for BERT, the ``[CLS]`` row of every head in layer ``supervised_layer_pos``.
    """

    logits: Tensor
    attention: Tensor | None
