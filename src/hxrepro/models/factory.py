"""Build the model a training configuration names (port of ``select_model``,
``manual_training_inference.py`` L62-90)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from torch import nn

# BERT_REVISION: the commit of BERT_NAME (the default bert_name) that BERT and its tokenizer are loaded at
from hxrepro.data.preprocess import BERT_NAME, BERT_REVISION
from hxrepro.models.birnn import BiRNN
from hxrepro.models.birnn_attn import BiRNNAttn
from hxrepro.models.cnn_gru import CNNGRU

if TYPE_CHECKING:
    from hxrepro.config import TrainConfig

MODEL_NAMES = ("birnn", "birnn_attn", "cnn_gru", "bert")


def bert_revision(cfg: TrainConfig) -> str | None:
    """The revision ``build_model`` loads ``cfg``'s BERT at: ``BERT_REVISION`` for ``BERT_NAME``; None (the name's
    default, e.g. a local folder) for any other ``bert_name``, and for a model that is not BERT."""
    return BERT_REVISION if cfg.model == "bert" and cfg.bert_name == BERT_NAME else None


def build_model(cfg: TrainConfig, embeddings: np.ndarray | None) -> nn.Module:
    """Model ``cfg.model`` with the architecture flags of ``cfg``.

    ``embeddings`` is the ``[V, E]`` matrix the BiRNN/BiRNN-Attn/CNN-GRU embedding starts from;
    BERT ignores it and is loaded with ``from_pretrained(cfg.bert_name, ...)`` from the HF cache, at
    ``bert_revision(cfg)`` when that pins one.
    """
    if cfg.model not in MODEL_NAMES:
        raise ValueError(f"model must be one of {MODEL_NAMES}, got {cfg.model!r}")
    if cfg.model == "bert":
        from hxrepro.models.bert import SupervisedAttentionBert  # imports transformers, which RNN runs skip

        revision = bert_revision(cfg)
        return SupervisedAttentionBert.from_pretrained(
            cfg.bert_name,
            **({} if revision is None else {"revision": revision}),
            num_labels=cfg.num_classes,
            hidden_dropout_prob=cfg.dropout_bert,
            attn_implementation="eager",  # SDPA and flash attention return no attention weights
            supervised_layer_pos=cfg.supervised_layer_pos,
        )
    if embeddings is None:
        raise ValueError(f"model {cfg.model!r} needs an embedding matrix")
    dropouts = dict(drop_embed=cfg.drop_embed, drop_fc=cfg.drop_fc, drop_hidden=cfg.drop_hidden)
    if cfg.model == "cnn_gru":
        return CNNGRU(embeddings, cfg.num_classes, train_embed=cfg.train_embed, **dropouts)
    if cfg.hidden_size is None:
        raise ValueError(f"model {cfg.model!r} needs hidden_size")
    if cfg.model == "birnn":
        return BiRNN(embeddings, cfg.num_classes, cfg.hidden_size, cfg.seq_model, train_embed=cfg.train_embed, **dropouts)
    return BiRNNAttn(
        embeddings,
        cfg.num_classes,
        cfg.hidden_size,
        fc_size=cfg.batch_size,  # the original's bug: BiAtt_RNN's hidden FC layer is batch_size wide
        seq_model=cfg.seq_model,
        train_embed=cfg.train_embed,
        **dropouts,
    )
