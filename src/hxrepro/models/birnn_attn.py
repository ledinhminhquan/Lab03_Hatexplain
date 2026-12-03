"""BiRNN-Attn and BiRNN-HateXplain: port of ``BiAtt_RNN`` (``Models/otherModels.py`` L120-166)
with ``Attention_LBSA`` (``Models/attentionLayer.py`` L67-131).

The two variants are the same model; only training differs (attention supervision, ``train_att``).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from hxrepro.models import ModelOutput
from hxrepro.models.birnn import SampleDropout, make_rnn, pretrained_embedding


class AttentionLBSA(nn.Module):
    """Additive attention of the original (``Attention_LBSA``, softmax variant).

    ``u_t = tanh(W h_t + b)`` with ``W`` ``[F, F]``, ``e_t = u_t . c`` with context vector ``c``;
    positions where ``mask`` is False get ``-inf`` before the softmax over time. Returns the
    weighted sum ``[B, F]`` and the weights ``[B, T]``. A row with no True position gives NaN
    weights, as in the original.
    """

    def __init__(self, feature_dim: int):
        super().__init__()
        self.feature_dim = feature_dim
        weight = torch.zeros(feature_dim, feature_dim)
        nn.init.xavier_uniform_(weight)
        self.weight = nn.Parameter(weight)
        context = torch.zeros(feature_dim, 1)
        nn.init.xavier_uniform_(context)
        self.context_vector = nn.Parameter(context)
        self.b = nn.Parameter(torch.zeros(feature_dim))

    def forward(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        batch, steps, _ = x.shape
        eij = torch.tanh(torch.mm(x.reshape(-1, self.feature_dim), self.weight) + self.b)
        eij = torch.mm(eij, self.context_vector).view(batch, steps)
        a = torch.softmax(eij.masked_fill(~mask, float("-inf")), dim=1)
        return torch.sum(x * a.unsqueeze(-1), 1), a


class BiRNNAttn(nn.Module):
    """Bidirectional LSTM/GRU states -> :class:`AttentionLBSA` -> dropout -> ``Linear(2H, fc_size)``
    -> ReLU -> dropout -> ``Linear(fc_size, C)``, with dropout ``drop_fc`` both times.

    ``fc_size`` is the hidden FC width; the original sets it to ``args["batch_size"]`` by mistake,
    so the factory passes the training batch size (kept for fidelity). ``mask``, not
    ``input_ids > 0``, decides where attention may look. Nothing is packed, as in the original.
    """

    def __init__(
        self,
        embeddings: np.ndarray,
        num_classes: int,
        hidden_size: int,
        fc_size: int,
        seq_model: str = "lstm",
        drop_embed: float = 0.0,
        drop_fc: float = 0.0,
        drop_hidden: float = 0.0,
        train_embed: bool = False,
    ):
        super().__init__()
        self.embedding = pretrained_embedding(embeddings, train_embed)
        self.seq_model = make_rnn(seq_model, self.embedding.embedding_dim, hidden_size, True, drop_hidden)
        self.dropout_embed = SampleDropout(drop_embed)
        self.dropout_fc = nn.Dropout(drop_fc)
        self.seq_attention = AttentionLBSA(2 * hidden_size)
        self.linear = nn.Linear(2 * hidden_size, fc_size)
        self.relu = nn.ReLU()
        self.out = nn.Linear(fc_size, num_classes)

    def forward(self, input_ids: Tensor, mask: Tensor) -> ModelOutput:
        h = self.dropout_embed(self.embedding(input_ids))
        h_seq, _ = self.seq_model(h)  # [B, T, 2H]
        context, att = self.seq_attention(h_seq, mask)
        conc = self.dropout_fc(context)
        conc = self.relu(self.linear(conc))
        conc = self.dropout_fc(conc)
        return ModelOutput(logits=self.out(conc), attention=att)
