"""CNN-GRU: port of ``CNN_GRU`` (``Models/otherModels.py`` L90-118)."""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from hxrepro.models import ModelOutput
from hxrepro.models.birnn import make_rnn, pretrained_embedding


class CNNGRU(nn.Module):
    """Three ``Conv1d`` (100 filters of width 2, 3 and 4), each followed by ``MaxPool1d(4)`` ->
    joined along the time axis -> ``MaxPool1d(4)`` -> ``GRU(100, 100)`` -> max over time ->
    dropout ``drop_fc`` -> ``Linear(100, C)``.

    The embedding dropout drops whole token vectors: the original applies ``nn.Dropout2d`` straight
    to the 3-D ``[B, T, E]`` tensor, which PyTorch treats as channel dropout over the ``T`` positions;
    ``nn.Dropout1d`` is that same operation without the deprecation warning. The original subclasses
    ``BiRNN`` but replaces its RNN and never uses its ``linear1``/``linear2``, so those are not built
    here and ``seq_model``/``hidden_size`` play no part.
    """

    def __init__(
        self,
        embeddings: np.ndarray,
        num_classes: int,
        drop_embed: float = 0.0,
        drop_fc: float = 0.0,
        drop_hidden: float = 0.0,
        train_embed: bool = False,
    ):
        super().__init__()
        self.embedding = pretrained_embedding(embeddings, train_embed)
        embed_size = self.embedding.embedding_dim
        self.dropout_embed = nn.Dropout1d(drop_embed)
        self.dropout_fc = nn.Dropout(drop_fc)
        self.conv1 = nn.Conv1d(embed_size, 100, 2)
        self.conv2 = nn.Conv1d(embed_size, 100, 3, padding=1)
        self.conv3 = nn.Conv1d(embed_size, 100, 4, padding=2)
        self.maxpool = nn.MaxPool1d(4, stride=4)
        self.seq_model = make_rnn("gru", 100, 100, False, drop_hidden)
        self.out = nn.Linear(100, num_classes)

    def forward(self, input_ids: Tensor, mask: Tensor) -> ModelOutput:
        """``mask`` is unused, as in the original."""
        h = self.dropout_embed(self.embedding(input_ids)).permute(0, 2, 1)  # [B, E, T]
        convs = [self.maxpool(conv(h)) for conv in (self.conv1, self.conv2, self.conv3)]
        h_seq, _ = self.seq_model(self.maxpool(torch.cat(convs, dim=2)).permute(0, 2, 1))
        # global max pooling over time; squeeze(1), not the original's squeeze(), keeps a batch of one 2-D
        pooled = torch.topk(h_seq, 1, dim=1).values.squeeze(1)
        return ModelOutput(logits=self.out(self.dropout_fc(pooled)), attention=None)
