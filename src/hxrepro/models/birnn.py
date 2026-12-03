"""BiRNN, port of ``BiRNN`` (``Models/otherModels.py`` L16-68), and the parts it shares with
BiRNN-Attn and CNN-GRU (both subclass ``BiRNN`` in the original)."""
from __future__ import annotations

import warnings

import numpy as np
import torch
from torch import Tensor, nn

from hxrepro.models import ModelOutput

_RNNS = {"lstm": nn.LSTM, "gru": nn.GRU}


def pretrained_embedding(embeddings: np.ndarray, train_embed: bool) -> nn.Embedding:
    """Embedding layer holding a float32 copy of ``embeddings`` ``[V, E]``, trained only if ``train_embed``.

    As in the original there is no ``padding_idx``: a trained embedding also updates row 0.
    """
    weight = torch.tensor(np.asarray(embeddings, dtype=np.float32))
    return nn.Embedding.from_pretrained(weight, freeze=not train_embed)


def make_rnn(kind: str, input_size: int, hidden_size: int, bidirectional: bool, dropout: float) -> nn.RNNBase:
    """One-layer, batch-first ``nn.LSTM`` (``kind="lstm"``) or ``nn.GRU`` (``kind="gru"``).

    ``dropout`` (the config's ``drop_hidden``) is passed on as in the original, although PyTorch
    applies it only between stacked layers, i.e. never here; PyTorch's warning about that is silenced.
    """
    if kind not in _RNNS:
        raise ValueError(f"seq_model must be one of {sorted(_RNNS)}, got {kind!r}")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="dropout option adds dropout after all but last recurrent layer")
        return _RNNS[kind](input_size, hidden_size, bidirectional=bidirectional, batch_first=True, dropout=dropout)


class SampleDropout(nn.Dropout2d):
    """Embedding dropout of BiRNN and BiRNN-Attn: ``nn.Dropout2d`` on the ``[1, B, T, E]`` view.

    The batch axis takes the channel role, so each post's whole embedding matrix is zeroed with
    probability ``p`` and the kept posts are scaled by ``1 / (1 - p)``, exactly like the original's
    ``squeeze(dropout_embed(unsqueeze(h, 0)))``.
    """

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.unsqueeze(0)).squeeze(0)


class BiRNN(nn.Module):
    """Bidirectional LSTM/GRU over the padded post, classified from its final hidden states.

    ``h = [h_fwd at T; h_bwd at 1]`` -> dropout -> ``Linear(2H, H)`` -> ReLU -> dropout ->
    ``Linear(H, C)``, with dropout ``drop_fc`` both times. Nothing is packed: the forward
    direction also reads the padding, as in the original.
    """

    def __init__(
        self,
        embeddings: np.ndarray,
        num_classes: int,
        hidden_size: int,
        seq_model: str = "lstm",
        drop_embed: float = 0.0,
        drop_fc: float = 0.0,
        drop_hidden: float = 0.0,
        train_embed: bool = False,
    ):
        super().__init__()
        self.embedding = pretrained_embedding(embeddings, train_embed)
        self.seq_model = make_rnn(seq_model, self.embedding.embedding_dim, hidden_size, True, drop_hidden)
        self.linear1 = nn.Linear(2 * hidden_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, num_classes)
        self.dropout_embed = SampleDropout(drop_embed)
        self.dropout_fc = nn.Dropout(drop_fc)

    def forward(self, input_ids: Tensor, mask: Tensor) -> ModelOutput:
        """``mask`` is unused, as in the original."""
        h = self.dropout_embed(self.embedding(input_ids))
        _, hidden = self.seq_model(h)
        if isinstance(hidden, tuple):  # LSTM returns (h_n, c_n)
            hidden = hidden[0]
        hidden = hidden.transpose(0, 1).reshape(input_ids.size(0), -1)  # [B, 2H]
        hidden = self.dropout_fc(hidden)
        hidden = torch.relu(self.linear1(hidden))
        hidden = self.dropout_fc(hidden)
        return ModelOutput(logits=self.linear2(hidden), attention=None)
