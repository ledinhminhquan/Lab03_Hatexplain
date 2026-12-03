"""Vocabulary and embedding matrix for the non-BERT models.

``build_vocab`` follows the original ``Vocab_own.create_vocab``: ids start at 1
in order of first appearance, words missing from GloVe are replaced by
``"unk"`` (and share its id), ``<pad>`` is id 0. Mode ``faithful`` reproduces
the original off-by-one: the zero vector of ``<pad>`` is appended at the *end*
of the matrix, so row ``i`` holds the vector of the word with id ``i + 1``
(``<pad>`` gets the first word's vector, the last word gets zeros). Mode
``paper`` puts the zero vector first, so row ``i`` belongs to id ``i``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Mapping, Sequence

import numpy as np

DIM = 300
MODES = ("faithful", "paper")


@dataclass
class Vocab:
    """``stoi``/``itos`` include ``<pad>`` (id 0); ``embeddings`` is ``[len(stoi), 300]``."""

    stoi: dict[str, int]
    itos: dict[int, str]
    embeddings: np.ndarray


def build_vocab(
    train_token_lists: Iterable[Sequence[str]],
    vectors: Mapping[str, np.ndarray],
    mode: Literal["faithful", "paper"] = "faithful",
) -> Vocab:
    """Build the vocabulary from training token lists.

    ``vectors`` maps words to 300-d vectors and must contain ``"unk"``; a word
    absent from it is replaced by ``"unk"``.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    stoi: dict[str, int] = {}
    itos: dict[int, str] = {}
    rows: list[np.ndarray] = []
    for tokens in train_token_lists:
        for word in tokens:
            if word not in vectors:
                word = "unk"
            if word not in stoi:
                stoi[word] = len(rows) + 1
                itos[len(rows) + 1] = word
                rows.append(np.asarray(vectors[word], dtype=np.float32))
    stoi["<pad>"] = 0
    itos[0] = "<pad>"
    pad = np.zeros((1, DIM), dtype=np.float32)
    body = np.stack(rows) if rows else np.zeros((0, DIM), dtype=np.float32)
    parts = [body, pad] if mode == "faithful" else [pad, body]
    return Vocab(stoi=stoi, itos=itos, embeddings=np.concatenate(parts))


def encode(tokens: Sequence[str], vocab: Vocab) -> list[int]:
    """Token ids; words outside the vocabulary map to ``stoi["unk"]``."""
    unk = vocab.stoi["unk"]
    return [vocab.stoi.get(t, unk) for t in tokens]
