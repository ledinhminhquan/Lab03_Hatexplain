"""Ground-truth attention vectors built from annotator rationale masks."""
from __future__ import annotations

from typing import Literal, Sequence

import numpy as np

_NORMAL_LABELS = ("normal", "non-toxic")


def _softmax(x: np.ndarray) -> np.ndarray:
    """Softmax with the max subtracted, as in the original ``softmax``."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)


def gt_attention(
    masks: Sequence[Sequence[int]],
    label: str,
    mode: Literal["faithful", "paper"] = "faithful",
    *,
    tau: float = 1.0,
    n_rationales: int = 3,
    special_positions: Sequence[int] = (),
) -> np.ndarray:
    """Aggregate per-annotator rationale masks into one attention distribution.

    ``faithful`` reproduces the original ``aggregate_attention`` (softmax branch):
    normal/non-toxic posts get a uniform vector over every position, others the
    softmax of the mean of the three masks divided by ``tau``. ``tau`` is
    ``1 / variance``: every ``best_model_json`` of the original sets ``variance``
    to 5 (``tau`` 0.2), but the original code makes it a no-op
    (``int(variance) * at_mask`` repeats the Python list of masks, which leaves
    their mean unchanged, and ``manual_training_inference.py`` sets ``variance``
    to 1 anyway). ``tau`` 1, the default, thus gives the original's ground truth
    bit for bit (x / 1.0 is exact). This mode needs exactly the 3 masks of an
    ``AlignedPost``, where a missing rationale is a zero mask as the original pads
    it, and raises ``ValueError`` otherwise; ``n_rationales`` and
    ``special_positions`` are ignored in it.

    ``paper`` averages the first ``n_rationales`` masks and divides by ``tau``
    before the softmax over the positions not in ``special_positions``, so a
    toxic post needs ``n_rationales`` >= 1 (else ``ValueError``); normal/non-toxic
    posts get a uniform vector over those positions. Either way the special
    positions ([CLS]/[SEP]) get 0 and the vector sums to 1.
    """
    if mode == "faithful":
        if len(masks) != 3:
            raise ValueError(f"faithful mode averages the 3 zero-padded masks of an AlignedPost, got {len(masks)}")
        n = len(masks[0])
        if label in _NORMAL_LABELS:
            return np.full(n, 1.0 / n, dtype=np.float64)
        mean = np.mean(np.asarray(masks[0:3], dtype=np.float64), axis=0)
        return _softmax(mean / tau)
    if mode == "paper":
        n = len(masks[0])
        out = np.zeros(n, dtype=np.float64)
        keep = np.ones(n, dtype=bool)
        keep[list(special_positions)] = False
        if label in _NORMAL_LABELS:
            out[keep] = 1.0 / keep.sum()
            return out
        if n_rationales < 1:
            raise ValueError(f"paper mode averages the rationale masks of a toxic post, "
                             f"got n_rationales={n_rationales}")
        mean = np.mean(np.asarray(masks[:n_rationales], dtype=np.float64), axis=0)
        out[keep] = _softmax(mean[keep] / tau)
        return out
    raise ValueError(f"unknown mode: {mode!r}")
