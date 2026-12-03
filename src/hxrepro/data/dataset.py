"""HateXplain posts, majority voting, official splits and target communities."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from hxrepro import paths


@dataclass(frozen=True)
class Post:
    """One annotated post (three annotators)."""

    post_id: str
    tokens: tuple[str, ...]
    labels: tuple[str, str, str]
    targets: tuple[tuple[str, ...], ...]
    rationales: tuple[tuple[int, ...], ...]


def _hatexplain_dir() -> Path:
    return paths.data_dir() / "hatexplain"


def load_posts(path: Path | None = None) -> dict[str, Post]:
    """Read ``dataset.json`` into ``{post_id: Post}`` (file order)."""
    path = Path(path) if path is not None else _hatexplain_dir() / "dataset.json"
    with open(path, "r", encoding="utf8") as fh:
        raw = json.load(fh)
    out: dict[str, Post] = {}
    for key, rec in raw.items():
        ann = rec["annotators"][:3]
        out[key] = Post(
            post_id=key,
            tokens=tuple(rec["post_tokens"]),
            labels=tuple(a["label"] for a in ann),  # type: ignore[arg-type]
            targets=tuple(tuple(a["target"]) for a in ann),
            rationales=tuple(tuple(int(x) for x in r) for r in rec["rationales"]),
        )
    return out


def load_divisions(path: Path | None = None) -> dict[str, list[str]]:
    """Read the official ``post_id_divisions.json`` (train/val/test id lists)."""
    path = Path(path) if path is not None else _hatexplain_dir() / "post_id_divisions.json"
    with open(path, "r", encoding="utf8") as fh:
        return {k: list(v) for k, v in json.load(fh).items()}


def majority_label(labels: Sequence[str], num_classes: int) -> str:
    """Majority vote exactly as in the original ``get_annotated_data``.

    A label seen only once means no majority: ``"undecided"``. With
    ``num_classes == 2``, hatespeech/offensive map to ``"toxic"`` and normal to
    ``"non-toxic"``.
    """
    winner = max(labels, key=labels.count)
    if labels.count(winner) == 1:
        return "undecided"
    if num_classes == 2:
        return "toxic" if winner in ("hatespeech", "offensive") else "non-toxic"
    return winner


def majority_targets(targets: Sequence[Sequence[str]]) -> list[str]:
    """Communities named by more than one annotator, in first-seen order."""
    merged = [c for t in targets for c in t]
    return [c for c, n in Counter(merged).items() if n > 1]


def top_communities(posts: Mapping[str, Post], k: int = 10) -> list[str]:
    """Top-``k`` communities as selected by the original bias notebook.

    Reproduces ``generate_target_information`` (including its counting quirk:
    for a post with no majority community, the *last* community of that post is
    counted instead of ``'None'``) followed by ``most_common(k)`` after dropping
    ``'None'`` and ``'Other'``.
    """
    selected: list[str] = []
    key = None
    for post in posts.values():
        merged = [c for t in post.targets for c in t]
        counts = dict(Counter(merged))
        won = False
        for key in counts:
            if counts[key] > 1:
                selected.append(key)
                won = True
        if not won:
            selected.append(key)  # quirk of the original code
    counter = Counter(selected)
    counter.pop("None", None)
    counter.pop("Other", None)
    return [c for c, _ in counter.most_common(k)]


def community_map(
    posts: Mapping[str, Post], communities: Sequence[str]
) -> dict[str, list[str] | None]:
    """Per post, its majority communities restricted to ``communities`` (else ``None``)."""
    wanted = set(communities)
    out: dict[str, list[str] | None] = {}
    for pid, post in posts.items():
        kept = [c for c in majority_targets(post.targets) if c in wanted]
        out[pid] = kept or None
    return out
