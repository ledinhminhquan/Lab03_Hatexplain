import json
from collections import Counter

import pandas as pd
import pytest

from hxrepro.data.dataset import (
    community_map,
    majority_label,
    majority_targets,
    top_communities,
)


def test_majority_rules():
    assert majority_label(["hatespeech", "offensive", "normal"], 3) == "undecided"
    assert majority_label(["normal", "normal", "offensive"], 3) == "normal"
    assert majority_label(["hatespeech", "offensive", "normal"], 2) == "undecided"
    assert majority_label(["hatespeech", "offensive", "offensive"], 2) == "toxic"
    assert majority_label(["hatespeech", "normal", "normal"], 2) == "non-toxic"


def test_majority_targets_order_and_threshold():
    t = (("Women", "Other"), ("Other", "Women", "Arab"), ("Arab",))
    assert majority_targets(t) == ["Women", "Other", "Arab"]
    assert majority_targets((("None",), ("Women",), ("Arab",))) == []


def test_load_posts_parses_fixture(tmp_path):
    from hxrepro.data.dataset import load_posts

    ann = lambda lab, tgt: {"label": lab, "annotator_id": 1, "target": tgt}
    raw = {"p1": {"post_id": "p1", "post_tokens": ["a", "b"],
                  "annotators": [ann("normal", ["None"]), ann("normal", ["None"]), ann("offensive", ["Women"])],
                  "rationales": [[0, 1], [1, 0]]}}
    f = tmp_path / "dataset.json"
    f.write_text(json.dumps(raw), encoding="utf8")
    p = load_posts(f)["p1"]
    assert p.tokens == ("a", "b")
    assert p.labels == ("normal", "normal", "offensive")
    assert p.targets == (("None",), ("None",), ("Women",))
    assert p.rationales == ((0, 1), (1, 0))


@pytest.mark.data
def test_counts_and_splits(posts, divisions):
    n_posts = len(posts)  # a count: on failure pytest would print the posts passed to len()
    assert n_posts == 20148
    lab = {k: majority_label(p.labels, 3) for k, p in posts.items()}
    assert sum(v == "undecided" for v in lab.values()) == 919
    assert {k: len(v) for k, v in divisions.items()} == {"train": 15383, "val": 1922, "test": 1924}
    dist = {s: Counter(lab[i] for i in ids) for s, ids in divisions.items()}
    assert dist["train"] == {"normal": 6251, "hatespeech": 4748, "offensive": 4384}
    assert dist["val"] == {"normal": 781, "hatespeech": 593, "offensive": 548}
    assert dist["test"] == {"normal": 782, "hatespeech": 594, "offensive": 548}
    ids = [i for v in divisions.values() for i in v]
    assert len(ids) == len(set(ids)) and all(lab[i] != "undecided" for i in ids)


@pytest.mark.data
def test_communities(posts, divisions):
    top = top_communities(posts)
    assert top == ["African", "Islam", "Jewish", "Homosexual", "Women",
                   "Refugee", "Arab", "Caucasian", "Asian", "Hispanic"]
    cmap = community_map(posts, top)
    test_counts = Counter(c for i in divisions["test"] for c in (cmap[i] or []))
    assert test_counts == {"African": 315, "Islam": 194, "Jewish": 188, "Homosexual": 182,
                           "Women": 147, "Refugee": 85, "Arab": 67, "Caucasian": 52,
                           "Asian": 36, "Hispanic": 35}
    assert sum(cmap[i] is None for i in divisions["test"]) == 834


@pytest.mark.data
def test_matches_original_target_logic(posts):
    from _original.bias_notebook import (
        generate_target_information,
        original_final_target_information,
        original_top_communities,
    )

    df = pd.DataFrame(
        [{"post_id": k, "target1": p.targets[0], "target2": p.targets[1], "target3": p.targets[2]}
         for k, p in posts.items()]
    )
    # The original takes lists; Post stores tuples.
    for c in ("target1", "target2", "target3"):
        df[c] = df[c].map(list)
    info, selected = generate_target_information(df)
    top_orig = original_top_communities(selected)
    top_ours = top_communities(posts)  # computed first: on failure pytest would print the posts passed in
    assert top_ours == top_orig

    final_orig = original_final_target_information(info, top_orig)
    mine = community_map(posts, top_orig)
    assert set(mine) == set(final_orig)
    bad = [i for i in final_orig
           if (None if final_orig[i] is None else set(final_orig[i]))
           != (None if mine[i] is None else set(mine[i]))]
    assert not bad, f"{len(bad)} posts differ, first ids: {bad[:5]}"


def test_fetch_rejects_wrong_hash(tmp_path, monkeypatch):
    import urllib.request

    from hxrepro.data.download import fetch_hatexplain

    def fake(url, filename):
        open(filename, "wb").write(b"not the real file")

    monkeypatch.setattr(urllib.request, "urlretrieve", fake)
    with pytest.raises(ValueError):
        fetch_hatexplain(tmp_path)
    assert not list(tmp_path.glob("*.json")) and not list(tmp_path.glob("*.part"))
