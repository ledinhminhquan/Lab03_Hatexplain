"""Tests for ekphrasis preprocessing and rationale alignment (word and WordPiece modes).

The tests of alignment and caching replace ekphrasis by a whitespace split (the ``stub_ekphrasis`` fixture), so that
they need no word statistics; those of ekphrasis's real output carry the ``ekphrasis`` marker. Equivalence tests on
real data report only post ids on mismatch, never tokens.
"""
import gzip
import hashlib
import json
import logging
import random
from dataclasses import replace

import pytest

from hxrepro import paths
from hxrepro.data import align, preprocess
from hxrepro.data.align import (align_post, build_cache, encode_words, load_cache, read_cache, segments,
                                write_cache)
from hxrepro.data.dataset import Post, load_posts
from hxrepro.data.download import SHA256

#: The one post whose rationale vector (48 values) is longer than its 47 tokens.
LENGTH_MISMATCH_POST = "24439295_gab"
#: Words that ekphrasis keeps unchanged, one token each.
WORDS = ("they", "are", "very", "rude")


def _post(tokens=WORDS, rationales=(), labels=("offensive", "offensive", "normal")):
    return Post(
        post_id="p1",
        tokens=tuple(tokens),
        labels=tuple(labels),
        targets=((), (), ()),
        rationales=tuple(tuple(r) for r in rationales),
    )


class _WordIdTokenizer:
    """Stand-in for a BERT tokenizer: one id per whitespace-separated word."""

    cls_token_id = 101
    sep_token_id = 102

    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return [self.vocab.setdefault(w, 1000 + len(self.vocab)) for w in text.split()]


def test_the_ekphrasis_requirement_looks_for_its_statistics_and_makes_no_folder(tmp_path, monkeypatch):
    from _data_requirements import ekphrasis_statistics, missing_data

    home = tmp_path / "home"
    for variable in ("HOME", "USERPROFILE"):  # Path.home() on POSIX and on Windows
        monkeypatch.setenv(variable, str(home))
    stats = home / ".ekphrasis" / "stats"
    assert ekphrasis_statistics() == stats
    assert missing_data(["ekphrasis"]) == [f"ekphrasis: word statistics in {stats} missing (run `hx data`, which "
                                           "downloads them: 165 MB)"]
    assert not home.exists()  # unlike ekphrasis's own get_stats_dir, the check makes no folder
    stats.mkdir(parents=True)
    (stats / ".hidden").write_bytes(b"")  # ekphrasis downloads unless an entry whose name has no leading dot is there
    assert len(missing_data(["ekphrasis"])) == 1
    (stats / "twitter").mkdir()
    assert missing_data(["ekphrasis"]) == []


def test_segments_basic():
    assert segments(["a", "b", "c", "d", "e"], [0, 1, 1, 0, 1]) == \
        [(["a"], 0), (["b", "c"], 1), (["d"], 0), (["e"], 1)]
    assert segments(["a", "b"], [-1, -1]) == [(["a", "b"], 0)]


def test_segments_edge_cases():
    assert segments(["a", "b", "c"], [1, 1, 0]) == [(["a", "b"], 1), (["c"], 0)]
    assert segments(["a", "b", "c"], [0, 0, 0]) == [(["a", "b", "c"], 0)]
    assert segments(["a", "b", "c"], [1, 1, 1]) == [(["a", "b", "c"], 1)]
    assert segments(["a"], []) == []


@pytest.mark.parametrize(
    "vector, fitted",
    [([0, 1, 1, 0, 1], (0, 1, 1, 0)),  # longer than the tokens -> cut
     ([1, 1], (1, 1, 0, 0))],  # shorter -> zero-padded
)
@pytest.mark.usefixtures("stub_ekphrasis")
def test_mask_length_policy(vector, fitted):
    aligned, adjusted = align_post(_post(rationales=[vector, [0, 0, 1, 1]]), "word")
    assert adjusted is True
    assert aligned.tokens == WORDS
    assert aligned.masks == (fitted, (0, 0, 1, 1), (0, 0, 0, 0))


@pytest.mark.usefixtures("stub_ekphrasis")
def test_matching_lengths_are_not_flagged():
    aligned, adjusted = align_post(_post(rationales=[[0, 1, 1, 0], [0, 0, 1, 1]]), "word")
    assert adjusted is False
    assert aligned.masks == ((0, 1, 1, 0), (0, 0, 1, 1), (0, 0, 0, 0))


@pytest.mark.usefixtures("stub_ekphrasis")
def test_align_post_pads_a_copy_and_fills_fields():
    rationales = [[0, 1, 1, 0], [0, 0, 1, 1]]
    post = Post(
        post_id="p1",
        tokens=WORDS,
        labels=("offensive", "hatespeech", "offensive"),
        targets=((), (), ()),
        rationales=rationales,  # lists on purpose: the original appends to this very list
    )
    aligned, _ = align_post(post, "word")
    assert rationales == [[0, 1, 1, 0], [0, 0, 1, 1]]
    assert aligned.n_rationales == 2
    assert len(aligned.masks) == 3 and aligned.masks[2] == (0, 0, 0, 0)
    assert (aligned.post_id, aligned.split, aligned.label3, aligned.label2) == \
        ("p1", "", "offensive", "toxic")


@pytest.mark.ekphrasis
def test_masks_follow_the_first_vector_tokens():
    # ekphrasis merges "10:30 pm" into one <time> token only when both words share a
    # segment, so the second vector's own token sequence is one token longer.
    post = _post(("meet", "at", "10:30", "pm"), [[0, 0, 0, 0], [0, 0, 0, 1]])
    aligned, adjusted = align_post(post, "word")
    assert aligned.tokens == ("meet", "at", "<time>")
    assert aligned.masks == ((0, 0, 0), (0, 0, 0), (0, 0, 0))
    assert adjusted is True


@pytest.mark.usefixtures("stub_ekphrasis")
def test_bert_mode_wraps_and_cuts_like_the_original():
    tok = _WordIdTokenizer()
    post = _post(("they", "are", "<user>", "rude"), [[0, 0, 1, 1], [0, 1, 0, 0]])
    aligned, adjusted = align_post(post, "bert", tok)
    ids = tuple(tok.vocab[w] for w in ("they", "are", "user", "rude"))  # "<", ">" -> spaces
    assert aligned.tokens == (101, *ids, 102)
    assert aligned.masks == ((0, 0, 0, 1, 1, 0), (0, 0, 1, 0, 0, 0), (0,) * 6)
    assert adjusted is False

    long_post = _post(("word",) * 200, [[1] * 200])
    aligned, _ = align_post(long_post, "bert", tok, max_length=128)
    # cut at max_length - 2 ids *including* [CLS], then [SEP] is appended
    assert len(aligned.tokens) == 127 and aligned.tokens[-1] == 102
    assert aligned.masks[0] == (0,) + (1,) * 125 + (0,)


def test_align_post_rejects_bad_arguments():
    with pytest.raises(ValueError):
        align_post(_post(), "chars")
    with pytest.raises(ValueError):
        align_post(_post(), "bert")  # no tokenizer


@pytest.mark.usefixtures("stub_ekphrasis")
def test_encode_words_tokenizes_a_post_without_rationales_as_align_post_does():
    tok = _WordIdTokenizer()
    tagged = ("SO", "glad", "&", "happy", ":)", "#SunnyDay", "@friend", "http://example.com", "!!!")
    for words in (WORDS, tagged, ("word",) * 200):
        for mode, tokenizer in (("word", None), ("bert", tok)):
            assert encode_words(words, mode, tokenizer) == list(align_post(_post(words), mode, tokenizer)[0].tokens)
    assert len(encode_words(("word",) * 200, "bert", tok)) == 127  # cut as align_post cuts
    assert encode_words((), "word") == [] and encode_words((), "bert", tok) == [101, 102]  # no "dummy" here
    with pytest.raises(ValueError):
        encode_words(WORDS, "chars")
    with pytest.raises(ValueError):
        encode_words(WORDS, "bert")  # no tokenizer


@pytest.mark.usefixtures("stub_ekphrasis")
def test_write_cache_and_read_cache_roundtrip(tmp_path):
    first, _ = align_post(_post(rationales=[[0, 1, 1, 0], [0, 0, 1, 1]]), "word")
    posts = [replace(first, split="train"), replace(first, post_id="p2", split="test", n_rationales=0)]
    path = tmp_path / "cache.jsonl.gz"
    cache_sha256 = write_cache(path, posts)
    content = gzip.decompress(path.read_bytes())
    assert cache_sha256 == hashlib.sha256(content).hexdigest()  # of the uncompressed JSON lines
    assert path.read_bytes() == gzip.compress(content, mtime=0)  # the same content always gives the same bytes
    assert len(content.splitlines()) == 2
    assert read_cache(path) == {"p1": posts[0], "p2": posts[1]}


def _write_fixture_data(root):
    def record(labels, rationales):
        annotators = [{"label": lab, "annotator_id": i, "target": ["None"]}
                      for i, lab in enumerate(labels)]
        return {"annotators": annotators, "rationales": rationales, "post_tokens": list(WORDS)}

    data = {
        "n1": record(["normal", "normal", "offensive"], []),
        "o1": record(["offensive", "offensive", "normal"], [[0, 1, 1, 0, 1], [0, 0, 1, 1]]),
        "u1": record(["normal", "hatespeech", "offensive"], [[0, 1, 1, 0], [0, 0, 1, 1]]),
    }
    divisions = {"train": ["n1"], "val": [], "test": ["o1"]}
    folder = root / "hatexplain"
    folder.mkdir(parents=True)
    (folder / "dataset.json").write_text(json.dumps(data), encoding="utf8")
    (folder / "post_id_divisions.json").write_text(json.dumps(divisions), encoding="utf8")
    return folder


@pytest.mark.usefixtures("stub_ekphrasis")
def test_a_bert_cache_names_the_tokenizer_and_the_revision_it_was_cut_with(tmp_path, monkeypatch):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    _write_fixture_data(tmp_path)
    monkeypatch.setattr(preprocess, "load_bert_tokenizer", _WordIdTokenizer)
    report = build_cache("bert")
    assert (report["tokenizer"], report["tokenizer_revision"], report["max_length"]) == (
        preprocess.BERT_NAME, preprocess.BERT_REVISION, 128)
    word = build_cache("word")
    assert "tokenizer" not in word and "tokenizer_revision" not in word


def test_the_tokenizer_is_loaded_at_the_revision_that_bert_is_pinned_to(monkeypatch):
    from transformers import BertTokenizer

    from hxrepro.models import factory

    loads = []
    monkeypatch.setattr(BertTokenizer, "from_pretrained",
                        staticmethod(lambda name, **kwargs: loads.append((name, kwargs)) or "loaded"))
    assert preprocess.load_bert_tokenizer() == preprocess.load_bert_tokenizer("some/other-bert") == "loaded"
    # the snapshot of data/hf_cache, the model's (factory.build_model): the caches' ids are those of its vocabulary
    assert preprocess.BERT_REVISION == factory.BERT_REVISION == "86b5e0934494bd15c9632b12f734a8a67f723594"
    assert loads == [("google-bert/bert-base-uncased", {"revision": preprocess.BERT_REVISION, "do_lower_case": False}),
                     ("some/other-bert", {"do_lower_case": False})]  # another name, at its default revision


def test_training_refuses_a_bert_cache_cut_at_another_revision_of_the_tokenizer():
    from hxrepro import train
    from hxrepro.config import load_config

    cfg = load_config(paths.REPO_ROOT / "configs" / "bert_hatexplain.yaml")
    train._check_cache_tokenizer({"tokenizer": preprocess.BERT_NAME}, cfg)  # a report written before the pin
    train._check_cache_tokenizer({"tokenizer": preprocess.BERT_NAME, "tokenizer_revision": preprocess.BERT_REVISION},
                                 cfg)
    with pytest.raises(ValueError, match=f"revision {'0' * 40}.*revision {preprocess.BERT_REVISION}"):
        train._check_cache_tokenizer({"tokenizer": preprocess.BERT_NAME, "tokenizer_revision": "0" * 40}, cfg)


@pytest.mark.usefixtures("stub_ekphrasis")
def test_a_build_other_than_the_registered_cache_is_reported(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    _write_fixture_data(tmp_path)
    with caplog.at_level(logging.WARNING, logger="hxrepro.data.align"):
        report = build_cache("word")  # made-up posts: not the registered cache
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert all(text in caplog.text for text in ("aligned_word", report["cache_sha256"], align.CACHE_SHA256["word"]))
    caplog.clear()
    monkeypatch.setitem(align.CACHE_SHA256, "word", report["cache_sha256"])
    with caplog.at_level(logging.WARNING, logger="hxrepro.data.align"):
        assert build_cache("word") == report
    assert caplog.records == []


@pytest.mark.usefixtures("stub_ekphrasis")
def test_build_and_load_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    folder = _write_fixture_data(tmp_path)
    report = build_cache("word")
    assert report["n_posts"] == 2  # the undecided post is skipped
    assert report["n_by_split"] == {"train": 1, "test": 1}
    assert report["n_mask_adjusted"] == 1 and report["adjusted_post_ids"] == ["o1"]
    for name in ("dataset.json", "post_id_divisions.json"):
        want = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        assert report["data_sha256"][name] == want
    report_file = tmp_path / "cache" / "aligned_word.report.json"
    assert json.loads(report_file.read_text(encoding="utf8")) == report

    loaded = load_cache("word")
    assert list(loaded) == ["n1", "o1"]
    posts = load_posts()
    for pid, split in (("n1", "train"), ("o1", "test")):
        assert loaded[pid] == replace(align_post(posts[pid], "word")[0], split=split)


def test_load_cache_requires_a_built_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        load_cache("word")


def _sample_ids(divisions, k=300):
    """``k`` decided posts drawn with seed 0, plus the known length-mismatch post."""
    ids = random.Random(0).sample(sorted(i for split in divisions.values() for i in split), k)
    return ids if LENGTH_MISMATCH_POST in ids else ids + [LENGTH_MISMATCH_POST]


def _original_row(post):
    # Fresh lists on every call: returnMask appends zero vectors to row["rationales"].
    return {"text": list(post.tokens), "rationales": [list(r) for r in post.rationales]}


@pytest.mark.data("word_cache", "bert_cache")
def test_the_hatexplain_caches_are_the_registered_ones():
    # pinned before any run: every run of results/ was trained on these caches (docs/reproduction_log.md)
    assert align.CACHE_SHA256 == {"word": "db5a186cad28454d158526d88ad2acbce9399d5485ba03a5a02b7fc2f9d559e8",
                                  "bert": "7557571df45d4fb05245d5c52142c61166b8647db27274c2aa9000b3b9fc8109"}
    for mode in align.MODES:
        report = json.loads((paths.cache_dir() / f"aligned_{mode}.report.json").read_text(encoding="utf8"))
        content = gzip.decompress((paths.cache_dir() / f"aligned_{mode}.jsonl.gz").read_bytes())
        assert (report["cache_sha256"], hashlib.sha256(content).hexdigest(), report["data_sha256"]) == (
            align.CACHE_SHA256[mode], align.CACHE_SHA256[mode], SHA256), mode


@pytest.mark.data
@pytest.mark.ekphrasis
def test_word_mode_matches_original(posts, divisions):
    from _original.span_matcher import returnMask

    params = {"include_special": False, "bert_tokens": False, "max_length": 128}
    bad = []
    for pid in _sample_ids(divisions):
        aligned, _ = align_post(posts[pid], "word")
        tokens, masks = returnMask(_original_row(posts[pid]), params, None)
        if aligned.tokens != tuple(tokens) or aligned.masks != tuple(map(tuple, masks)):
            bad.append(pid)
    assert not bad, f"{len(bad)} posts differ from returnMask, first ids: {bad[:10]}"


@pytest.mark.data
@pytest.mark.ekphrasis
@pytest.mark.slow
def test_bert_mode_matches_original(posts, divisions):
    from _original.span_matcher import returnMask
    from hxrepro.data.preprocess import load_bert_tokenizer

    tokenizer = load_bert_tokenizer()
    params = {"include_special": False, "bert_tokens": True, "max_length": 128}
    bad_shape, bad = [], []
    for pid in _sample_ids(divisions):
        aligned, _ = align_post(posts[pid], "bert", tokenizer)
        ids = aligned.tokens
        if not (ids[0] == 101 and ids[-1] == 102 and len(ids) <= 127):
            bad_shape.append(pid)
        tokens, masks = returnMask(_original_row(posts[pid]), params, tokenizer)
        if ids != tuple(tokens) or aligned.masks != tuple(map(tuple, masks)):
            bad.append(pid)
    assert not bad_shape, f"[CLS]/[SEP]/length wrong for {len(bad_shape)} posts: {bad_shape[:10]}"
    assert not bad, f"{len(bad)} posts differ from returnMask, first ids: {bad[:10]}"


@pytest.mark.data
@pytest.mark.ekphrasis
def test_cache_report(tmp_path):
    report = build_cache("word", out=tmp_path)
    assert report["n_posts"] == 19229
    assert report["n_mask_adjusted"] < 192  # < 1% of the posts
    assert len(report["adjusted_post_ids"]) == report["n_mask_adjusted"]
    assert report["adjusted_post_ids"] == [LENGTH_MISMATCH_POST]
    assert report["n_by_split"] == {"train": 15383, "val": 1922, "test": 1924}
    assert report["data_sha256"] == SHA256
    assert (tmp_path / "aligned_word.jsonl.gz").is_file()
    saved = json.loads((tmp_path / "aligned_word.report.json").read_text(encoding="utf8"))
    assert saved == report
