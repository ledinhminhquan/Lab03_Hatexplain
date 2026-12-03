"""Davidson et al. (2017) "Automated Hate Speech Detection and the Problem of Offensive Language", prepared as
HateXplain's posts are.

``load_rows`` reads the released ``labeled_data.csv`` (pinned by ``SHA256``; nothing downloads it: get it from
``URL``) into ``DavidsonRow``s. A tweet's post id is ``davidson_<index>``, with the CSV's own row index (its unnamed
first column: 0-25296 with gaps, as released); its majority ``class`` becomes HateXplain's labels (``LABEL3``,
``LABEL2``). ``normalize`` tokenizes a tweet on HateXplain's path, ``split_rows`` splits the tweets 80/10/10 per
label with equal token sequences kept together, ``hatexplain_overlap`` finds the tweets that repeat a HateXplain
post, and ``build_cache`` writes the split and an aligned cache per token mode in HateXplain's format. Davidson has
no rationales: every mask is zero.
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path, PurePath
from typing import Literal, Mapping, Sequence

from hxrepro import paths
from hxrepro.data import align, preprocess
from hxrepro.data.align import MAX_LENGTH, AlignedPost

SHA256 = "fcb8bc7c68120ae4af04a5b9acd58585513ede11e1548ebf36a5c2040b6f6281"
URL = ("https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/"
       "cb50f7e9eb855a99abc51423bf40df0e26d6fe30/data/labeled_data.csv")
#: The CSV's ``class`` (the majority of the annotators' votes) as HateXplain's three labels.
LABEL3 = {0: "hatespeech", 1: "offensive", 2: "normal"}
#: The two-class label of each three-class one, as ``dataset.majority_label`` maps HateXplain's.
LABEL2 = {"hatespeech": "toxic", "offensive": "toxic", "normal": "non-toxic"}
SPLITS = ("train", "val", "test")
#: The seed of the split, fixed before any model saw the data.
SPLIT_SEED = 2026
#: The registered split and caches, as ``build_cache`` reports them: the SHA-256 of ``divisions.json`` and the
#: ``cache_sha256`` of each token mode. They change only together with a deliberate change of the normalisation or of
#: the split, in the same commit.
DIVISIONS_SHA256 = "8b41adab3198c948d3f43655dcd4e317f61d4c57a438c8701ba51838d4ccb6d0"
CACHE_SHA256 = {"word": "cb33ee96315a11f0de459f2bacce3949f9b3b19352d1894dc7205e234214c449",
                "bert": "a9b6fa2d6f2c0f4016ae3df2a6244c11c68e656dbf76f4db612b9194d564d92d"}
#: What stands for a tweet that preprocessing leaves empty, as the original's ``returnMask`` does for an empty post.
EMPTY_TWEET = "dummy"


@dataclass(frozen=True)
class DavidsonRow:
    """One tweet of the CSV. ``text`` is the raw tweet: it stays out of ``repr``, so that no log or assertion
    message prints it."""

    post_id: str
    label3: str
    label2: str
    n_annotators: int
    text: str = field(repr=False)


def _folder() -> Path:
    return paths.data_dir() / "davidson"


def load_rows(path: Path | None = None) -> list[DavidsonRow]:
    """The tweets of ``path`` (default ``data/davidson/labeled_data.csv``), in file order.

    Raises ``FileNotFoundError`` naming ``URL`` when the file is absent and ``ValueError`` when its SHA-256 is not
    ``SHA256``.
    """
    path = Path(path) if path is not None else _folder() / "labeled_data.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; no command downloads it: save {URL} there "
                                f"(SHA-256 {SHA256})")
    raw = path.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != SHA256:
        raise ValueError(f"{path}: SHA-256 {got}, not the pinned {SHA256} of {URL}")
    records = csv.reader(io.StringIO(raw.decode("utf8"), newline=""))
    next(records)  # the header: "", count, hate_speech, offensive_language, neither, class, tweet
    rows = []
    for index, count, _hate, _offensive, _neither, cls, text in records:
        label3 = LABEL3[int(cls)]
        rows.append(DavidsonRow(f"davidson_{int(index)}", label3, LABEL2[label3], int(count), text))
    return rows


def _tokens(text: str, mode: Literal["word", "bert"], tokenizer=None) -> tuple[list, bool]:
    """A tweet's tokens in ``mode``, and whether preprocessing left none: then they are those of ``EMPTY_TWEET``.

    The tweet becomes HateXplain-style ``post_tokens``: ``html.unescape``, then a whitespace split. ekphrasis
    0.5.4 ignores ``fix_html`` and unescapes only in its tokenizer, after its number normalizer has broken numeric
    entities such as ``&#8217;`` into "&", "#", "<number>", ";". The words go through ``align.encode_words``,
    the path of a HateXplain post without rationales. Nothing is left when there is no token (mode ``word``) or
    no id but [CLS] and [SEP] (mode ``bert``).
    """
    tokens = align.encode_words(html.unescape(text).split(), mode, tokenizer, MAX_LENGTH)
    if len(tokens) > (2 if mode == "bert" else 0):  # [CLS] and [SEP] alone hold nothing of the tweet
        return tokens, False
    return align.encode_words([EMPTY_TWEET], mode, tokenizer, MAX_LENGTH), True


def normalize(text: str) -> list[str]:
    """The word tokens of a tweet, as HateXplain's posts are tokenized; ``["dummy"]`` when none is left.

    ``html.unescape``, a whitespace split, then the ekphrasis preprocessing of HateXplain (``@user`` becomes
    ``<user>``, a URL ``<url>``, ...), through ``align.encode_words`` in mode ``word``.
    """
    return _tokens(text, "word")[0]


def _word_tokens(rows: Sequence[DavidsonRow]) -> dict[str, tuple[str, ...]]:
    return {row.post_id: tuple(normalize(row.text)) for row in rows}


def _groups(rows: Sequence[DavidsonRow], tokens_of: Mapping[str, tuple[str, ...]]) -> list[list[DavidsonRow]]:
    """``rows`` grouped by their word tokens, groups and their rows in the order of ``rows``."""
    groups: dict[tuple[str, ...], list[DavidsonRow]] = {}
    for row in rows:
        groups.setdefault(tokens_of[row.post_id], []).append(row)
    return list(groups.values())


def split_rows(rows: Sequence[DavidsonRow], seed: int = SPLIT_SEED) -> dict[str, list[str]]:
    """The post ids of ``rows`` split 80/10/10 into ``train``, ``val`` and ``test``, stratified by ``label3``.

    Tweets with the same ``normalize`` tokens form a group, which goes to one split whole, so that no tweet is
    repeated across splits. A group counts for its most frequent label (on a tie, the first seen). Per label, in
    ``LABEL3`` order, ``random.Random(seed)`` shuffles the groups, which are then cut after 80% and 90% of the
    label's tweets (rounded down); a group that a cut runs through goes to the split it starts in. Each split
    lists its ids in the order of ``rows``.
    """
    return _split(rows, _word_tokens(rows), seed)


def _split(rows: Sequence[DavidsonRow], tokens_of: Mapping[str, tuple[str, ...]], seed: int) -> dict[str, list[str]]:
    by_label: dict[str, list[list[DavidsonRow]]] = {label: [] for label in LABEL3.values()}
    for group in _groups(rows, tokens_of):
        by_label[Counter(row.label3 for row in group).most_common(1)[0][0]].append(group)
    rng = random.Random(seed)
    split_of: dict[str, str] = {}
    for groups in by_label.values():
        rng.shuffle(groups)
        n = sum(len(group) for group in groups)
        train_end, val_end = n * 8 // 10, n * 9 // 10
        start = 0
        for group in groups:
            split = "train" if start < train_end else "val" if start < val_end else "test"
            split_of.update((row.post_id, split) for row in group)
            start += len(group)
    return {split: [row.post_id for row in rows if split_of[row.post_id] == split] for split in SPLITS}


def hatexplain_overlap(rows: Sequence[DavidsonRow]) -> set[str]:
    """The post ids of the ``rows`` whose ``normalize`` tokens are those of a post of the HateXplain word cache
    (``align.load_cache("word")``, built by ``hx data``)."""
    return _overlap(_word_tokens(rows))


def _overlap(tokens_of: Mapping[str, tuple[str, ...]]) -> set[str]:
    hatexplain = {post.tokens for post in align.load_cache("word").values()}
    return {pid for pid, tokens in tokens_of.items() if tokens in hatexplain}


def cache_path(mode: Literal["word", "bert"]) -> Path:
    """Where ``build_cache`` writes the cache of ``mode``: ``paths.cache_dir()/davidson_{mode}.jsonl.gz``."""
    align._check_mode(mode)
    return paths.cache_dir() / f"davidson_{mode}.jsonl.gz"


def _report_path(mode: str) -> Path:
    return cache_path(mode).with_name(f"davidson_{mode}.report.json")


def build_command(cache_dir: PurePath | None = None) -> str:
    """The command that every message asking for the Davidson caches names, the safe rebuild:
    ``hx data --cache-from <cache_dir> --davidson``, with ``cache_dir`` the cache folder of the data directory
    (default ``paths.cache_dir()``). ``--cache-from`` installs the HateXplain caches already there again, their
    hashes checked, instead of building them anew (which could change them under the runs trained on them); then
    ``--davidson`` builds Davidson's split and caches from the pinned CSV, in place of any Davidson file there (one
    that is not the registered one included).

    The path is in double quotes when it holds a character outside ``[A-Za-z0-9_./:-]`` (a space, a backslash, a
    letter with an accent, ...), and stands bare otherwise. The printed line then pastes as it is into PowerShell and
    bash, unless the path holds ``$``, a backtick, ``!``, a double quote, straight or typographic (U+201C, U+201D and
    U+201E: PowerShell treats them as double quotes), or two backslashes in a row (a UNC path), which a shell reads
    otherwise even within double quotes: such a path, rare on the team's machines, must be quoted by hand."""
    folder = str(paths.cache_dir() if cache_dir is None else cache_dir)
    if not re.fullmatch(r"[A-Za-z0-9_./:-]+", folder):
        folder = f'"{folder}"'
    return f"hx data --cache-from {folder} --davidson"


def build_cache(mode: Literal["word", "bert"]) -> dict:
    """Write the split of the tweets, their aligned cache in ``mode`` and its report; return the report.

    - ``data/davidson/divisions.json``: ``split_rows`` (seed ``SPLIT_SEED``) less the tweets of test that
      ``hatexplain_overlap`` finds, which are left out of every split (shaped like HateXplain's
      ``post_id_divisions.json``; both modes write the same file);
    - ``cache_path(mode)``: an ``AlignedPost`` per tweet, in file order, with its split ("" for a tweet left
      out), the 3 all-zero masks and ``n_rationales`` 0 of a post without rationales; tokens from ``normalize``
      (mode ``word``) or WordPiece ids cut at ``MAX_LENGTH`` as HateXplain's (mode ``bert``);
    - ``davidson_{mode}.report.json`` beside it: the tweet count, per split (``""``: left out) and per split and
      label; ``n_duplicate_groups`` and ``n_duplicate_tweets``, the groups of 2 or more tweets with equal word
      tokens and the tweets in them; ``n_overlap_with_hatexplain`` (all splits) and
      ``n_overlap_removed_from_test``; ``n_empty_after_preprocessing``, the tweets ``EMPTY_TWEET`` stands for in
      ``mode``; the split seed; the SHA-256 of the CSV (``source_sha256``), of ``divisions.json`` and of the
      cache's content (``cache_sha256``); the versions the content depends on and, in mode ``bert``, the
      tokenizer, its revision and ``max_length``.

    Needs the HateXplain word cache; every file goes through a temporary file renamed when complete.
    """
    out = cache_path(mode)
    rows = load_rows()
    word = {row.post_id: _tokens(row.text, "word") for row in rows}
    tokens_of = {pid: tuple(tokens) for pid, (tokens, _) in word.items()}
    divisions = _split(rows, tokens_of, SPLIT_SEED)
    overlap = _overlap(tokens_of)
    left_out = [pid for pid in divisions["test"] if pid in overlap]
    divisions["test"] = [pid for pid in divisions["test"] if pid not in overlap]
    if mode == "word":
        encoded = word
    else:
        tokenizer = preprocess.load_bert_tokenizer()
        encoded = {row.post_id: _tokens(row.text, "bert", tokenizer) for row in rows}

    split_of = {pid: split for split, ids in divisions.items() for pid in ids}
    posts = []
    for row in rows:
        tokens, _ = encoded[row.post_id]
        posts.append(AlignedPost(post_id=row.post_id, split=split_of.get(row.post_id, ""), label3=row.label3,
                                 label2=row.label2, tokens=tuple(tokens), masks=((0,) * len(tokens),) * 3,
                                 n_rationales=0))
    by_split = Counter(post.split for post in posts)
    by_split_label = Counter((post.split, post.label3) for post in posts)
    names = [*SPLITS, ""] if left_out else list(SPLITS)
    duplicates = [group for group in _groups(rows, tokens_of) if len(group) > 1]

    divisions_bytes = (json.dumps(divisions, indent=2) + "\n").encode("utf8")
    _folder().mkdir(parents=True, exist_ok=True)
    paths.write_atomic(_folder() / "divisions.json", divisions_bytes)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache_sha256 = align.write_cache(out, posts)
    report = {
        "mode": mode,
        "n_posts": len(posts),
        "n_by_split": {name: by_split[name] for name in names},
        "n_by_split_label": {name: {label: by_split_label[name, label] for label in LABEL3.values()}
                             for name in names},
        "n_duplicate_groups": len(duplicates),
        "n_duplicate_tweets": sum(len(group) for group in duplicates),
        "n_overlap_with_hatexplain": len(overlap),
        "n_overlap_removed_from_test": len(left_out),
        "n_empty_after_preprocessing": sum(empty for _, empty in encoded.values()),
        "split_seed": SPLIT_SEED,
        "source_sha256": SHA256,
        "divisions_sha256": hashlib.sha256(divisions_bytes).hexdigest(),
        "cache_file": out.name,
        "cache_sha256": cache_sha256,
        "versions": {"ekphrasis": version("ekphrasis")},
    }
    if mode == "bert":
        report["tokenizer"] = preprocess.BERT_NAME
        report["tokenizer_revision"] = preprocess.BERT_REVISION
        report["max_length"] = MAX_LENGTH
        report["versions"]["transformers"] = version("transformers")
    paths.write_atomic(_report_path(mode), (json.dumps(report, indent=2) + "\n").encode("utf8"))
    return report


def load_cache(mode: Literal["word", "bert"]) -> dict[str, AlignedPost]:
    """Read ``cache_path(mode)``, written by ``build_cache``: ``{post_id: AlignedPost}`` in file order. Without it,
    ``FileNotFoundError`` names ``build_command()``."""
    path = cache_path(mode)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `{build_command()}`")
    return align.read_cache(path)
