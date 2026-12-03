"""Token-level rationale masks, built the way the original ``returnMask`` builds them.

Each 0/1 rationale vector cuts the post into runs of equal value
(``segments``). Every run is preprocessed on its own and all of its tokens get
the run's value, so no character offsets are needed. Mode ``word`` keeps
ekphrasis words; mode ``bert`` keeps WordPiece ids wrapped in [CLS] ... [SEP],
cut like the original (at most ``max_length - 1`` ids). ``build_cache`` stores
all decided posts as ``aligned_{mode}.jsonl.gz`` next to a JSON report;
``install_cache`` installs such a pair built elsewhere, after checking it.

``encode_words`` tokenizes a post without rationales on that same path, and
``write_cache`` / ``read_cache`` write and read the cache format, so that
another dataset (``davidson``) is prepared exactly as HateXplain is.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Iterable, Literal, Sequence

from hxrepro import paths
from hxrepro.data import preprocess
from hxrepro.data.dataset import Post, load_divisions, load_posts, majority_label
from hxrepro.data.download import SHA256, _sha256_of

log = logging.getLogger(__name__)

MODES = ("word", "bert")
MAX_LENGTH = 128
#: The registered caches, on which every run was trained: the ``cache_sha256`` of each mode, as ``build_cache`` reports
#: it (docs/reproduction_log.md). A build that gives another one (other HateXplain files, another ekphrasis or another
#: tokenizer) is reported.
CACHE_SHA256 = {"word": "db5a186cad28454d158526d88ad2acbce9399d5485ba03a5a02b7fc2f9d559e8",
                "bert": "7557571df45d4fb05245d5c52142c61166b8647db27274c2aa9000b3b9fc8109"}


@dataclass(frozen=True)
class AlignedPost:
    """One decided post as model input.

    ``tokens`` are ekphrasis words (mode ``word``) or WordPiece ids including
    [CLS]/[SEP] (mode ``bert``). ``masks`` always holds 3 masks of
    ``len(tokens)``: like the original, missing rationale vectors are all-zero
    masks. ``n_rationales`` is the number of real rationale vectors (0, 2 or 3).
    """

    post_id: str
    split: str
    label3: str
    label2: str
    tokens: tuple
    masks: tuple[tuple[int, ...], ...]
    n_rationales: int


def segments(tokens: Sequence[str], mask: Sequence[int]) -> list[tuple[list[str], int]]:
    """Runs of ``tokens`` with equal rationale value, cut as ``returnMask`` cuts them.

    Port of ``Preprocess/spanMatcher.py`` L95-126: a mask whose first value is
    -1 counts as all zeros, and the mask, not ``tokens``, sets the extent (tokens
    past ``len(mask)`` fall in no run; ``align_post`` equalises lengths first).
    """
    if len(mask) and mask[0] == -1:
        mask = [0] * len(mask)
    starts: list[int] = []
    values: list[int] = []
    flag = 0
    for i, value in enumerate(mask):
        if i == 0 and value == 0:
            starts.append(0)
            values.append(0)
        if flag == 0 and value == 1:
            starts.append(i)
            values.append(1)
            flag = 1
        elif flag == 1 and value == 0:
            starts.append(i)
            values.append(0)
            flag = 0
    if not starts:
        return []
    starts.append(len(mask))  # the original's `if list_pos[-1] != len(mask)` always holds here
    return [(list(tokens[a:b]), v) for a, b, v in zip(starts, starts[1:], values)]


def align_post(
    post: Post,
    mode: Literal["word", "bert"],
    tokenizer=None,
    max_length: int = MAX_LENGTH,
) -> tuple[AlignedPost, bool]:
    """Tokens and 3 rationale masks of ``post``, as ``returnMask`` computes them.

    Returns ``(aligned, adjusted)``. Where the original misbehaves, this
    version stays safe and sets ``adjusted``:

    - a rationale vector whose length differs from the post's word count is cut
      or zero-padded to it first (cutting gives the original's result; for a
      shorter vector the original would drop the words it does not cover);
    - the tokens are those of the first vector's segmentation, as in the
      original; a mask whose own token sequence differs (ekphrasis merges e.g.
      "10:30 pm" into ``<time>`` only inside one segment) is cut or
      zero-padded to ``len(tokens)``, where the original keeps its length.

    The post itself is never modified (the original appends the padding vectors
    to the post's own rationale list). ``split`` is left empty for
    ``build_cache`` to fill in; ``max_length`` applies to mode ``bert`` only.
    """
    _check_encoding(mode, tokenizer)
    words = list(post.tokens) or ["dummy"]  # the original's guard for an empty post
    n = len(words)
    vectors = [list(v) for v in post.rationales]
    if len(vectors) > 3:
        raise ValueError(f"{post.post_id}: {len(vectors)} rationale vectors, at most 3 expected")
    vectors += [[0] * n for _ in range(3 - len(vectors))]
    adjusted = any(len(v) != n for v in vectors)
    encoded = [_encode(words, _fit(v, n), mode, tokenizer, max_length) for v in vectors]
    tokens = encoded[0][0]
    masks = []
    for own_tokens, values in encoded:
        if own_tokens != tokens:
            adjusted = True
            values = _fit(values, len(tokens))
        masks.append(tuple(values))
    aligned = AlignedPost(
        post_id=post.post_id,
        split="",
        label3=majority_label(post.labels, 3),
        label2=majority_label(post.labels, 2),
        tokens=tuple(tokens),
        masks=tuple(masks),
        n_rationales=len(post.rationales),
    )
    return aligned, adjusted


def encode_words(
    words: Sequence[str],
    mode: Literal["word", "bert"],
    tokenizer=None,
    max_length: int = MAX_LENGTH,
) -> list:
    """Tokens of a post without rationales whose words are ``words``, as ``align_post`` encodes such a post.

    All rationale vectors of such a post are zero, so ``words`` form one segment: ekphrasis words (mode
    ``word``) or WordPiece ids in [CLS] ... [SEP], cut at ``max_length`` (mode ``bert``). Unlike
    ``align_post``, empty ``words`` are not replaced by ``"dummy"``: they give no tokens, or [CLS] and [SEP].
    """
    _check_encoding(mode, tokenizer)
    return _encode(list(words), [0] * len(words), mode, tokenizer, max_length)[0]


def _fit(values: Sequence[int], n: int) -> list[int]:
    """``values`` cut or zero-padded to length ``n``."""
    return list(values[:n]) + [0] * (n - len(values))


def _encode(words: list[str], vector: list[int], mode: str, tokenizer, max_length: int):
    """Tokens and their mask values for one rationale vector (``returnMask`` L95-151)."""
    tokens: list = []
    values: list[int] = []
    for part, value in segments(words, vector):
        text = " ".join(part)
        if mode == "word":
            piece = preprocess.word_tokens(text)
        else:
            piece = preprocess.bert_ids(text, tokenizer)
        tokens += piece
        values += [value] * len(piece)
    if mode == "bert":
        # As in the original, the cut at max_length - 2 counts [CLS]; [SEP] comes after it.
        tokens = ([tokenizer.cls_token_id] + tokens)[: max_length - 2] + [tokenizer.sep_token_id]
        values = ([0] + values)[: max_length - 2] + [0]
    return tokens, values


def build_cache(mode: Literal["word", "bert"], out: Path | None = None) -> dict:
    """Align every decided post and write ``aligned_{mode}.jsonl.gz`` plus a report.

    Posts whose majority label is ``undecided`` are skipped, as in the original.
    Both files go to ``out`` (default ``paths.cache_dir()``), each through a
    temporary file that is renamed when complete. The report, also returned,
    holds the post counts, the ``post_id``s whose masks ``align_post`` had to
    adjust, the SHA-256 of the input data files and of the cache content
    (uncompressed JSON lines), and the versions the content depends on; in
    mode ``bert`` also the tokenizer, its revision and ``max_length``. A cache
    whose content is not the registered one (``CACHE_SHA256``) is logged as a
    warning: runs trained on it are not those of ``results/``.
    """
    _check_mode(mode)
    out = Path(out) if out is not None else paths.cache_dir()
    dataset_path = paths.data_dir() / "hatexplain" / "dataset.json"
    divisions_path = dataset_path.with_name("post_id_divisions.json")
    posts = load_posts(dataset_path)
    split_of = {pid: split for split, ids in load_divisions(divisions_path).items() for pid in ids}
    tokenizer = preprocess.load_bert_tokenizer() if mode == "bert" else None

    aligned_posts: list[AlignedPost] = []
    splits: Counter = Counter()
    adjusted_ids: list[str] = []
    for pid, post in posts.items():
        if majority_label(post.labels, 3) == "undecided":
            continue
        aligned, adjusted = align_post(post, mode, tokenizer, MAX_LENGTH)
        aligned = replace(aligned, split=split_of.get(pid, ""))  # "" = in no official split
        aligned_posts.append(aligned)
        splits[aligned.split] += 1
        if adjusted:
            adjusted_ids.append(pid)

    out.mkdir(parents=True, exist_ok=True)
    cache_file = f"aligned_{mode}.jsonl.gz"
    cache_sha256 = write_cache(out / cache_file, aligned_posts)
    if cache_sha256 != CACHE_SHA256[mode]:
        log.warning("aligned_%s: the cache_sha256 of this build, %s, is not the registered %s on which every run was "
                    "trained (align.CACHE_SHA256): other HateXplain files, ekphrasis or tokenizer cut other tokens",
                    mode, cache_sha256, CACHE_SHA256[mode])
    report = {
        "mode": mode,
        "n_posts": len(aligned_posts),
        "n_by_split": dict(splits),
        "n_mask_adjusted": len(adjusted_ids),
        "adjusted_post_ids": adjusted_ids,
        "data_sha256": {p.name: _sha256_of(p) for p in (dataset_path, divisions_path)},
        "cache_file": cache_file,
        "cache_sha256": cache_sha256,
        "versions": {"ekphrasis": version("ekphrasis")},
    }
    if mode == "bert":
        report["tokenizer"] = preprocess.BERT_NAME
        report["tokenizer_revision"] = preprocess.BERT_REVISION
        report["max_length"] = MAX_LENGTH
        report["versions"]["transformers"] = version("transformers")
    paths.write_atomic(out / f"aligned_{mode}.report.json",
                       (json.dumps(report, indent=2) + "\n").encode("utf8"))
    return report


def write_cache(path: Path, posts: Iterable[AlignedPost]) -> str:
    """Write ``posts`` to ``path`` in the cache format and return the report's ``cache_sha256``.

    The format: one JSON object per post (``asdict``, compact), each on its own line, gzip-compressed by
    ``_compress``; the file goes through a temporary file renamed when complete. ``cache_sha256`` is the
    SHA-256 of the content (the uncompressed JSON lines).
    """
    content = "".join(json.dumps(asdict(post), separators=(",", ":")) + "\n" for post in posts).encode("utf8")
    paths.write_atomic(Path(path), _compress(content))
    return hashlib.sha256(content).hexdigest()


def read_cache(path: Path) -> dict[str, AlignedPost]:
    """``{post_id: AlignedPost}`` of a cache file that ``write_cache`` wrote, in file order."""
    out: dict[str, AlignedPost] = {}
    with gzip.open(path, "rt", encoding="utf8") as fh:
        for line in fh:
            rec = json.loads(line)
            rec["tokens"] = tuple(rec["tokens"])
            rec["masks"] = tuple(tuple(m) for m in rec["masks"])
            out[rec["post_id"]] = AlignedPost(**rec)
    return out


def _compress(content: bytes) -> bytes:
    """The cache file of ``content``: gzip with ``mtime=0``, so the same content always gives the same bytes."""
    return gzip.compress(content, mtime=0)


def install_cache(source: Path, mode: Literal["word", "bert"], dest: Path | None = None) -> dict:
    """Copy ``aligned_{mode}.jsonl.gz`` and its report from ``source`` into ``dest`` (default ``paths.cache_dir()``)
    in place of ``build_cache``, e.g. the cache the Kaggle bundle ships.

    ``source`` may hold the cache decompressed instead, as ``aligned_{mode}.jsonl`` (Kaggle may unpack the .gz of a
    Dataset); it is then installed compressed as ``build_cache`` compresses it (``_compress``). Raises
    ``ValueError``, installing nothing, unless the report is the one of ``mode``, the SHA-256 of the cache's content
    (the uncompressed JSON lines) is the report's ``cache_sha256`` and the report's ``data_sha256`` names the pinned
    HateXplain files (``download.SHA256``); ``FileNotFoundError`` when ``source`` holds neither form of the cache.
    Returns the report.
    """
    _check_mode(mode)
    source = Path(source)
    dest = Path(dest) if dest is not None else paths.cache_dir()
    cache_file, report_file = f"aligned_{mode}.jsonl.gz", f"aligned_{mode}.report.json"
    plain_file = f"aligned_{mode}.jsonl"
    report_bytes = (source / report_file).read_bytes()
    if (source / cache_file).is_file():
        shipped = source / cache_file
        cache = shipped.read_bytes()
        content = gzip.decompress(cache)
    elif (source / plain_file).is_file():
        shipped = source / plain_file
        content = shipped.read_bytes()
        cache = _compress(content)
    else:
        raise FileNotFoundError(f"{source} holds {report_file} but neither {cache_file} nor {plain_file}")
    report = json.loads(report_bytes)
    if report.get("mode") != mode:
        raise ValueError(f"{source / report_file} describes aligned_{report.get('mode')}, not aligned_{mode}")
    content_sha256 = hashlib.sha256(content).hexdigest()
    if content_sha256 != report.get("cache_sha256"):
        raise ValueError(f"{shipped}: the content's SHA-256 {content_sha256} is not the cache_sha256 "
                         f"{report.get('cache_sha256')} of its report")
    if report.get("data_sha256") != SHA256:
        raise ValueError(f"{source / report_file}: the cache was built from other HateXplain files than the pinned "
                         f"ones ({report.get('data_sha256')})")
    dest.mkdir(parents=True, exist_ok=True)
    paths.write_atomic(dest / cache_file, cache)
    paths.write_atomic(dest / report_file, report_bytes)
    return report


def load_cache(mode: Literal["word", "bert"]) -> dict[str, AlignedPost]:
    """Read ``paths.cache_dir()/aligned_{mode}.jsonl.gz`` written by ``build_cache``."""
    _check_mode(mode)
    path = paths.cache_dir() / f"aligned_{mode}.jsonl.gz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `hx data`")
    return read_cache(path)


def _check_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def _check_encoding(mode: str, tokenizer) -> None:
    """``_check_mode``; mode ``bert`` also needs a tokenizer."""
    _check_mode(mode)
    if mode == "bert" and tokenizer is None:
        raise ValueError("mode 'bert' needs a tokenizer (see preprocess.load_bert_tokenizer)")
