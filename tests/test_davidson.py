"""Tests for the Davidson et al. (2017) data: rows, normalization, split, HateXplain overlap and caches.

The unit tests read a made-up CSV of neutral sentences, never tweets. Those of splitting and caching replace ekphrasis
by a whitespace split (the ``stub_ekphrasis`` fixture), so that they need no word statistics; those of ekphrasis's real
output carry the ``ekphrasis`` marker. The tests on the released file report post ids and counts only, never a tweet or
its tokens.
"""
import csv
import gzip
import hashlib
import html
import io
import json
import re
import shlex
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace

import pytest

from hxrepro import paths
from hxrepro.data import align, davidson, preprocess
from hxrepro.data.dataset import Post
from hxrepro.data.davidson import DavidsonRow

SPLITS = ("train", "val", "test")
COLUMNS = ("", "count", "hate_speech", "offensive_language", "neither", "class", "tweet")
PLACES = ("park", "library", "market", "station", "garden", "bridge", "museum", "harbour", "bakery", "school",
          "river", "village", "theatre", "stadium", "cafe", "beach", "forest", "castle", "zoo", "farm")
#: 60 made-up sentences, all different after normalization.
SENTENCES = tuple(f"we walked to the {mood} {place} after lunch" for mood in ("quiet", "sunny", "busy")
                  for place in PLACES)
#: Tweets that preprocessing empties in mode word: nothing, blanks, punctuation only (ekphrasis or its stub).
EMPTIED = ("", "   ", "!", "*")


class _WordIdTokenizer:
    """Stands in for the BERT tokenizer: one id per whitespace-separated word, kept in ``vocab``."""

    cls_token_id, sep_token_id = 101, 102

    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return [self.vocab.setdefault(word, 1000 + len(self.vocab)) for word in text.split()]


def _csv_bytes(records):
    """A CSV shaped like the released file, of ``records`` = ``(index, class, tweet)`` or
    ``(index, class, tweet, annotators)``; every annotator votes for the class."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for index, cls, text, *annotators in records:
        count = annotators[0] if annotators else 3
        votes = [0, 0, 0]
        votes[cls] = count
        writer.writerow([index, count, *votes, cls, text])
    return out.getvalue().encode("utf8")


def _records():
    """``(index, class, tweet)`` of the made-up CSV: the 60 sentences, 20 per class, at even indices; one with a named
    and a numeric HTML entity; two that differ in a closing punctuation mark only; the ``EMPTIED`` ones; one of 200
    words."""
    records = [(2 * i, i % 3, sentence) for i, sentence in enumerate(SENTENCES)]
    records += [(200, 2, "salt &amp; pepper &#38; oil"),
                (201, 1, "meet me at the harbour gate"), (203, 2, "meet me at the harbour gate !")]
    records += [(210 + i, i % 3, text) for i, text in enumerate(EMPTIED)]
    records.append((220, 2, " ".join(["tree"] * 200)))
    return records


def _rows(labelled_texts):
    """Rows of ``(label3, text)`` pairs, with ids ``davidson_0``, ``davidson_1``, ..."""
    return [DavidsonRow(f"davidson_{i}", label, davidson.LABEL2[label], 3, text)
            for i, (label, text) in enumerate(labelled_texts)]


def _sentence_rows():
    labels = list(davidson.LABEL3.values())
    return _rows([(labels[i % 3], sentence) for i, sentence in enumerate(SENTENCES)])


def _write_hatexplain_word_cache(data_dir, token_lists):
    """A HateXplain word cache (``aligned_word.jsonl.gz``) of one made-up post per token list."""
    lines = [json.dumps({"post_id": f"{i}_twitter", "split": "train", "label3": "normal", "label2": "non-toxic",
                         "tokens": list(tokens), "masks": [[0] * len(tokens)] * 3, "n_rationales": 0})
             for i, tokens in enumerate(token_lists)]
    folder = data_dir / "cache"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "aligned_word.jsonl.gz").write_bytes(gzip.compress("".join(line + "\n" for line in lines).encode()))


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    """``pin(records)`` writes a CSV of ``records`` to ``davidson/labeled_data.csv`` of a data directory of its own
    and pins it as the released file is pinned (``davidson.SHA256``); returns its path."""
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))

    def pin(records):
        path = tmp_path / "davidson" / "labeled_data.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_csv_bytes(records))
        monkeypatch.setattr(davidson, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
        return path

    return pin


def test_load_rows_reads_ids_labels_and_annotator_counts(pinned):
    path = pinned([(0, 0, "a quiet morning", 3), (5, 1, "a sunny noon", 6),
                   (12, 2, 'tea, "milk" and\na biscuit', 9)])  # quoted, with a comma and a line break
    rows = davidson.load_rows()
    assert davidson.LABEL3 == {0: "hatespeech", 1: "offensive", 2: "normal"}
    assert [(row.post_id, row.label3, row.label2, row.n_annotators) for row in rows] == [
        ("davidson_0", "hatespeech", "toxic", 3), ("davidson_5", "offensive", "toxic", 6),
        ("davidson_12", "normal", "non-toxic", 9)]  # the id is the CSV's own row index, gaps and all
    assert [row.text for row in rows] == ["a quiet morning", "a sunny noon", 'tea, "milk" and\na biscuit']
    assert davidson.load_rows(path) == rows
    assert "sunny" not in repr(rows[1])  # no log or assertion message prints a tweet


def test_load_rows_refuses_a_file_that_is_not_the_pinned_one(tmp_path):
    path = tmp_path / "labeled_data.csv"
    path.write_bytes(_csv_bytes([(0, 2, "a made up sentence")]))
    with pytest.raises(ValueError, match="SHA-256") as err:
        davidson.load_rows(path)
    assert "made up" not in str(err.value)  # the file and the hashes, never its content


def test_load_rows_names_the_source_of_a_missing_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=re.escape(davidson.URL)):  # nothing downloads it
        davidson.load_rows()


@pytest.mark.ekphrasis
def test_normalize_unescapes_html_then_preprocesses_like_hatexplain():
    assert davidson.normalize("salt &amp; pepper") == davidson.normalize("salt & pepper") == ["salt", "pepper"]
    # ekphrasis unescapes only after its number normalizer, which would turn "&#8217;" into "&", "#", "<number>", ";"
    assert davidson.normalize("it&#8217;s tea &#128512;") == ["it", "\u2019", "tea", "\U0001f600"]
    assert davidson.normalize("@abc hello there") == ["<user>", "hello", "there"]
    assert davidson.normalize("see http://example.com/page?x=1 now") == ["see", "<url>", "now"]
    assert davidson.normalize("good\nmorning\tall") == ["good", "morning", "all"]
    # the tokens of a HateXplain post without rationales whose post_tokens are the unescaped words
    text = "SO glad &amp; happy :) #SunnyDay @friend http://example.com sooooo nice at 10:30 pm &lt;3"
    post = Post("p", tuple(html.unescape(text).split()), ("normal",) * 3, ((),) * 3, ())
    assert davidson.normalize(text) == list(align.align_post(post, "word")[0].tokens)


@pytest.mark.ekphrasis
@pytest.mark.parametrize("text", [*EMPTIED, "!!!"])  # "!!!": ekphrasis's "!" and "<repeated>", both dropped
def test_a_tweet_that_preprocessing_empties_becomes_dummy(text):
    assert davidson.normalize(text) == ["dummy"]  # as the original does with an empty post


@pytest.mark.usefixtures("stub_ekphrasis")
def test_split_is_stratified_80_10_10_and_deterministic():
    rows = _sentence_rows()
    divisions = davidson.split_rows(rows)
    assert divisions == davidson.split_rows(rows, seed=2026)  # the default seed
    assert divisions != davidson.split_rows(rows, seed=7)
    assert list(divisions) == list(SPLITS)
    assert sorted(pid for ids in divisions.values() for pid in ids) == sorted(row.post_id for row in rows)
    label_of = {row.post_id: row.label3 for row in rows}
    for label in davidson.LABEL3.values():  # 20 sentences per label
        assert [sum(label_of[pid] == label for pid in divisions[split]) for split in SPLITS] == [16, 2, 2]
    position = {row.post_id: i for i, row in enumerate(rows)}
    assert all(ids == sorted(ids, key=position.get) for ids in divisions.values())  # in row order


@pytest.mark.usefixtures("stub_ekphrasis")
def test_tweets_with_the_same_tokens_share_a_split():
    labels = list(davidson.LABEL3.values())
    # equal word tokens, not equal text: the punctuation marks and the blanks between the words differ
    groups = [[("offensive", "meet me at the harbour gate"), ("normal", "meet me at the harbour gate !"),
               ("normal", "meet me  at the harbour gate .")],
              [("normal", "look over there"), ("hatespeech", "look over there ?")],
              [("hatespeech", text) for text in EMPTIED]]  # all "dummy"
    rows = _rows([(labels[i % 3], sentence) for i, sentence in enumerate(SENTENCES)]
                 + [pair for group in groups for pair in group])
    ids, start = [], len(SENTENCES)
    for group in groups:
        ids.append([f"davidson_{start + i}" for i in range(len(group))])
        start += len(group)
    for seed in range(30):
        split_of = {pid: split for split, members in davidson.split_rows(rows, seed).items() for pid in members}
        assert len(split_of) == len(rows)
        assert all(len({split_of[pid] for pid in group}) == 1 for group in ids), seed


@pytest.mark.usefixtures("stub_ekphrasis")
def test_hatexplain_overlap_compares_token_sequences_with_the_word_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    rows = _rows([("normal", "see you at the market !"), ("offensive", "see you at the market today"),
                  ("normal", "see you at the station")])
    with pytest.raises(FileNotFoundError, match="hx data"):
        davidson.hatexplain_overlap(rows)
    # the first tweet's word tokens (its "!" dropped) are a post's; the others hold a post's tokens and more
    _write_hatexplain_word_cache(tmp_path, [["see", "you", "at", "the", "market"], ["at", "the", "station"]])
    assert davidson.hatexplain_overlap(rows) == {"davidson_0"}


def test_cache_path_and_a_missing_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    assert davidson.cache_path("bert") == paths.cache_dir() / "davidson_bert.jsonl.gz"
    with pytest.raises(ValueError):
        davidson.cache_path("chars")
    with pytest.raises(FileNotFoundError) as missing:  # the safe rebuild, which keeps the HateXplain caches
        davidson.load_cache("word")
    assert str(missing.value) == f"{davidson.cache_path('word')} not found; run `{davidson.build_command()}`"
    assert davidson.build_command() == davidson.build_command(paths.cache_dir())  # the data directory's, by default


@pytest.mark.parametrize("folder, quoted", [
    (PureWindowsPath(r"D:\ML KHMT2\Lab 03\data\cache"), True),  # the team machine's: whitespace and backslashes
    (PureWindowsPath(r"C:\data\cache"), True),  # backslashes only, which bash would eat from a bare path
    (PurePosixPath("/tmp/a b/cache"), True),
    (PurePosixPath("/content/data/cache"), False),  # Colab's: no character that either shell reads otherwise
], ids=["team machine", "windows without whitespace", "posix with whitespace", "colab"])
def test_the_build_command_quotes_every_cache_folder_that_a_shell_could_split_or_change(folder, quoted):
    command, shown = davidson.build_command(folder), f'"{folder}"' if quoted else str(folder)
    assert command == f"hx data --cache-from {shown} --davidson"
    # PowerShell and bash read the path as one argument, the path itself, as POSIX shlex does (backslashes kept within
    # the quotes)
    assert shlex.split(command) == ["hx", "data", "--cache-from", str(folder), "--davidson"]


@pytest.fixture
def built(pinned, stub_ekphrasis, tmp_path, monkeypatch):
    """Both caches of the made-up CSV, built with a HateXplain word cache that repeats one tweet of test and one of
    train: the rows, the split before the overlap is left out, those two ids, the reports and the tokenizer."""
    csv_path = pinned(_records())
    rows = davidson.load_rows()
    divisions = davidson.split_rows(rows)
    text_of = {row.post_id: row.text for row in rows}
    sentences = {f"davidson_{2 * i}" for i in range(len(SENTENCES))}  # one tweet per token sequence
    in_test = next(pid for pid in divisions["test"] if pid in sentences)
    in_train = next(pid for pid in divisions["train"] if pid in sentences)
    _write_hatexplain_word_cache(tmp_path, [davidson.normalize(text_of[in_test]),
                                            davidson.normalize(text_of[in_train])])
    tokenizer = _WordIdTokenizer()
    monkeypatch.setattr(preprocess, "load_bert_tokenizer", lambda: tokenizer)
    reports = {mode: davidson.build_cache(mode) for mode in ("word", "bert")}
    return SimpleNamespace(rows=rows, divisions=divisions, in_test=in_test, in_train=in_train, reports=reports,
                           tokenizer=tokenizer, csv_path=csv_path, data_dir=tmp_path)


def _divisions_file(built):
    return built.data_dir / "davidson" / "divisions.json"


def test_tweets_of_hatexplain_posts_are_left_out_of_test(built):
    written = json.loads(_divisions_file(built).read_text(encoding="utf8"))
    assert written == {**built.divisions, "test": [pid for pid in built.divisions["test"] if pid != built.in_test]}
    for mode, report in built.reports.items():
        assert report["n_overlap_with_hatexplain"] == 2
        assert report["n_overlap_removed_from_test"] == 1
        cache = davidson.load_cache(mode)
        assert (cache[built.in_test].split, cache[built.in_train].split) == ("", "train")  # in no split; kept


def test_reports_name_their_inputs_and_count_the_tweets(built):
    written = json.loads(_divisions_file(built).read_text(encoding="utf8"))
    members = {**written, "": [built.in_test]}  # the tweet left out of test is in no split
    label_of = {row.post_id: row.label3 for row in built.rows}
    for mode, report in built.reports.items():
        saved = json.loads((built.data_dir / "cache" / f"davidson_{mode}.report.json").read_text(encoding="utf8"))
        assert saved == report
        assert report["mode"] == mode and report["cache_file"] == f"davidson_{mode}.jsonl.gz"
        assert report["source_sha256"] == hashlib.sha256(built.csv_path.read_bytes()).hexdigest()
        assert report["divisions_sha256"] == hashlib.sha256(_divisions_file(built).read_bytes()).hexdigest()
        content = gzip.decompress(davidson.cache_path(mode).read_bytes())
        assert report["cache_sha256"] == hashlib.sha256(content).hexdigest()
        assert report["n_posts"] == len(built.rows) == 68
        assert report["n_by_split"] == {split: len(ids) for split, ids in members.items()}
        assert report["n_by_split_label"] == {
            split: {label: sum(label_of[pid] == label for pid in ids) for label in davidson.LABEL3.values()}
            for split, ids in members.items()}
        assert (report["n_duplicate_groups"], report["n_duplicate_tweets"]) == (2, 6)  # the pair; EMPTIED
        assert report["split_seed"] == 2026
        assert report["versions"]["ekphrasis"]
    assert built.reports["word"]["n_empty_after_preprocessing"] == 4
    assert built.reports["bert"]["n_empty_after_preprocessing"] == 3  # "!" is kept in mode bert
    assert (built.reports["bert"]["tokenizer"], built.reports["bert"]["tokenizer_revision"],
            built.reports["bert"]["max_length"]) == (preprocess.BERT_NAME, preprocess.BERT_REVISION, 128)
    assert "tokenizer" not in built.reports["word"] and "tokenizer_revision" not in built.reports["word"]


def test_cache_records_are_aligned_posts_without_rationales(built):
    split_of = {pid: split for split, ids in json.loads(_divisions_file(built).read_text(encoding="utf8")).items()
                for pid in ids}
    for mode in ("word", "bert"):
        cache = davidson.load_cache(mode)
        assert list(cache) == [row.post_id for row in built.rows]  # file order
        for row in built.rows:
            post = cache[row.post_id]
            assert (post.split, post.label3, post.label2, post.n_rationales) == \
                (split_of.get(row.post_id, ""), row.label3, row.label2, 0)
            assert post.masks == ((0,) * len(post.tokens),) * 3
    word = davidson.load_cache("word")
    assert all(word[row.post_id].tokens == tuple(davidson.normalize(row.text)) for row in built.rows)
    assert len(word["davidson_220"].tokens) == 200  # mode word is not cut


def test_bert_cache_unescapes_cuts_like_hatexplain_and_fills_empty_tweets(built):
    vocab, bert = built.tokenizer.vocab, davidson.load_cache("bert")
    salt = ("salt", "&", "pepper", "&", "oil")  # "&" reaches the tokenizer: mode bert keeps punctuation
    assert bert["davidson_200"].tokens == (101, *(vocab[word] for word in salt), 102) and "amp" not in vocab
    dummy = (101, vocab["dummy"], 102)
    assert [bert[f"davidson_{210 + i}"].tokens for i in range(len(EMPTIED))] == [dummy, dummy, (101, vocab["!"], 102),
                                                                                 dummy]
    long = bert["davidson_220"].tokens  # cut at max_length - 2 ids counting [CLS], then [SEP]
    assert len(long) == 127 and long[0] == 101 and long[-1] == 102


def test_rebuilding_writes_the_same_bytes(built):
    files = [davidson.cache_path(mode).with_name(f"davidson_{mode}{suffix}") for mode in ("word", "bert")
             for suffix in (".jsonl.gz", ".report.json")] + [_divisions_file(built)]
    before = [path.read_bytes() for path in files]
    for mode in ("word", "bert"):
        davidson.build_cache(mode)
    assert [path.read_bytes() for path in files] == before


def _pin_hatexplain(data_dir, monkeypatch):
    """Made-up HateXplain files in ``data_dir/hatexplain``, pinned like the real ones so that ``hx data`` keeps
    them; downloading fails the test."""
    from hxrepro.data import download

    annotators = [{"label": "normal", "annotator_id": a, "target": ["None"]} for a in range(3)]
    posts = {"1_twitter": {"post_id": "1_twitter", "annotators": annotators, "rationales": [],
                           "post_tokens": ["see", "you", "at", "the", "market"]}}
    folder = data_dir / "hatexplain"
    folder.mkdir(parents=True)
    for name, content in (("dataset.json", posts), ("post_id_divisions.json", {"train": ["1_twitter"], "val": [],
                                                                                "test": []})):
        (folder / name).write_text(json.dumps(content), encoding="utf8")
        monkeypatch.setitem(download.SHA256, name, hashlib.sha256((folder / name).read_bytes()).hexdigest())
    monkeypatch.setattr(download.urllib.request, "urlretrieve", lambda *args: pytest.fail("a download started"))


@pytest.mark.usefixtures("stub_ekphrasis")
def test_hx_data_davidson_also_builds_both_davidson_caches(pinned, tmp_path, monkeypatch, capsys):
    from hxrepro import cli

    _pin_hatexplain(tmp_path, monkeypatch)
    monkeypatch.setattr(preprocess, "load_bert_tokenizer", _WordIdTokenizer)
    pinned(_records())
    assert cli.main(["data", "--davidson"]) == 0
    printed = capsys.readouterr().out
    assert "cache word: 1 posts," in printed and "cache bert: 1 posts," in printed
    assert printed.index("cache bert:") < printed.index("davidson cache word:")  # it reads HateXplain's word cache
    for mode in ("word", "bert"):
        report = json.loads(davidson.cache_path(mode).with_name(f"davidson_{mode}.report.json")
                            .read_text(encoding="utf8"))
        n = report["n_by_split"]
        assert (f"davidson cache {mode}: 68 tweets, train/val/test {n['train']}/{n['val']}/{n['test']}, "
                f"0 left out of test as HateXplain duplicates, {report['n_empty_after_preprocessing']} empty after "
                "preprocessing") in printed
        assert len(davidson.load_cache(mode)) == 68
    assert (tmp_path / "davidson" / "divisions.json").is_file()


@pytest.mark.usefixtures("stub_ekphrasis")
def test_hx_data_davidson_names_the_source_of_a_missing_file(tmp_path, monkeypatch, capsys):
    from hxrepro import cli

    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    _pin_hatexplain(tmp_path, monkeypatch)
    monkeypatch.setattr(preprocess, "load_bert_tokenizer", _WordIdTokenizer)
    assert cli.main(["data", "--davidson"]) == 1
    error = capsys.readouterr().err
    assert error.startswith("hx data: error: ") and davidson.URL in error


def test_data_requirements_name_the_davidson_file_and_caches(tmp_path, monkeypatch):
    from _data_requirements import missing_data

    def unmet(*needs):
        return [line.split(":")[0] for line in missing_data(needs)]

    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    needs = ("davidson", "davidson_divisions", "davidson_word_cache", "davidson_bert_cache")
    assert unmet(*needs) == list(needs)
    assert davidson.URL in missing_data(["davidson"])[0]  # where the file comes from: no command downloads it
    for need in needs[1:]:  # the safe rebuild, which writes the split and the caches; a fresh machine builds all
        assert missing_data([need])[0].endswith(f" missing (run `{davidson.build_command(paths.cache_dir())}` (on a "
                                                "machine without the HateXplain caches: hx data --davidson))"), need
    assert str(tmp_path / "davidson" / "divisions.json") in missing_data(["davidson_divisions"])[0]
    (tmp_path / "davidson").mkdir()
    (tmp_path / "davidson" / "labeled_data.csv").write_bytes(b"")
    (tmp_path / "davidson" / "divisions.json").write_bytes(b"")
    (tmp_path / "cache").mkdir()
    for mode in ("word", "bert"):
        for suffix in (".jsonl.gz", ".report.json"):
            (tmp_path / "cache" / f"davidson_{mode}{suffix}").write_bytes(b"")
    assert unmet(*needs) == []


def test_the_data_requirements_import_the_davidson_module_only_when_they_are_read():
    # conftest imports tests/_data_requirements.py before any test runs: it imports hxrepro.data.davidson only when a
    # requirement is read
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import _data_requirements; "
            "print('hxrepro.data.davidson' in sys.modules); _data_requirements.missing_data(['davidson']); "
            "print('hxrepro.data.davidson' in sys.modules)")
    done = subprocess.run([sys.executable, "-c", code, str(Path(__file__).parent)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["False", "True"]


# --- the released file ------------------------------------------------------------------------------------------


@pytest.mark.data("davidson")
def test_the_released_file_holds_the_published_counts():
    rows = davidson.load_rows()
    assert len(rows) == 24783
    assert Counter(row.label3 for row in rows) == {"hatespeech": 1430, "offensive": 19190, "normal": 4163}
    assert Counter(row.label2 for row in rows) == {"toxic": 1430 + 19190, "non-toxic": 4163}
    assert len({row.post_id for row in rows}) == len(rows)
    assert min(row.n_annotators for row in rows) >= 3


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory):
    """The word cache of the released file, rebuilt in a data directory of its own beside copies of the CSV and
    of the HateXplain word cache: ``(report, divisions, data directory)``."""
    real, folder = paths.data_dir(), tmp_path_factory.mktemp("davidson")
    for relative in ("davidson/labeled_data.csv", "cache/aligned_word.jsonl.gz"):
        (folder / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(real / relative, folder / relative)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HX_DATA_DIR", str(folder))
        report = davidson.build_cache("word")
    return report, json.loads((folder / "davidson" / "divisions.json").read_text(encoding="utf8")), folder


@pytest.mark.data("davidson", "word_cache")
@pytest.mark.ekphrasis
def test_the_real_split_holds_every_tweet_once_80_10_10_per_label(rebuilt):
    report, divisions, _ = rebuilt
    ids = [pid for split in SPLITS for pid in divisions[split]]
    assert len(set(ids)) == len(ids)  # no post id in two splits
    assert len(ids) == 24783 - report["n_overlap_removed_from_test"]
    assert {split: len(divisions[split]) for split in SPLITS} == {split: report["n_by_split"][split]
                                                                  for split in SPLITS}
    assert report["n_by_split"].get("", 0) == report["n_overlap_removed_from_test"]
    for label, total in (("hatespeech", 1430), ("offensive", 19190), ("normal", 4163)):
        for split, share in zip(SPLITS, (0.8, 0.1, 0.1)):
            assert abs(report["n_by_split_label"][split][label] / total - share) < 0.01, (label, split)


@pytest.mark.data("davidson", "word_cache")
@pytest.mark.ekphrasis
def test_the_real_split_keeps_duplicates_together_and_hatexplain_posts_out_of_test(rebuilt):
    report, divisions, folder = rebuilt
    split_of = {pid: split for split, ids in divisions.items() for pid in ids}
    groups = defaultdict(list)
    for pid, post in align.read_cache(folder / "cache" / "davidson_word.jsonl.gz").items():
        groups[post.tokens].append(pid)
    spread = [ids[0] for ids in groups.values() if len({split_of[pid] for pid in ids if pid in split_of}) > 1]
    assert not spread, f"{len(spread)} groups of equal tokens span two splits, first ids {spread[:10]}"
    assert report["n_duplicate_groups"] == sum(len(ids) > 1 for ids in groups.values())
    overlap = davidson.hatexplain_overlap(davidson.load_rows())
    assert len(overlap) == report["n_overlap_with_hatexplain"]
    in_test = sorted(overlap & set(divisions["test"]))
    assert not in_test, f"tweets of HateXplain posts in test: {in_test}"


@pytest.mark.data("davidson_divisions", "davidson_word_cache", "davidson_bert_cache")
def test_the_split_and_the_caches_are_the_registered_ones():
    # pinned before any phase-2 run: a rebuild after a change of normalisation or split must fail here, unless the
    # commit that makes the change also changes the pins
    divisions = paths.data_dir() / "davidson" / "divisions.json"
    assert hashlib.sha256(divisions.read_bytes()).hexdigest() == davidson.DIVISIONS_SHA256
    for mode in ("word", "bert"):
        report = json.loads((paths.cache_dir() / f"davidson_{mode}.report.json").read_text(encoding="utf8"))
        assert (report["source_sha256"], report["divisions_sha256"], report["cache_sha256"]) == (
            davidson.SHA256, davidson.DIVISIONS_SHA256, davidson.CACHE_SHA256[mode]), mode


@pytest.mark.data("davidson", "word_cache", "davidson_word_cache")
@pytest.mark.ekphrasis
def test_rebuilding_the_real_word_cache_gives_its_cache_sha256(rebuilt):
    report, _, _ = rebuilt
    built = json.loads((paths.cache_dir() / "davidson_word.report.json").read_text(encoding="utf8"))
    assert (report["cache_sha256"], report["divisions_sha256"]) == (built["cache_sha256"], built["divisions_sha256"])


@pytest.mark.data("davidson", "word_cache", "davidson_bert_cache")
@pytest.mark.ekphrasis
@pytest.mark.slow
def test_rebuilding_the_real_bert_cache_gives_its_cache_sha256(tmp_path, monkeypatch):
    real = paths.data_dir()
    for relative in ("davidson/labeled_data.csv", "cache/aligned_word.jsonl.gz"):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(real / relative, tmp_path / relative)
    built = json.loads((paths.cache_dir() / "davidson_bert.report.json").read_text(encoding="utf8"))
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    report = davidson.build_cache("bert")
    assert (report["cache_sha256"], report["divisions_sha256"]) == (built["cache_sha256"], built["divisions_sha256"])
