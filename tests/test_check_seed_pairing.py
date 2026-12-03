"""The seed-pairing check, ``scripts/check_seed_pairing.py``: a seed gives the arms of each seed-paired comparison the
same initial state and the same first epoch of training batches.

With this code, on made-up data (posts of made-up words or ids, never a real post): every BiRNN-HateXplain arm that the
sensitivity analysis compares (``as_run``, ``proposed``, ``b1_only``, ``b2_only``, the lambda-0 model, and the two arms
whose lambda is chosen, at the other lambdas of the grid) starts alike for one seed, with three and two classes, and
differently for another seed; so does every BERT-HateXplain arm, with its planned configuration on a tiny BERT. The
verdicts name the seeds and the tensors that differ and the seeds that one side lacks, and the written file is the same
text twice. Without git or a checkout, the check skips and writes nothing; so it does in a checkout whose history lacks
the commit of a run, found once the archive is read, without a second look at git. A commit's code is extracted with
tarfile's "data" filter, or without a filter on a Python whose tarfile has none. Where the repository's history
holds the GPU bundle's commit, that commit's code, archived and imported by the child process, rebuilds the made-up
arms with the starts that this code gives. The committed ``results/seed_pairing.md`` lists each comparison of Table A2
for each family and number of classes, as the check pairs the runs of ``results/``, and finds every one of them alike.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import re
import shutil
import tarfile
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

from hxrepro import analysis_tables, paths, selection
from hxrepro.data import align
from hxrepro.data.align import AlignedPost
from hxrepro.data.batching import LABELS

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"


def _load(name):
    """``scripts/<name>.py``, under a name of its own."""
    spec = importlib.util.spec_from_file_location(f"_test_check_seed_pairing_{name}", REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _load("check_seed_pairing")

SPLITS = ("train", "val", "test")
N_POSTS = 40  # per split: the training loader of a BiRNN arm (batch size 32) draws two batches, BERT's (16) three
WORDS = 30


def _posts(tokens_of):
    """Posts of every split, the three labels in turn; a toxic post has three rationales on its second token."""
    posts, rng = [], np.random.default_rng(0)
    for i in range(3 * N_POSTS):
        label3 = LABELS[3][i % 3]
        tokens = tokens_of(rng)
        mask = tuple(int(label3 != "normal" and j == 1) for j in range(len(tokens)))
        posts.append(AlignedPost(f"{i}_made_up", SPLITS[i // N_POSTS], label3,
                                 "non-toxic" if label3 == "normal" else "toxic", tokens, (mask,) * 3,
                                 0 if label3 == "normal" else 3))
    return posts


def _cache(mode, posts, **report):
    sha = align.write_cache(paths.cache_dir() / f"aligned_{mode}.jsonl.gz", posts)
    (paths.cache_dir() / f"aligned_{mode}.report.json").write_text(json.dumps(
        {"mode": mode, "data_sha256": {"dataset.json": "d" * 64, "post_id_divisions.json": "p" * 64},
         "cache_sha256": sha, **report}), encoding="utf8")


@pytest.fixture
def made_up_data(tmp_path, monkeypatch):
    """A data folder of made-up caches (word: ``w0`` to ``w29``; BERT: ids of a 200-id tiny BERT) and a GloVe subset of
    random vectors, as ``hx data`` and ``hx data --glove`` lay them out; the words ending in 9 have no vector, so that
    ``unk`` joins the vocabulary, as with GloVe."""
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path / "data"))
    paths.cache_dir().mkdir(parents=True)
    _cache("word", _posts(lambda rng: tuple(f"w{k}" for k in rng.integers(0, WORDS, int(rng.integers(4, 12))))))
    _cache("bert", _posts(lambda rng: (101, *(int(k) for k in rng.integers(103, 200, int(rng.integers(3, 10)))), 102)),
           tokenizer="google-bert/bert-base-uncased")
    requested = sorted({*(f"w{k}" for k in range(WORDS)), "unk"})
    words = [word for word in requested if not word.endswith("9")]
    (paths.data_dir() / "glove").mkdir()
    with open(paths.data_dir() / "glove" / "glove840b_subset.npz", "wb") as fh:
        np.savez(fh, requested=np.array(requested), words=np.array(words),
                 matrix=np.stack([np.random.default_rng(zlib.crc32(word.encode())).normal(size=300).astype(np.float32)
                                  for word in words]))
    return paths.data_dir()


#: The arms of the comparisons of the sensitivity analysis, (arm, lambda): the four arms of Option 2 at lambda 100, the
#: lambda-0 model, and the two arms whose lambda is chosen, at the other lambdas of the grid.
ARMS = (*((arm, selection.MAIN_LAMBDA) for arm in selection.ARMS), (analysis_tables.UNSUPERVISED, 0.0),
        *((arm, value) for arm in selection.LAMBDA_ARMS for value in selection.GRID if value != selection.MAIN_LAMBDA))


def _configs(variant, seeds, classes=(3, 2)):
    return [dataclasses.asdict(analysis_tables.planned_config(analysis_tables.Group(variant, arm, value, n), seed))
            for arm, value in ARMS for n in classes for seed in seeds]


def _starts(states):
    """``{(seed, classes): (initial states, first epochs)}``: the different starts of the runs of each seed and number
    of classes."""
    starts = {}
    for state in states:
        classes = int(re.search(r"_(\d)c_", state["run_id"])[1])
        found = starts.setdefault((state["seed"], classes), (set(), set()))
        found[0].add(state["state"])
        found[1].add(state["order"])
    return starts


def test_a_seed_gives_every_birnn_hatexplain_arm_the_same_start_and_another_seed_another(made_up_data):
    states = check.seed_states(_configs("birnn_hatexplain", (42, 43)))
    assert len(states) == len(ARMS) * 2 * 2 and {state["batches"] for state in states} == {2}
    assert {state["posts"] for state in states} == {N_POSTS}
    starts = _starts(states)
    assert all(len(found) == 1 for pair in starts.values() for found in pair), starts
    for classes in (3, 2):  # the hashes see the seed
        assert starts[42, classes][0] != starts[43, classes][0] and starts[42, classes][1] != starts[43, classes][1]
    assert starts[42, 3][1] == starts[42, 2][1]  # the order of the batches is the seed's, whatever the classes


@pytest.fixture
def tiny_bert(tmp_path, monkeypatch):
    """A tiny BERT with the 12 layers and 6 heads that the planned configurations supervise, loaded for any name."""
    from transformers import BertConfig, BertModel

    from hxrepro.models.bert import SupervisedAttentionBert

    folder = tmp_path / "tiny_bert"
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=200, hidden_size=12, num_hidden_layers=12, num_attention_heads=6,
                         intermediate_size=16)).save_pretrained(folder)
    real = SupervisedAttentionBert.from_pretrained

    def from_pretrained(name, **kwargs):  # the pinned checkpoint, or any name: the tiny model's weights
        kwargs.pop("revision", None)
        return real(str(folder), **kwargs)

    monkeypatch.setattr(SupervisedAttentionBert, "from_pretrained", staticmethod(from_pretrained))
    return folder


def test_a_seed_gives_every_bert_hatexplain_arm_the_same_start_and_another_seed_another(made_up_data, tiny_bert):
    states = check.seed_states(_configs("bert_hatexplain", (42, 43), classes=(3,)))
    starts = _starts(states)
    assert set(starts) == {(42, 3), (43, 3)} and all(len(found) == 1 for pair in starts.values() for found in pair)
    assert starts[42, 3][0] != starts[43, 3][0] and starts[42, 3][1] != starts[43, 3][1]
    assert {state["batches"] for state in states} == {3}


def _arm(arm, seed, source="planned"):
    return check.Arm(f"{arm}_s{seed}", seed, {"att_lambda": 100.0}, "c" * 40, source)


def _pairing(a, b):
    return check.Pairing("birnn_hatexplain", "main comparison: proposed - as_run", 3,
                         check.Side("as_run", (100.0,), tuple(a)), check.Side("proposed", (100.0,), tuple(b)))


def _state(seed, state, order):
    return {"seed": seed, "state": state, "order": order, "tensors": {"weight": state, "bias": "alike"}}


def test_the_verdicts_name_the_seeds_and_the_tensors_that_differ_and_the_seeds_that_one_side_lacks():
    a, b = [_arm("as_run", seed) for seed in (42, 43)], [_arm("proposed", seed) for seed in (42, 43)]
    states = {(arm.commit, arm.run_id): _state(arm.seed, f"s{arm.seed}", f"o{arm.seed}") for arm in a + b}
    assert check.judge(_pairing(a, b), states) == check.Verdict(_pairing(a, b), (42, 43), "same", "same")
    states[a[1].commit, a[1].run_id] = _state(43, "other", "another")
    verdict = check.judge(_pairing(a, b), states)
    assert (verdict.state, verdict.order, verdict.same) == ("differs: seed 43, 1 of 2 tensors", "differs: seed 43",
                                                            False)
    lacking = check.judge(_pairing(a, b[:1]), states)
    assert lacking.seeds == (42,) and lacking.state == lacking.order == "unpaired: seed 43 on one side only"


def test_the_written_file_says_how_it_was_made_and_holds_one_row_per_comparison():
    a, b = [_arm("as_run", seed, source="r1") for seed in (42, 43)], [_arm("proposed", seed) for seed in (42, 43)]
    states = {(arm.commit, arm.run_id): _state(arm.seed, f"s{arm.seed}", f"o{arm.seed}") for arm in a + b}
    verdicts = [check.judge(_pairing(a, b), states)]
    starts = check.distinct_starts([verdicts[0].pairing], states)
    assert starts == [("birnn_hatexplain", 3, 2, 2, 2)]
    children = {"c" * 40: {"libraries": {"torch": "9.9", "transformers": "8.8"}, "bert_revision": "r" * 40,
                           "bert_name": "some/bert"}}
    text = check.markdown(verdicts, starts, children)
    assert text == check.markdown(verdicts, starts, children) and text.endswith("\n") and "\r" not in text
    assert text.startswith("# Seed pairing of the compared arms\n")
    assert "`python scripts/check_seed_pairing.py`" in text and "ccccccc" in text
    assert "Libraries of this check: torch 9.9, transformers 8.8." in text
    assert "some/bert" not in text  # no BERT run: no word of BERT's checkpoint
    bert = a + [check.Arm(f"bert_s{seed}", seed, {"att_lambda": 100.0, "model": "bert"}, "c" * 40, "planned")
                for seed in (42, 43)]
    assert "BERT: some/bert at revision rrrrrrr, from the cache, offline." in check.markdown(
        [verdicts[0]._replace(pairing=_pairing(bert, b))], starts, children)
    assert [line for line in text.splitlines() if line.startswith("| BiRNN")] == [
        "| BiRNN-HateXplain | main comparison: proposed - as_run | 3 | `as_run`, λ = 100: r1 (ccccccc) | "
        "`proposed`, λ = 100: planned (ccccccc) | 42, 43 | same | same |"]
    assert "BiRNN-HateXplain, 3 classes: 2 seeds, 2 initial states, 2 first epochs" in text


def test_the_seeds_of_a_planned_arm_are_those_of_the_run_matrix():
    assert check.SEEDS == _load("run_matrix").DEFAULT_SEEDS


def test_without_git_or_a_checkout_the_check_skips_and_writes_nothing(tmp_path, monkeypatch, capsys):
    if shutil.which("git") is not None:  # a folder outside any checkout (where git runs at all)
        assert check.skip_reason(tmp_path) == f"{tmp_path} is no git checkout"
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert check.skip_reason(REPO) == "git is not installed"
    out = tmp_path / "seed_pairing.md"
    empty = tmp_path / "results"  # an archive with no run at all: the skip comes before it is read
    empty.mkdir()
    assert check.main(["--results", str(empty), "--out", str(out)]) == 0
    assert "skipped, nothing written: git is not installed" in capsys.readouterr().out and not out.exists()


def test_the_families_are_those_of_the_analysis_tables():
    assert check.FAMILIES == analysis_tables.FAMILIES


NO_HISTORY = check.skip_reason(REPO) or check.lacking_commits(REPO, [check.R1_COMMIT, check.GPU_COMMIT])


@pytest.mark.git
@pytest.mark.skipif(NO_HISTORY is not None, reason=f"the check cannot run here: {NO_HISTORY}")
def test_a_checkout_without_a_commit_of_a_run_skips_too():
    assert check.lacking_commits(REPO, [check.GPU_COMMIT, "0" * 40]) == f"the history of {REPO} lacks commit 0000000"


@pytest.mark.git  # a checkout, which the submitted archive is not
def test_a_run_whose_commit_the_history_lacks_skips_after_one_look_at_git(tmp_path, monkeypatch, capsys):
    """Once the archive is read, only the commits of its runs are looked up: git and the checkout were looked at once,
    before it, and nothing is written."""
    arms = [check.Arm(f"{arm}_s42", 42, {"att_lambda": 100.0}, "0" * 40, "r1") for arm in ("as_run", "proposed")]
    monkeypatch.setattr(check, "pairings", lambda results: [_pairing(arms[:1], arms[1:])])
    looks, skip_reason = [], check.skip_reason
    monkeypatch.setattr(check, "skip_reason", lambda repo, *more: looks.append(repo) or skip_reason(repo, *more))
    out = tmp_path / "seed_pairing.md"
    assert check.main(["--results", str(tmp_path), "--out", str(out)]) == 0
    assert (f"skipped, nothing written: the history of {check.REPO} lacks commit 0000000 (each run is rebuilt with the "
            "code of the commit that trained it)") in capsys.readouterr().out
    assert looks == [check.REPO] and not out.exists()


@pytest.mark.parametrize("has_filters", [True, False])
def test_a_commit_s_code_is_extracted_with_tarfile_s_data_filter_where_tarfile_has_one(git_repo, tmp_path,
                                                                                      monkeypatch, has_filters):
    """tarfile's extraction filters (PEP 706) exist from Python 3.10.12, 3.11.4 and 3.12 on: the ``src`` of a commit
    is extracted with the "data" filter where they exist, and without one before, where extractall takes no filter."""
    if has_filters and not hasattr(tarfile, "data_filter"):
        pytest.skip("this Python's tarfile has no extraction filters")
    repo = git_repo({"src/made_up/__init__.py": "VALUE = 1\n", "README.md": "not in src\n"})
    used, extractall = [], tarfile.TarFile.extractall
    if has_filters:
        def extract(self, path=".", members=None, **options):
            used.append(options.get("filter"))
            return extractall(self, path, members, **options)
    else:
        real_filters = hasattr(tarfile, "data_filter")  # whether this Python's own extractall takes a filter
        monkeypatch.delattr(tarfile, "data_filter", raising=False)

        def extract(self, path=".", members=None, *, numeric_owner=False):  # extractall before PEP 706
            used.append(None)
            # what an extraction without a filter did then: "fully_trusted", named where this Python's extractall
            # takes a filter (Python 3.12 warns without one) and not where it takes none (a Python before PEP 706)
            return extractall(self, path, members, numeric_owner=numeric_owner,
                              **({"filter": "fully_trusted"} if real_filters else {}))
    monkeypatch.setattr(tarfile.TarFile, "extractall", extract)
    code = check.archive_code(repo, "HEAD", tmp_path / "code")
    assert [path.relative_to(code).as_posix() for path in code.rglob("*") if path.is_file()] == \
        ["src/made_up/__init__.py"]
    assert (code / "src" / "made_up" / "__init__.py").read_text(encoding="utf8") == "VALUE = 1\n"
    assert used == ["data" if has_filters else None]


@pytest.mark.git
@pytest.mark.skipif(NO_HISTORY is not None, reason=f"the check cannot run here: {NO_HISTORY}")
def test_the_gpu_bundle_s_commit_rebuilds_the_arms_in_a_child_process_as_this_code_does(made_up_data, tmp_path):
    configs = _configs("birnn_hatexplain", (42,), classes=(3,))
    code = check.archive_code(REPO, check.GPU_COMMIT, tmp_path / "code")
    answer = check.rebuild(code, configs, made_up_data, tmp_path / "hf_cache", tmp_path)
    assert Path(answer["hxrepro"]).is_relative_to(code / "src") and "torch" in answer["libraries"]
    assert answer["states"] == check.seed_states(configs)


def test_the_committed_check_pairs_every_comparison_of_the_archive_and_finds_them_alike():
    text = (RESULTS / "seed_pairing.md").read_text(encoding="utf8")
    assert text.startswith("# Seed pairing of the compared arms\n") and "\r" not in text
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in text.splitlines()
            if line.startswith("| ") and not line.startswith("| Model")]
    found = check.pairings(RESULTS)
    assert {pairing.family for pairing in found} == set(check.FAMILIES)
    assert [row[:5] for row in rows] == [
        [check.FAMILIES[pairing.family], pairing.comparison, str(pairing.classes),
         *(f"`{side.arm}`, {check._lambdas(side)}: {check._sources(side)}" for side in (pairing.a, pairing.b))]
        for pairing in found]
    assert all(row[5:] == ["42, 43, 44", "same", "same"] for row in rows), rows
