"""Kaggle packaging (scripts/package_for_kaggle.py) and the R2 notebook (notebooks/kaggle_r2.ipynb)."""
import ast
import builtins
import gzip
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from dataclasses import fields
from pathlib import Path

import pytest

from hxrepro import paths
from hxrepro.data import davidson

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "kaggle_r2.ipynb"
BUILT_AT = "2026-11-15T00:00:00Z"
# The bundle ships the BERT caches of HateXplain and Davidson and Davidson's split, and records the hashes of
# HateXplain's two caches: building it needs them. The bundle of this checkout also needs git and the checkout (it names
# the commit it is built from), which the submitted code/ (a git archive) lacks: those tests are marked git as well.
NEEDS_CACHES = pytest.mark.data("word_cache", "bert_cache", "davidson_divisions", "davidson_bert_cache")
DAVIDSON_SHIPPED = ("data/cache/davidson_bert.jsonl.gz", "data/cache/davidson_bert.report.json",
                    "data/davidson/divisions.json")


def _load_packager():
    spec = importlib.util.spec_from_file_location("package_for_kaggle", REPO / "scripts" / "package_for_kaggle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


packager = _load_packager()


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    """The bundle of this checkout: its tracked files as they are now (uncommitted changes allowed)."""
    out = tmp_path_factory.mktemp("dist") / "hxrepro_kaggle.zip"
    packager.build_zip(out, allow_dirty=True, built_at=BUILT_AT)
    with zipfile.ZipFile(out) as zf:
        assert zf.testzip() is None
    return out


@pytest.fixture(scope="module")
def names(bundle):
    with zipfile.ZipFile(bundle) as zf:
        return zf.namelist()


@NEEDS_CACHES
@pytest.mark.git
def test_zip_contains_required_paths(names):
    for required in (
        "pyproject.toml",
        "requirements-kaggle.txt",
        "README.md",
        "BUNDLE_INFO.json",
        "src/hxrepro/__init__.py",
        "src/hxrepro/cli.py",
        "configs/bert.yaml",
        "configs/bert_hatexplain.yaml",
        "scripts/run_matrix.py",
        "scripts/kaggle_r2.py",
        "scripts/colab_gpu.py",
        "third_party/HateXplain/LICENSE",
        "data/cache/aligned_bert.jsonl.gz",
        "data/cache/aligned_bert.report.json",
        *DAVIDSON_SHIPPED,
        *packager.TEST_FILES,
        "tests/_original/__init__.py",
        "tests/_original/models.py",
        "results/r0/result.json",
        "results/r1/birnn_attn_3c_lam0_s42/result.json",
    ):
        assert required in names, required


@NEEDS_CACHES
@pytest.mark.git
def test_zip_ships_tracked_code_the_preflight_tests_and_the_bert_caches_only(names):
    tracked = set(_git(REPO, "ls-files").splitlines())
    code = {n for n in names if not n.startswith("data/") and n != "BUNDLE_INFO.json"}
    assert code <= tracked  # never an untracked or ignored file
    assert {n.split("/")[0] for n in code} <= {"src", "configs", "scripts", "third_party", "tests", "results",
                                               "pyproject.toml", "requirements-kaggle.txt", "README.md"}
    assert {n for n in names if n.startswith("data/")} == {"data/cache/aligned_bert.jsonl.gz",
                                                           "data/cache/aligned_bert.report.json", *DAVIDSON_SHIPPED}
    original = {n for n in tracked if n.startswith("tests/_original/")}
    assert {n for n in names if n.startswith("tests/")} == set(packager.TEST_FILES) | original
    # the committed R0 and R1 results that the matrix tests read (their JSON files), nothing else of results/
    assert {n for n in names if n.startswith("results/")} == {
        n for n in tracked if n.startswith(("results/r0/", "results/r1/")) and n.endswith(".json")}
    for n in names:
        parts = n.split("/")
        assert "__pycache__" not in parts and not n.endswith((".pyc", ".pt", ".bin", ".safetensors", ".zip"))
        assert not any(p.endswith(".egg-info") for p in parts)
        assert not n.startswith("third_party/HateXplain/Data/")


@NEEDS_CACHES
@pytest.mark.git
def test_bundle_info_names_the_commit_and_both_caches(bundle):
    reports = {mode: json.loads((paths.cache_dir() / f"aligned_{mode}.report.json").read_text(encoding="utf8"))
               for mode in ("word", "bert")}
    with zipfile.ZipFile(bundle) as zf:
        info = json.loads(zf.read("BUNDLE_INFO.json"))
        shipped = {name: zf.read(f"data/cache/{name}")
                   for name in ("aligned_bert.jsonl.gz", "aligned_bert.report.json")}
    assert info == {
        "git_commit": _git(REPO, "rev-parse", "HEAD").strip(),
        "dirty": bool(_git(REPO, "status", "--porcelain", "--untracked-files=no").strip()),
        "built_at": BUILT_AT,
        "cache_sha256": {mode: report["cache_sha256"] for mode, report in reports.items()},
    }
    assert shipped == {name: (paths.cache_dir() / name).read_bytes() for name in shipped}  # the local cache as it is


@NEEDS_CACHES
@pytest.mark.git
def test_the_bundle_ships_davidsons_bert_cache_and_split_as_they_are(bundle):
    with zipfile.ZipFile(bundle) as zf:
        shipped = {name: zf.read(name) for name in DAVIDSON_SHIPPED}
    # under data/ in the bundle, as under the data directory (hx data --davidson writes them there)
    assert shipped == {name: (paths.data_dir() / name.removeprefix("data/")).read_bytes() for name in shipped}


@NEEDS_CACHES
@pytest.mark.git
def test_zip_is_deterministic(tmp_path):
    packager.build_zip(tmp_path / "a.zip", allow_dirty=True, built_at=BUILT_AT)
    packager.build_zip(tmp_path / "b.zip", allow_dirty=True, built_at=BUILT_AT)
    assert (tmp_path / "a.zip").read_bytes() == (tmp_path / "b.zip").read_bytes()


# --- a checkout made up for the test ----------------------------------------------------------------

RECORD = {"post_id": "1_gab", "split": "test", "label3": "offensive", "label2": "toxic", "tokens": [101, 2023, 102],
          "masks": [[0, 1, 0], [0, 1, 0], [0, 0, 0]], "n_rationales": 2}
TWEET = {"post_id": "davidson_0", "split": "test", "label3": "normal", "label2": "non-toxic",
         "tokens": [101, 7592, 102], "masks": [[0, 0, 0]] * 3, "n_rationales": 0}


def _checkout(git_repo, extra=None):
    """A git checkout holding every file the packager requires, and the files of ``extra`` (path -> text)."""
    files = {name: "x\n" for name in (*packager.TOP_FILES, *packager.TEST_FILES)}
    files.update({"src/hxrepro/__init__.py": "", "configs/bert.yaml": "model: bert\n", "scripts/run_matrix.py": "\n",
                  "third_party/HateXplain/LICENSE": "MIT\n", "tests/_original/__init__.py": "",
                  "results/r0/result.json": "{}\n", "results/r1/birnn_attn_3c_lam0_s42/result.json": "{}\n",
                  **(extra or {})})
    return git_repo(files)


def _jsonl(records):
    return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records).encode("utf8")


def _caches(folder, records, cache_sha256=None, tweets=(TWEET,), divisions=None):
    """Word and BERT caches of ``records`` with their reports in ``folder`` (``cache_sha256`` overrides the hash), and
    Davidson's BERT cache of ``tweets`` with its report beside them, its ``divisions.json`` (``divisions``, or the
    split of ``tweets``) in the data directory ``folder`` belongs to, ``folder.parent / "davidson"``."""
    folder.mkdir(parents=True, exist_ok=True)
    content = _jsonl(records)
    for mode in ("word", "bert"):
        (folder / f"aligned_{mode}.jsonl.gz").write_bytes(gzip.compress(content, mtime=0))
        report = {"mode": mode, "n_posts": len(records),
                  "cache_sha256": cache_sha256 or hashlib.sha256(content).hexdigest()}
        (folder / f"aligned_{mode}.report.json").write_text(json.dumps(report), encoding="utf8")
    content = _jsonl(tweets)
    if divisions is None:
        divisions = {split: [t["post_id"] for t in tweets if t["split"] == split] for split in ("train", "val", "test")}
    split = (json.dumps(divisions, indent=2) + "\n").encode("utf8")
    (folder.parent / "davidson").mkdir(exist_ok=True)
    (folder.parent / "davidson" / "divisions.json").write_bytes(split)
    (folder / "davidson_bert.jsonl.gz").write_bytes(gzip.compress(content, mtime=0))
    report = {"mode": "bert", "n_posts": len(tweets), "divisions_sha256": hashlib.sha256(split).hexdigest(),
              "cache_sha256": hashlib.sha256(content).hexdigest()}
    (folder / "davidson_bert.report.json").write_text(json.dumps(report), encoding="utf8")
    return folder


@pytest.fixture
def registered(monkeypatch):
    """``pin(cache, parts)``: make the made-up Davidson split (``"divisions"``) and BERT cache (``"cache"``) that
    ``_caches`` wrote for ``cache`` the registered ones (``davidson.DIVISIONS_SHA256`` and ``CACHE_SHA256``), as the
    real ones are; the packager refuses any other. Returns ``cache``."""
    def pin(cache, parts=("divisions", "cache")):
        report = json.loads((cache / "davidson_bert.report.json").read_text(encoding="utf8"))
        if "divisions" in parts:
            monkeypatch.setattr(davidson, "DIVISIONS_SHA256", report["divisions_sha256"])
        if "cache" in parts:
            monkeypatch.setitem(davidson.CACHE_SHA256, "bert", report["cache_sha256"])
        return cache

    return pin


def test_the_preflight_runs_the_tests_of_the_code_the_gpu_runs_use():
    # test_explain_eraser.py holds the transformers-version-independent check of the BERT empty input; the tests
    # that read the word cache skip on Kaggle and Colab, where only the BERT caches are installed. Phase 2 adds
    # those of Tasks 3, 6 and 7: training (att_loss, tau), the cross-dataset evaluation, the presets with the matrix,
    # the lambda selection and the notebook helpers; the matrix tests read the committed R0 and R1 results. The bias
    # tests check the bias step of every 2-class run under the notebooks' scipy and scikit-learn.
    assert set(packager.TEST_FILES) == {"tests/conftest.py", "tests/_data_requirements.py", "tests/test_models.py",
                                        "tests/test_losses.py", "tests/test_batching.py", "tests/test_gt_attention.py",
                                        "tests/test_explain_eraser.py", "tests/test_train.py",
                                        "tests/test_crossdata.py", "tests/test_cli_matrix_report.py",
                                        "tests/test_selection.py", "tests/test_kaggle_r2.py", "tests/test_bias.py"}
    assert set(packager.TEST_DIRS) == {"tests/_original", "results/r0", "results/r1"}


def test_the_record_fields_and_labels_are_those_of_the_aligned_cache():
    from hxrepro.data.align import AlignedPost
    from hxrepro.data.batching import LABELS

    assert packager.CACHE_FIELDS == {f.name for f in fields(AlignedPost)}
    assert packager.CACHE_LABELS == {"label3": set(LABELS[3]), "label2": set(LABELS[2])}


def test_a_tree_with_uncommitted_tracked_changes_is_refused_unless_allowed(git_repo, tmp_path, registered):
    repo, cache = _checkout(git_repo), registered(_caches(tmp_path / "cache", [RECORD]))
    (repo / "scripts" / "run_matrix.py").write_bytes(b"changed\n")
    with pytest.raises(packager.DirtyTreeError, match="--allow-dirty"):
        packager.build_zip(tmp_path / "refused.zip", repo, cache_dir=cache)
    assert not (tmp_path / "refused.zip").exists()
    packager.build_zip(tmp_path / "allowed.zip", repo, cache_dir=cache, allow_dirty=True)
    with zipfile.ZipFile(tmp_path / "allowed.zip") as zf:
        info = json.loads(zf.read("BUNDLE_INFO.json"))
        assert zf.read("scripts/run_matrix.py") == b"changed\n"  # the files as they are, said to be dirty
    assert (info["git_commit"], info["dirty"]) == (_git(repo, "rev-parse", "HEAD").strip(), True)
    assert info["cache_sha256"]["bert"] == json.loads((cache / "aligned_bert.report.json").read_text())["cache_sha256"]


def test_untracked_files_never_ship(git_repo, tmp_path, registered):
    repo, cache = _checkout(git_repo), registered(_caches(tmp_path / "cache", [RECORD]))
    (repo / "scripts" / "scratch.py").write_text("not committed\n", encoding="utf8")
    packager.build_zip(tmp_path / "bundle.zip", repo, cache_dir=cache)  # an untracked file does not make it dirty
    with zipfile.ZipFile(tmp_path / "bundle.zip") as zf:
        assert "scripts/scratch.py" not in zf.namelist() and "scripts/run_matrix.py" in zf.namelist()
        assert json.loads(zf.read("BUNDLE_INFO.json"))["dirty"] is False


@pytest.mark.parametrize("change, problem", [
    ({"text": "SECRET WORDS"}, "fields"),  # made-up words: the refusal must not repeat them
    ({"tokens": ["SECRET", "WORDS"]}, "token ids"),
    ({"label3": "SECRET"}, "label3"),
    ({"masks": [[0, 2, 0], [0, 1, 0], [0, 0, 0]]}, "masks"),
])
def test_a_cache_record_holding_anything_but_ids_masks_and_labels_is_refused(git_repo, tmp_path, change, problem):
    repo = _checkout(git_repo)
    cache = _caches(tmp_path / "cache", [RECORD, {**RECORD, "post_id": "2_twitter", **change}])
    with pytest.raises(ValueError, match=problem) as refused:
        packager.build_zip(tmp_path / "bundle.zip", repo, cache_dir=cache)
    assert "2_twitter" in str(refused.value) and "SECRET" not in str(refused.value)
    assert not (tmp_path / "bundle.zip").exists()


def test_a_cache_that_differs_from_its_report_is_refused(git_repo, tmp_path, registered):
    # Davidson's made-up files are the registered ones, so that only the check of HateXplain's cache can refuse
    repo, cache = _checkout(git_repo), registered(_caches(tmp_path / "cache", [RECORD], cache_sha256="0" * 64))
    with pytest.raises(ValueError, match=r"aligned_bert\.jsonl\.gz: the content's SHA-256 is not the cache_sha256 of "
                                         r"its report"):
        packager.build_zip(tmp_path / "bundle.zip", repo, cache_dir=cache)


def test_davidsons_files_ship_under_data_as_the_data_directory_holds_them(git_repo, tmp_path, registered):
    repo, cache = _checkout(git_repo), registered(_caches(tmp_path / "cache", [RECORD]))
    packager.build_zip(tmp_path / "bundle.zip", repo, cache_dir=cache)
    with zipfile.ZipFile(tmp_path / "bundle.zip") as zf:
        assert {name: zf.read(name) for name in DAVIDSON_SHIPPED} == {
            name: (tmp_path / name.removeprefix("data/")).read_bytes() for name in DAVIDSON_SHIPPED}
        assert "results/r0/result.json" in zf.namelist()


def test_the_committed_results_ship_their_json_files_only(git_repo, tmp_path, registered):
    repo = _checkout(git_repo, {"results/r0/notes.md": "# notes\n",  # committed beside the results: never shipped
                                "results/r1/birnn_attn_3c_lam0_s42/explanations_top5.jsonl.gz": "an archive\n",
                                "results/r1/birnn_attn_3c_lam0_s42/test_predictions.jsonl": "{}\n"})
    cache = registered(_caches(tmp_path / "cache", [RECORD]))
    packager.build_zip(tmp_path / "bundle.zip", repo, cache_dir=cache)
    with zipfile.ZipFile(tmp_path / "bundle.zip") as zf:
        assert sorted(name for name in zf.namelist() if name.startswith("results/")) == [
            "results/r0/result.json", "results/r1/birnn_attn_3c_lam0_s42/result.json"]


@pytest.mark.parametrize("parts, named", [
    ((), ("divisions_sha256", "cache_sha256", "divisions.json")),  # another split, hence another cache
    (("cache",), ("divisions_sha256", "divisions.json")),
    (("divisions",), ("cache_sha256",)),
])
def test_a_davidson_split_or_cache_other_than_the_registered_one_is_refused(git_repo, tmp_path, registered, parts,
                                                                           named):
    # the GPU runs are scored on Davidson once, so the bundle ships the registered split and BERT cache only
    repo, cache = _checkout(git_repo), registered(_caches(tmp_path / "cache", [RECORD]), parts)
    with pytest.raises(ValueError, match="registered") as refused:
        packager.build_zip(tmp_path / "bundle.zip", repo, cache_dir=cache)
    for name in named:
        assert name in str(refused.value), name
    # the safe rebuild in the bundle's data directory, which replaces them by the registered ones
    assert f"Rebuild them from the pinned CSV with `{davidson.build_command(cache)}`; " in str(refused.value)
    assert not (tmp_path / "bundle.zip").exists()


def test_the_registered_split_is_checked_on_the_file_as_well_as_on_its_report(registered, tmp_path):
    cache = registered(_caches(tmp_path / "cache", [RECORD]))
    report = (cache / "davidson_bert.report.json").read_bytes()
    divisions = (tmp_path / "davidson" / "divisions.json").read_bytes()
    packager.check_registered_davidson(report, divisions)  # the registered ones: nothing raised
    with pytest.raises(ValueError, match="SHA-256 of divisions.json"):
        packager.check_registered_davidson(report, divisions + b"\n")


@pytest.mark.parametrize("change, problem", [
    ({"text": "SECRET WORDS"}, "fields"),  # made-up words: the refusal must not repeat them
    ({"tokens": ["SECRET", "WORDS"]}, "token ids"),
    ({"label3": "SECRET"}, "label3"),
    ({"masks": [[0, 2, 0], [0, 0, 0], [0, 0, 0]]}, "masks"),
])
def test_a_davidson_record_holding_anything_but_ids_masks_and_labels_is_refused(git_repo, tmp_path, change, problem):
    repo = _checkout(git_repo)
    cache = _caches(tmp_path / "cache", [RECORD], tweets=[TWEET, {**TWEET, "post_id": "davidson_7", **change}])
    with pytest.raises(ValueError, match=problem) as refused:
        packager.build_zip(tmp_path / "bundle.zip", repo, cache_dir=cache)
    assert "davidson_bert" in str(refused.value) and "davidson_7" in str(refused.value)
    assert "SECRET" not in str(refused.value) and not (tmp_path / "bundle.zip").exists()


@pytest.mark.parametrize("split_file, problem", [
    ({"train": [], "val": [], "test": ["SECRET WORDS"]}, "entry 0 of its test split is not a post id"),
    ({"train": ["davidson_0"], "val": [], "test": []}, "entry 0 of its train split is not a post id"),  # a test tweet
    ({"train": [], "test": ["davidson_0"]}, "splits"),
    ({"train": [], "val": [], "test": "davidson_0"}, "not a list"),
])
def test_davidsons_split_must_list_post_ids_of_its_cache_only(git_repo, tmp_path, split_file, problem):
    repo, cache = _checkout(git_repo), _caches(tmp_path / "cache", [RECORD], divisions=split_file)
    with pytest.raises(ValueError, match=problem) as refused:
        packager.build_zip(tmp_path / "bundle.zip", repo, cache_dir=cache)
    assert "divisions.json" in str(refused.value) and "SECRET" not in str(refused.value)
    assert not (tmp_path / "bundle.zip").exists()


def test_davidsons_split_must_be_the_one_its_cache_was_built_with(git_repo, tmp_path, registered):
    # Davidson's cache and report are the registered ones and only the split file differs from the one they were
    # built with: check_registered_davidson refuses it too (its hash is not the registered one), so the match is
    # check_divisions's own wording, which names the cache's report
    repo, cache = _checkout(git_repo), registered(_caches(tmp_path / "cache", [RECORD]))
    (tmp_path / "davidson" / "divisions.json").write_text('{"train": [], "val": [], "test": []}\n', encoding="utf8")
    with pytest.raises(ValueError, match=r"divisions\.json: its SHA-256 is not the divisions_sha256 of the report of "
                                         r"the Davidson cache"):
        packager.build_zip(tmp_path / "bundle.zip", repo, cache_dir=cache)


@pytest.mark.parametrize("missing", ["cache/davidson_bert.jsonl.gz", "cache/davidson_bert.report.json",
                                     "davidson/divisions.json"])
def test_a_bundle_without_davidsons_files_says_how_to_build_them(git_repo, tmp_path, missing):
    repo, cache = _checkout(git_repo), _caches(tmp_path / "cache", [RECORD])
    (tmp_path / missing).unlink()
    with pytest.raises(FileNotFoundError) as refused:  # the safe rebuild in the data directory of the caches
        packager.build_zip(tmp_path / "bundle.zip", repo, cache_dir=cache)
    assert str(refused.value) == f"{tmp_path / missing} not found: run `{davidson.build_command(cache)}`"
    assert not (tmp_path / "bundle.zip").exists()


@pytest.mark.parametrize("missing", ["shipped/davidson_bert.jsonl.gz", "davidson/divisions.json", None])
def test_every_hint_of_a_bundle_build_names_the_cache_folder_it_was_given(git_repo, tmp_path, missing):
    # a cache folder not named cache, its split in the data directory beside it: a missing cache or split, or (None)
    # files that are not the registered ones, are rebuilt in that folder
    repo, cache = _checkout(git_repo), _caches(tmp_path / "shipped", [RECORD])
    if missing:
        (tmp_path / missing).unlink()
    with pytest.raises((FileNotFoundError, ValueError)) as refused:
        packager.build_zip(tmp_path / "bundle.zip", repo, cache_dir=cache)
    assert f"`{davidson.build_command(cache)}`" in str(refused.value)
    if missing:
        assert str(refused.value) == f"{tmp_path / missing} not found: run `{davidson.build_command(cache)}`"
    assert not (tmp_path / "bundle.zip").exists()


def test_main_reports_a_dirty_tree_without_a_traceback(git_repo, tmp_path, monkeypatch, capsys, registered):
    repo, cache = _checkout(git_repo), registered(_caches(tmp_path / "cache", [RECORD]))
    (repo / "README.md").write_text("edited\n", encoding="utf8")
    monkeypatch.setattr(packager, "REPO", repo)
    monkeypatch.setattr(paths, "cache_dir", lambda: cache)
    assert packager.main(["--out", str(tmp_path / "bundle.zip")]) == 1
    assert "--allow-dirty" in capsys.readouterr().err and not (tmp_path / "bundle.zip").exists()
    assert packager.main(["--out", str(tmp_path / "bundle.zip"), "--allow-dirty"]) == 0
    assert "(dirty)" in capsys.readouterr().out


@pytest.mark.parametrize("holds_history", [False, True])
def test_main_outside_a_git_checkout_says_how_to_make_one_without_a_traceback(tmp_path, monkeypatch, capsys,
                                                                             holds_history):
    # The submitted code/ is a git archive, without .git (ruling RL-4): git clone the history.bundle it may hold, or
    # else make the folder a checkout of its own. Whatever the machine's git: git_state gives None outside a checkout
    # and without the program alike, and which finds git here; a missing program is the next test's case.
    code = tmp_path / "code"
    code.mkdir()
    if holds_history:
        (code / "history.bundle").write_bytes(b"# v2 git bundle\n")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))  # git looks no higher than tmp_path
    monkeypatch.setattr(packager, "REPO", code)
    monkeypatch.setattr(shutil, "which", lambda name: "git")  # git on PATH, wherever this test runs
    out = tmp_path / "out" / "hxrepro_kaggle.zip"
    assert packager.main(["--out", str(out)]) == 1
    printed, err = capsys.readouterr()
    assert printed == "" and err.endswith("\n") and err.count("\n") == 1, err
    assert err.startswith(f"package_for_kaggle: error: {code} is not the top of a git checkout, and the bundle names "
                          "the commit it is built from: ")
    if holds_history:
        assert f'git clone "{code / "history.bundle"}" <new folder>' in err and "git init" not in err
    else:
        assert "git init, git add -A, git commit" in err and "git clone" not in err
    assert not (tmp_path / "out").exists()


def test_a_missing_git_program_is_named_not_reported_as_a_folder_that_is_no_checkout(tmp_path, monkeypatch, capsys):
    code = tmp_path / "code"
    code.mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    monkeypatch.setattr(packager, "REPO", code)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert packager.main(["--out", str(tmp_path / "out" / "hxrepro_kaggle.zip")]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "git program" in err and "not the top of a git checkout" not in err, err


def test_the_history_bundle_has_one_name_in_both_packaging_tools():
    spec = importlib.util.spec_from_file_location("_package_submission_for_a_test",
                                                  REPO / "scripts" / "package_submission.py")
    submission = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(submission)
    assert packager.HISTORY_BUNDLE == submission.BUNDLE_FILE


# --- the notebook --------------------------------------------------------------------------------------

PARAMETERS = ("SEEDS", "INPUT", "WORK", "CODE", "DATA", "RUNS", "SMOKE", "RESULTS")


def _cells():
    """The source of every cell of the notebook (all code cells, with ids, nbformat 4.5)."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf8"))
    assert (nb["nbformat"], nb["nbformat_minor"]) == (4, 5)
    assert all(cell["cell_type"] == "code" and cell["id"] for cell in nb["cells"])
    return ["".join(cell["source"]) for cell in nb["cells"]]


def test_the_first_cell_holds_the_parameters():
    namespace = {}
    exec(_cells()[0], namespace)
    parameters = {name: value for name, value in namespace.items() if name != "__builtins__"}
    assert set(parameters) == set(PARAMETERS) and parameters["SEEDS"] == [42]
    assert all(parameters[name].startswith("/kaggle/") for name in PARAMETERS if name != "SEEDS")
    assert parameters["RESULTS"] == "/kaggle/working/r2_results_s42.zip"


def test_every_step_stands_alone_and_fails_loudly():
    for number, cell in enumerate(_cells()[1:], 2):
        tree = ast.parse(cell)  # plain Python: no `!command`, which goes on when the command fails
        assert "kaggle_r2 as k" in cell and "chdir" not in cell, number
        # each step imports what it uses again and reads only the parameters, so a restarted kernel stops it
        defined = set(PARAMETERS) | set(dir(builtins))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                defined |= {alias.asname or alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                defined.add(node.id)
        used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
        assert used <= defined, (number, used - defined)
        # every path is absolute: an f-string that starts from a parameter, never a relative literal
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr) and any(isinstance(part, ast.Constant) and "/" in part.value
                                                       for part in node.values):
                assert isinstance(node.values[0], ast.FormattedValue), (number, ast.unparse(node))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "/" in node.value:
                assert any(node in parent.values for parent in ast.walk(tree) if isinstance(parent, ast.JoinedStr)), (
                    number, node.value)


def test_the_steps_install_check_run_and_pack_in_order():
    cells = _cells()
    assert len(cells) == 6
    assert "k.install_bundle(INPUT, CODE)" in cells[1]
    assert "k.install_data(CODE, DATA)" in cells[2]
    assert "k.preflight(CODE, DATA, SMOKE)" in cells[3]
    matrix_step = ast.parse(cells[4]).body[-1]  # the results are packed whatever the matrix does
    assert isinstance(matrix_step, ast.Try)
    assert [ast.unparse(node) for node in matrix_step.body] == ["k.run_matrix(CODE, DATA, RUNS, SEEDS)"]
    assert [ast.unparse(node) for node in matrix_step.finalbody] == ["k.pack_results(CODE, DATA, RUNS, SEEDS, RESULTS)"]
    assert ast.unparse(ast.parse(cells[5]).body[-1]) == "k.pack_results(CODE, DATA, RUNS, SEEDS, RESULTS)"


def _find(input_root):
    """Cell 2 up to the installation, as written in the notebook, in a new Python process whose ``INPUT`` is
    ``input_root``; then it prints where the helpers came from and what ``locate_bundle`` finds."""
    finder = _cells()[1].split("k.install_bundle")[0]
    code = f"INPUT = {str(input_root)!r}\n{finder}\nprint(k.__file__)\nprint(k.locate_bundle(INPUT))"
    return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)


@NEEDS_CACHES
@pytest.mark.git
def test_the_notebook_finds_its_helpers_in_either_layout_of_the_dataset(bundle, tmp_path):
    # on an input folder that holds the real bundle, kept as a zip or unpacked
    zipped = tmp_path / "zipped" / "my-dataset" / "hxrepro_kaggle.zip"
    zipped.parent.mkdir(parents=True)
    shutil.copyfile(bundle, zipped)
    unpacked = tmp_path / "unpacked" / "my-dataset"
    with zipfile.ZipFile(bundle) as zf:
        zf.extractall(unpacked)
    for input_root, expected in ((zipped.parents[1], zipped), (unpacked.parent, unpacked)):
        done = _find(input_root)
        assert done.returncode == 0, done.stderr
        assert done.stdout.splitlines()[-1] == str(expected)


def _bundle(path, current=True):
    """A made-up bundle at ``path``: a zip if its name ends in .zip, else the folder Kaggle unpacks one to. A current
    bundle holds BUNDLE_INFO.json and the notebook's helpers; one built before them holds neither."""
    files = {"pyproject.toml": "", "scripts/run_matrix.py": ""}
    if current:
        files.update({"BUNDLE_INFO.json": "{}",
                      "scripts/kaggle_r2.py": (REPO / "scripts" / "kaggle_r2.py").read_text(encoding="utf8")})
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "w") as zf:
            for name, text in files.items():
                zf.writestr(name, text)
    else:
        for name, text in files.items():
            (path / name).parent.mkdir(parents=True, exist_ok=True)
            (path / name).write_bytes(text.encode("utf8"))
    return path


@pytest.mark.parametrize("old, current", [("a", "b"), ("b", "a")])  # either glob order
@pytest.mark.parametrize("layout", ["hxrepro_kaggle.zip", "hxrepro_kaggle"])
def test_cell_2_takes_its_helpers_from_the_bundle_that_holds_bundle_info(tmp_path, old, current, layout):
    _bundle(tmp_path / old / "hxrepro_kaggle.zip", current=False)  # built before BUNDLE_INFO.json: not counted
    bundle = _bundle(tmp_path / current / layout)
    done = _find(tmp_path)
    assert done.returncode == 0, done.stderr
    helpers, located = done.stdout.splitlines()
    assert helpers.startswith(str(bundle)) and located == str(bundle)


@pytest.mark.parametrize("old", [None, "hxrepro_kaggle.zip", "hxrepro_kaggle"])
def test_cell_2_without_a_current_bundle_says_to_rebuild_it(tmp_path, old):
    (tmp_path / "dataset").mkdir()
    if old:
        _bundle(tmp_path / "dataset" / old, current=False)
    done = _find(tmp_path)
    assert done.returncode == 1 and "ModuleNotFoundError" not in done.stderr
    assert "FileNotFoundError" in done.stderr and "rebuild it with scripts/package_for_kaggle.py" in done.stderr


def test_cell_2_stops_listing_several_current_bundles(tmp_path):
    old = _bundle(tmp_path / "a" / "hxrepro_kaggle.zip", current=False)  # first in glob order, not counted
    zipped, unpacked = _bundle(tmp_path / "b" / "hxrepro_kaggle.zip"), _bundle(tmp_path / "c" / "hxrepro_kaggle")
    done = _find(tmp_path)
    assert done.returncode == 1 and "RuntimeError" in done.stderr and "2 code bundles" in done.stderr
    assert str(zipped) in done.stderr and str(unpacked) in done.stderr and str(old) not in done.stderr
