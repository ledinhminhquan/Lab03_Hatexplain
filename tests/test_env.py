import os
import re

import pytest


def test_oracle_imports_work_under_any_pytest_launcher():
    # A console-script pytest starts without the repo root on sys.path, so `tests._original` may resolve
    # to another `tests` package; the oracles are imported as `_original`, from tests/ on pytest's pythonpath.
    from hxrepro.paths import REPO_ROOT

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf8")
    assert re.search(r'^pythonpath = \["tests"\]$', pyproject, re.M)
    offenders = [path.name for path in (REPO_ROOT / "tests").rglob("*.py")
                 if re.search(r"^\s*(from|import)\s+tests\b", path.read_text(encoding="utf8"), re.M)]
    assert not offenders


def test_data_requirements_of_a_partial_download(tmp_path, monkeypatch):
    # what conftest checks before it runs a data-marked test, so that the test skips instead of failing
    from _data_requirements import missing_data

    def unmet(*needs):
        return [line.split(":")[0] for line in missing_data(needs)]

    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    assert unmet("dataset") == ["dataset"]  # nothing downloaded yet
    (tmp_path / "hatexplain").mkdir()
    for name in ("dataset.json", "post_id_divisions.json"):
        (tmp_path / "hatexplain" / name).write_text("{}", encoding="utf8")
    assert missing_data(["dataset"]) == []
    # `hx data` stopped after the download, and `--glove` never ran
    assert unmet("dataset", "word_cache", "bert_cache", "glove") == ["word_cache", "bert_cache", "glove"]
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "aligned_word.jsonl.gz").write_bytes(b"")
    assert unmet("word_cache") == ["word_cache"]  # train.prepare also reads the cache's report
    (tmp_path / "cache" / "aligned_word.report.json").write_text("{}", encoding="utf8")
    assert unmet("dataset", "word_cache", "bert_cache") == ["bert_cache"]
    (tmp_path / "glove").mkdir()
    (tmp_path / "glove" / "glove840b_subset.npz").write_bytes(b"")
    assert unmet("glove") == []  # the subset cache of the training words stands in for the zip
    with pytest.raises(ValueError, match="unknown data requirements"):
        missing_data(["gloves"])


def test_imports():
    import torch, transformers, sklearn, ekphrasis  # noqa: F401


def test_hx_data_dir_redirects_the_data_and_cache_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    from hxrepro import paths

    assert paths.data_dir() == tmp_path
    assert paths.cache_dir() == tmp_path / "cache"


def test_third_party_metrics_present():
    from hxrepro import paths

    assert (paths.third_party_dir() / "eraserbenchmark/rationale_benchmark/metrics.py").exists()


def test_hf_home_defaults_under_the_data_dir(monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    # setenv first so monkeypatch records the original state and restores it on teardown
    for name in ("HF_HUB_DISABLE_SYMLINKS_WARNING", "DISABLE_SAFETENSORS_CONVERSION"):
        monkeypatch.setenv(name, "0")
        monkeypatch.delenv(name, raising=False)
    from hxrepro import paths

    paths.ensure_hf_home()
    assert os.environ["HF_HOME"].startswith(str(paths.data_dir()))
    assert os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] == "1"
    # no background thread converting a .bin checkpoint fetches a safetensors copy from a bot pull request
    assert os.environ["DISABLE_SAFETENSORS_CONVERSION"] == "1"


def test_hf_home_respects_existing(monkeypatch):
    monkeypatch.setenv("HF_HOME", "somewhere")
    from hxrepro import paths

    paths.ensure_hf_home()
    assert os.environ["HF_HOME"] == "somewhere"


def test_hf_home_set_before_huggingface_hub_import():
    # huggingface_hub fixes its cache paths when first imported (test_imports above
    # imports transformers), so HF_HOME must already be set by then; otherwise models
    # are fetched again into ~/.cache/huggingface.
    import huggingface_hub.constants as hub

    assert "HF_HOME" in os.environ
    assert hub.HF_HOME == os.path.expandvars(os.path.expanduser(os.environ["HF_HOME"]))


def test_runs_results_dirs_under_repo():
    from hxrepro import paths

    assert paths.runs_dir() == paths.REPO_ROOT / "runs"
    assert paths.results_dir() == paths.REPO_ROOT / "results"
    assert paths.third_party_dir() == paths.REPO_ROOT / "third_party" / "HateXplain"


def test_write_atomic_replaces_the_whole_file(tmp_path):
    from hxrepro import paths

    target = tmp_path / "scores.json"
    target.write_bytes(b"old content")
    paths.write_atomic(target, b"new\n")
    assert target.read_bytes() == b"new\n"
    assert list(tmp_path.iterdir()) == [target]  # no temporary file left


def test_write_atomic_with_writes_beside_the_target_and_keeps_it_when_writing_fails(tmp_path):
    from hxrepro import paths

    target = tmp_path / "model.pt"
    written_to = []

    def write(tmp):
        written_to.append(tmp)
        tmp.write_bytes(b"first")

    paths.write_atomic_with(target, write)
    (tmp,) = written_to  # a temporary file beside the target, named after it
    assert tmp.parent == tmp_path and tmp.name.startswith("model.pt.") and tmp.suffix == ".part"
    assert target.read_bytes() == b"first"

    def interrupted(tmp):
        tmp.write_bytes(b"half")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        paths.write_atomic_with(target, interrupted)
    assert target.read_bytes() == b"first"  # the old file stays whole
    assert list(tmp_path.iterdir()) == [target]  # and the temporary file is gone


def test_two_writers_of_one_file_never_share_a_temporary_file(tmp_path):
    from hxrepro import paths

    target = tmp_path / "result.json"
    temporaries = []

    def second(tmp):
        temporaries.append(tmp)
        tmp.write_text("second, whole\n", encoding="utf8")

    def first(tmp):  # another writer (e.g. a second process) writes the same file while this one is half done
        temporaries.append(tmp)
        tmp.write_text("first, ", encoding="utf8")
        paths.write_atomic_with(target, second)
        with tmp.open("a", encoding="utf8") as fh:
            fh.write("whole\n")

    paths.write_atomic_with(target, first)
    assert temporaries[0] != temporaries[1] and {t.parent for t in temporaries} == {tmp_path}
    assert target.read_text(encoding="utf8") == "first, whole\n"  # the last rename wins, with a whole file
    assert list(tmp_path.iterdir()) == [target]
