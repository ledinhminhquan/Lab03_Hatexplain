"""The helpers of the Kaggle R2 notebook (scripts/kaggle_r2.py): bundle, shell steps, data, preflight, packing; and,
since the notebooks' preflight runs this file, the one helper of the Colab notebook (scripts/colab_gpu.py) that only
Linux can test: whether the matrix that wrote a lock still runs."""
import codecs
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from hxrepro import paths, selection
from hxrepro.cli import build_parser
from hxrepro.config import load_config
from hxrepro.data.download import SHA256

REPO = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


k = _load("kaggle_r2")
matrix = _load("run_matrix")


def _python(code):
    """A command running ``code`` in this Python."""
    return [sys.executable, "-c", code]


# --- shell steps ---------------------------------------------------------------------------------------

def test_run_echoes_the_output_of_a_step_that_succeeds(capsys, tmp_path):
    k.run(_python("import os, sys; print('out', os.environ['HX_DATA_DIR']); print('err', file=sys.stderr)"),
          data_dir=tmp_path)
    printed = capsys.readouterr().out
    assert f"out {tmp_path}" in printed and "err" in printed  # stderr too, and HX_DATA_DIR is the data dir given


def test_run_raises_with_the_exit_code_and_the_last_lines(capsys):
    with pytest.raises(k.CommandFailed) as failed:
        k.run(_python("import sys\nfor i in range(60): print('line', i)\nsys.exit(3)"), tail_lines=5)
    assert failed.value.returncode == 3 and failed.value.tail == [f"line {i}" for i in range(55, 60)]
    assert "exit code 3" in str(failed.value) and "line 59" in str(failed.value) and "line 54" not in str(failed.value)
    assert "line 0" in capsys.readouterr().out  # every line was shown while the step ran


def _conflicting_runs(runs_dir, seeds):
    """A finished run of another configuration in the directory of every r2 run of ``seeds``: the matrix records
    each as a failed step and trains nothing."""
    for cfg in matrix.plan("r2", seeds):
        (runs_dir / cfg.run_id).mkdir(parents=True)
        result = {"run_id": cfg.run_id, "config": asdict(replace(cfg, epochs=1)), "test": {}}
        (runs_dir / cfg.run_id / "result.json").write_text(json.dumps(result), encoding="utf8")


def _matrix_step(data, runs, out_zip):
    """The matrix step of the notebook (cell 5, whose form test_package.py pins) for seed 42, with this repository's
    code; returns what ``run_matrix`` returns."""
    try:
        return k.run_matrix(REPO, data, runs, [42])
    finally:
        k.pack_results(REPO, data, runs, [42], out_zip)


def test_failed_runs_are_packed_and_named_and_the_notebook_goes_on(tmp_path, capsys):
    runs, out = tmp_path / "runs", tmp_path / "r2_results_s42.zip"
    _conflicting_runs(runs, [42])
    summary = _matrix_step(tmp_path / "data", runs, out)  # exit code 1 (6 failed steps): nothing raised
    planned = [cfg.run_id for cfg in matrix.plan("r2", [42])]
    assert summary[0] == "6 runs, 6 failed steps"
    assert [line.split()[:3] for line in summary[1:]] == [[run_id, "train", "RunConflict:"] for run_id in planned]
    failed = zipfile.ZipFile(out).read(f"r2_results_s42/{k.FAILED_RUNS}").decode("utf8").splitlines()
    assert failed == [*k.FAILED_RUNS_HEADER, *summary]  # run id, step, error type and message of each, no more
    printed = capsys.readouterr().out
    banner = printed[printed.rindex("FAILED RUNS:"):].splitlines()  # after the checklist
    assert banner[0] == f"FAILED RUNS: {', '.join(planned)}" and banner[1:-2] == failed
    assert banner[-2].startswith(f"Packed as r2_results_s42/{k.FAILED_RUNS} in {out}") and set(banner[-1]) == {"="}


def test_a_locked_runs_directory_stops_the_notebook_with_exit_code_2(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "r2_results_s42.zip"
    runs.mkdir()
    (runs / ".matrix.lock").write_text("pid 4242\n", encoding="utf8")  # left by a matrix killed hard
    (runs / k.FAILED_RUNS).write_text("left by an earlier matrix\n", encoding="utf8")
    with pytest.raises(k.CommandFailed) as failed:
        _matrix_step(tmp_path / "data", runs, out)
    assert failed.value.returncode == 2
    assert any("another run matrix is working" in line and ".matrix.lock" in line for line in failed.value.tail)
    assert not (runs / k.FAILED_RUNS).exists()  # it described an earlier matrix
    assert f"r2_results_s42/{k.FAILED_RUNS}" not in zipfile.ZipFile(out).namelist()  # packed before the error


def test_exit_code_1_without_the_matrix_summary_stops_the_notebook(tmp_path):
    code = tmp_path / "code"
    shutil.copytree(REPO / "scripts", code / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    with pytest.raises(k.CommandFailed) as failed:  # no configs/: the matrix stops before its first run
        k.run_matrix(code, tmp_path / "data", tmp_path / "runs", [42])
    assert failed.value.returncode == 1 and not (tmp_path / "runs" / k.FAILED_RUNS).exists()


def test_the_banner_names_every_run_of_failed_runs_txt(tmp_path, capsys):
    runs, out = tmp_path / "runs", tmp_path / "r2_results_s42.zip"
    summary = ["6 runs, 2 failed steps", "  bert_3c_lam0_s42  explain  ValueError: a message", "on two lines",
               "  bert_2c_lam0_s42  bias  KeyError: 'x'"]
    _folder(runs, {k.FAILED_RUNS: "\n".join([*k.FAILED_RUNS_HEADER, *summary]) + "\n"})
    k.pack_results(REPO, tmp_path / "data", runs, [42], out)
    printed = capsys.readouterr().out
    assert "\nFAILED RUNS: bert_3c_lam0_s42, bert_2c_lam0_s42\n" in printed
    assert f"  r2_results_s42/{k.FAILED_RUNS}: packed" in printed.splitlines()


def test_the_banner_names_a_run_whose_cross_evaluation_failed(tmp_path, capsys):
    runs, out = tmp_path / "runs", tmp_path / "gpu_results_opt2_bert.zip"
    summary = ["6 runs, 2 failed steps", "  bert_hatexplain_3c_lam100_s42_ce_tau0.2  crosseval  FileNotFoundError: x",
               "  bert_hatexplain_2c_lam100_s42_ce_tau0.2  bias  KeyError: 'y'"]
    _folder(runs, {k.FAILED_RUNS: "\n".join([*k.FAILED_RUNS_HEADER, *summary]) + "\n"})
    k.pack_results(REPO, tmp_path / "data", runs, [42], out, preset="opt2_bert")
    printed = capsys.readouterr().out
    assert ("\nFAILED RUNS: bert_hatexplain_3c_lam100_s42_ce_tau0.2, bert_hatexplain_2c_lam100_s42_ce_tau0.2\n"
            in printed)


def test_the_matrix_and_smoke_commands_are_valid_commands(tmp_path, capsys):
    command = k.matrix_command(REPO, tmp_path / "runs", [42, 43])
    assert command[:2] == [sys.executable, str(REPO / "scripts" / "run_matrix.py")]
    assert matrix.main([*command[2:], "--dry-run"]) == 0
    assert "12 runs, 12 to train, 0 in conflict" in capsys.readouterr().out
    train, explain = k.smoke_commands(REPO, tmp_path / "smoke")
    args = build_parser().parse_args(train[3:])
    assert train[:3] == explain[:3] == [sys.executable, "-m", "hxrepro.cli"]
    assert (args.command, Path(args.config), args.limit, args.epochs, args.force) == (
        "train", REPO / "configs" / "bert_hatexplain.yaml", 32, 1, True)
    assert Path(args.out).parent == tmp_path / "smoke" and Path(args.config).is_file()
    assert Path(build_parser().parse_args(explain[3:]).run) == Path(args.out)


def test_print_versions_shows_the_libraries_and_needs_a_gpu(capsys):
    import torch

    k.print_versions(require_cuda=False)
    printed = capsys.readouterr().out
    for name in ("python", "torch", "transformers", "tokenizers", "numpy", "scipy", "pandas", "scikit-learn"):
        assert f"\n{name} " in printed, name
    assert f"\ntorch cuda {torch.version.cuda}\n" in printed  # the CUDA version torch was built with (None on CPU)
    assert "\ncuda device: " in printed
    if torch.cuda.is_available():
        k.print_versions()
    else:
        with pytest.raises(k.CommandFailed, match="no CUDA device"):
            k.print_versions()


# --- the bundle ----------------------------------------------------------------------------------------

INFO = {"git_commit": "0123abcd", "dirty": False, "built_at": "2026-11-15T00:00:00Z",
        "cache_sha256": {"word": "w" * 64, "bert": "b" * 64}}


def _bundle_files(info=INFO):
    return {"BUNDLE_INFO.json": json.dumps(info), "pyproject.toml": "[project]\n", "src/hxrepro/__init__.py": "",
            "scripts/kaggle_r2.py": "# helper\n"}


def _zip(path, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)
    return path


def _folder(path, files):
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_bytes(text.encode("utf8"))
    return path


def test_the_bundle_is_found_as_a_zip_or_as_the_folder_kaggle_unpacked(tmp_path):
    zipped = _zip(tmp_path / "zip" / "my-dataset" / "hxrepro_kaggle.zip", _bundle_files())
    assert k.locate_bundle(tmp_path / "zip") == zipped
    unpacked = _folder(tmp_path / "folder" / "my-dataset" / "hxrepro_kaggle", _bundle_files())
    assert k.locate_bundle(tmp_path / "folder") == unpacked


def test_no_bundle_or_several_bundles_stop_with_the_layouts_named(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="hxrepro_kaggle.zip.*BUNDLE_INFO.json"):
        k.locate_bundle(tmp_path / "empty")
    old = _zip(tmp_path / "old" / "hxrepro_kaggle.zip", {"pyproject.toml": ""})  # built before BUNDLE_INFO.json
    with pytest.raises(FileNotFoundError, match="rebuild") as missing:
        k.locate_bundle(tmp_path / "old")
    assert str(old) in str(missing.value)
    _zip(tmp_path / "two" / "a" / "hxrepro_kaggle.zip", _bundle_files())
    _folder(tmp_path / "two" / "b", _bundle_files())
    with pytest.raises(RuntimeError, match="2 code bundles"):
        k.locate_bundle(tmp_path / "two")


@pytest.mark.parametrize("layout", ["zip", "folder"])
def test_the_bundle_is_copied_into_a_fresh_code_folder(tmp_path, layout, capsys):
    files = _bundle_files()
    make = _zip if layout == "zip" else _folder
    bundle = make(tmp_path / "input" / ("hxrepro_kaggle.zip" if layout == "zip" else "unpacked"), files)
    code = tmp_path / "working" / "hxrepro"
    _folder(code, {**_bundle_files(), "stale.py": "from an earlier copy\n"})
    assert k.copy_bundle(bundle, code) == INFO
    assert sorted(p.relative_to(code).as_posix() for p in code.rglob("*") if p.is_file()) == sorted(files)
    assert "commit 0123abcd" in capsys.readouterr().out


def test_a_folder_that_is_no_copy_of_the_bundle_is_never_replaced(tmp_path):
    bundle = _zip(tmp_path / "input" / "hxrepro_kaggle.zip", _bundle_files())
    precious = _folder(tmp_path / "working", {"runs/bert_3c_lam0_s42/result.json": "{}"})
    with pytest.raises(RuntimeError, match="no copy of the bundle"):
        k.copy_bundle(bundle, precious)
    assert (precious / "runs" / "bert_3c_lam0_s42" / "result.json").exists()


# --- data ----------------------------------------------------------------------------------------------

def _install_cache(data_dir, content):
    """An installed BERT cache of ``content`` with a report that says so; returns its cache_sha256."""
    cache = data_dir / "cache"
    cache.mkdir(parents=True)
    (cache / "aligned_bert.jsonl.gz").write_bytes(gzip.compress(content, mtime=0))
    digest = hashlib.sha256(content).hexdigest()
    (cache / "aligned_bert.report.json").write_text(json.dumps({"cache_sha256": digest}), encoding="utf8")
    return digest


def test_the_installed_cache_must_be_the_one_the_bundle_was_built_with(tmp_path, capsys):
    digest = _install_cache(tmp_path / "data", b'{"post_id": "1_gab"}\n')
    _folder(tmp_path / "code", _bundle_files({**INFO, "cache_sha256": {"word": "w" * 64, "bert": digest}}))
    assert k.check_cache(tmp_path / "code", tmp_path / "data") == digest
    assert digest in capsys.readouterr().out
    _folder(tmp_path / "other", _bundle_files())  # a bundle built with another cache
    with pytest.raises(ValueError, match="b" * 64):
        k.check_cache(tmp_path / "other", tmp_path / "data")


def _shipped_davidson(code, tweets=2):
    """Davidson's BERT cache, its report and its divisions.json in the bundle folder ``code``, as the bundle ships
    them (made-up tweets: ids only); returns the report."""
    records = [{"post_id": f"davidson_{i}", "split": "test", "label3": "normal", "label2": "non-toxic",
                "tokens": [101, 2000 + i, 102], "masks": [[0, 0, 0]] * 3, "n_rationales": 0} for i in range(tweets)]
    content = "".join(json.dumps(record) + "\n" for record in records).encode("utf8")
    divisions = json.dumps({"train": [], "val": [], "test": [r["post_id"] for r in records]}).encode("utf8")
    (code / "data" / "cache").mkdir(parents=True, exist_ok=True)
    (code / "data" / "davidson").mkdir()
    (code / "data" / "cache" / "davidson_bert.jsonl.gz").write_bytes(gzip.compress(content, mtime=0))
    (code / "data" / "davidson" / "divisions.json").write_bytes(divisions)
    report = {"mode": "bert", "cache_sha256": hashlib.sha256(content).hexdigest(),
              "divisions_sha256": hashlib.sha256(divisions).hexdigest(), "tokenizer": "google-bert/bert-base-uncased"}
    (code / "data" / "cache" / "davidson_bert.report.json").write_text(json.dumps(report), encoding="utf8")
    return report


DAVIDSON_FILES = ("cache/davidson_bert.jsonl.gz", "cache/davidson_bert.report.json", "davidson/divisions.json")


def test_install_davidson_copies_the_shipped_cache_and_split_where_hx_data_writes_them(tmp_path, capsys):
    code, data = tmp_path / "code", tmp_path / "data"
    report = _shipped_davidson(code)
    assert k.install_davidson(code, data) == report["cache_sha256"]
    assert {name: (data / name).read_bytes() for name in DAVIDSON_FILES} == {
        name: (code / "data" / name).read_bytes() for name in DAVIDSON_FILES}
    assert sorted(path.relative_to(data).as_posix() for path in data.rglob("*") if path.is_file()) == sorted(
        DAVIDSON_FILES)  # no temporary file left
    assert sorted(k.DAVIDSON_FILES) == sorted(DAVIDSON_FILES) and k.DAVIDSON_FILES[-1].endswith(".report.json")
    assert report["cache_sha256"] in capsys.readouterr().out


@pytest.mark.parametrize("damage, named", [("cache", "cache_sha256"), ("divisions", "divisions_sha256"),
                                           ("mode", "mode")])
def test_install_davidson_refuses_files_that_their_report_does_not_describe(tmp_path, damage, named):
    code, data = tmp_path / "code", tmp_path / "data"
    report = _shipped_davidson(code)
    if damage == "cache":
        (code / "data" / "cache" / "davidson_bert.jsonl.gz").write_bytes(gzip.compress(b'{"post_id": "x"}\n'))
    elif damage == "divisions":
        (code / "data" / "davidson" / "divisions.json").write_bytes(b'{"train": [], "val": [], "test": []}')
    else:
        (code / "data" / "cache" / "davidson_bert.report.json").write_text(json.dumps({**report, "mode": "word"}),
                                                                         encoding="utf8")
    with pytest.raises(ValueError, match=named):
        k.install_davidson(code, data)
    assert not data.exists()  # nothing installed


@pytest.mark.data("bert_cache")
@pytest.mark.parametrize("decompressed", [False, True])  # Kaggle may unpack the nested .gz of a Dataset
def test_install_data_fetches_the_pinned_files_and_installs_both_shipped_caches(tmp_path, capsys, decompressed):
    # one bundle for Kaggle and Colab: both install HateXplain's BERT cache and Davidson's, which every run's
    # cross-dataset evaluation reads
    code, data = tmp_path / "code", tmp_path / "data"
    report = json.loads((paths.cache_dir() / "aligned_bert.report.json").read_text(encoding="utf8"))
    _folder(code, _bundle_files({**INFO, "cache_sha256": {"word": "w" * 64, "bert": report["cache_sha256"]}}))
    (code / "data" / "cache").mkdir(parents=True)
    for name in ("aligned_bert.jsonl.gz", "aligned_bert.report.json"):  # as the bundle ships them
        shutil.copyfile(paths.cache_dir() / name, code / "data" / "cache" / name)
    if decompressed:
        shipped = code / "data" / "cache" / "aligned_bert.jsonl.gz"
        shipped.with_suffix("").write_bytes(gzip.decompress(shipped.read_bytes()))
        shipped.unlink()
    davidson = _shipped_davidson(code)
    (data / "hatexplain").mkdir(parents=True)
    for name in SHA256:  # already downloaded, with the pinned hashes: nothing is fetched again
        shutil.copyfile(paths.data_dir() / "hatexplain" / name, data / "hatexplain" / name)
    assert k.install_data(code, data) == {"hatexplain": report["cache_sha256"], "davidson": davidson["cache_sha256"]}
    assert f"cache bert: installed from {code / 'data' / 'cache'}" in capsys.readouterr().out
    assert {name: (data / name).read_bytes() for name in DAVIDSON_FILES} == {
        name: (code / "data" / name).read_bytes() for name in DAVIDSON_FILES}
    assert not (data / "cache" / "aligned_word.jsonl.gz").exists()  # nothing built


# --- packing -------------------------------------------------------------------------------------------

def test_planned_runs_are_the_r2_runs_of_the_seeds():
    assert k.planned_runs(REPO, [42, 44]) == [cfg.run_id for cfg in matrix.plan("r2", [42, 44])]


def test_planned_runs_take_a_preset_and_only_some_of_its_runs():
    opt2 = [cfg.run_id for cfg in matrix.plan("opt2_bert", [42, 43])]
    assert k.planned_runs(REPO, [42, 43], preset="opt2_bert") == opt2
    assert k.planned_runs(REPO, [42, 43], preset="opt2_bert", only=[opt2[3], opt2[0]]) == [opt2[0], opt2[3]]
    with pytest.raises(k.CommandFailed, match="bert_3c_lam0_s42"):  # a run of another preset
        k.planned_runs(REPO, [42], preset="opt2_bert", only=["bert_3c_lam0_s42"])


def test_the_matrix_command_takes_a_preset_and_only_some_of_its_runs(tmp_path, capsys):
    only = [cfg.run_id for cfg in matrix.plan("davidson_bert", [42, 43])][1:]
    command = k.matrix_command(REPO, tmp_path / "runs", [42, 43], preset="davidson_bert", only=only)
    assert command[command.index("--preset") + 1] == "davidson_bert"
    assert command[command.index("--only") + 1:] == only
    assert matrix.main([*command[2:], "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "1 runs, 1 to train, 0 in conflict" in printed and f"todo  {only[0]}" in printed
    assert "--only" not in k.matrix_command(REPO, tmp_path / "runs", [42])  # every run of r2, as before


def test_the_matrix_command_takes_the_options_of_a_shortened_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path / "data"))  # no Davidson cache there yet
    only = [cfg.run_id for cfg in matrix.plan("opt2_bert", [42], epochs=1, limit=64)][1:]
    command = k.matrix_command(REPO, tmp_path / "runs", [42], preset="opt2_bert", only=only, epochs=1, limit=64,
                               require_crosseval=True)
    assert command[command.index("--epochs") + 1] == "1" and command[command.index("--limit") + 1] == "64"
    assert "--require-crosseval" in command and command[command.index("--only") + 1:] == only
    assert matrix.main([*command[2:], "--dry-run"]) == 2  # refused while a Davidson cache its runs read is missing
    assert "--require-crosseval" in capsys.readouterr().err
    from hxrepro.data import davidson

    davidson.cache_path("bert").parent.mkdir(parents=True)
    davidson.cache_path("bert").write_bytes(b"")
    assert matrix.main([*command[2:], "--dry-run"]) == 0
    assert f"todo  {only[0]}  (+ bias, crosseval)" in capsys.readouterr().out  # the shortened run, cross-evaluated
    assert not {"--epochs", "--limit", "--require-crosseval"} & set(k.matrix_command(REPO, tmp_path / "runs", [42]))


def test_planned_runs_take_a_shortened_plan_and_the_values_its_runs_must_have():
    shortened = matrix.plan("r2", [42], epochs=1, limit=64)
    assert k.planned_runs(REPO, [42], epochs=1, limit=64) == [cfg.run_id for cfg in shortened]
    assert all(cfg.run_id.startswith(f"{cfg.variant}_") and "_lim64_ep1" in cfg.run_id for cfg in shortened)
    assert k.planned_runs(REPO, [42], epochs=1, limit=64, where={"variant": "bert", "num_classes": 2}) == [
        "bert_2c_lam0_s42_lim64_ep1"]
    two_class = k.planned_runs(REPO, [42, 43], preset="opt2_bert", where={"num_classes": 2})
    assert two_class == [cfg.run_id for cfg in matrix.plan("opt2_bert", [42, 43]) if cfg.num_classes == 2]
    assert k.planned_runs(REPO, [42], where={"variant": "birnn_attn"}) == []  # r2 trains no BiRNN


def _bert_lambda_grid(runs, best):
    """Finished seed-42 3-class runs of BERT-HateXplain's lambda grid for the arms as_run and proposed; ``best``
    (arm -> lambda) has the highest val macro-F1 of each arm."""
    for arm in selection.LAMBDA_ARMS:
        for lam in selection.GRID:
            cfg = load_config(REPO / "configs" / "bert_hatexplain.yaml", **selection.ARMS[arm], att_lambda=lam)
            (runs / cfg.run_id).mkdir(parents=True)
            result = {"run_id": cfg.run_id, "config": asdict(cfg), "test": {}, "best_epoch": 1,
                      "epochs": [{"epoch": 1, "val": {"macro_f1": 0.7 if lam == best[arm] else 0.6}}]}
            (runs / cfg.run_id / "result.json").write_text(json.dumps(result), encoding="utf8")


def test_a_conditional_preset_waits_for_its_lambda_grid_then_is_planned_from_it(tmp_path):
    with pytest.raises(k.GridNotReady) as waiting:
        k.planned_runs(REPO, [42, 43], preset="opt2_bert_best", runs_dir=tmp_path)
    with pytest.raises(selection.GridIncomplete) as incomplete:
        matrix.plan("opt2_bert_best", [42, 43], runs_dir=tmp_path)
    assert waiting.value.missing == incomplete.value.missing and len(waiting.value.missing) == 6  # both arms' grid
    assert waiting.value.preset == "opt2_bert_best" and all(run_id in str(waiting.value)
                                                            for run_id in waiting.value.missing)
    _bert_lambda_grid(tmp_path, {"as_run": 100.0, "proposed": 10.0})
    planned = k.planned_runs(REPO, [42, 43], preset="opt2_bert_best", runs_dir=tmp_path)
    assert planned == [cfg.run_id for cfg in matrix.plan("opt2_bert_best", [42, 43], runs_dir=tmp_path)] == [
        f"bert_hatexplain_{classes}c_lam10_s{seed}_ce_tau0.2" for classes in (3, 2) for seed in (42, 43)]
    assert not (tmp_path / selection.SELECTION_FILES["bert_hatexplain"]).exists()  # a plan listed records nothing


def _run(runs, run_id, names):
    for name in names:
        (runs / run_id).mkdir(parents=True, exist_ok=True)
        (runs / run_id / name).write_text(f"{run_id}/{name}", encoding="utf8")


CROSS = ["davidson_eval.json", "test_predictions_davidson.jsonl"]
THREE_CLASS = ["result.json", "test_predictions.jsonl", "explanations_top5.jsonl", "eraser_scores.json", *CROSS]


def _finished_run(runs, run_id, names, dataset=None):
    """A run folder holding ``names`` (``_run``), its ``result.json``, if among them, a finished run's: of the number
    of classes the run id names, and of ``dataset`` when given."""
    _run(runs, run_id, names)
    if "result.json" in names:
        config = {"num_classes": int(run_id.split("c_lam")[0][-1]), **({"dataset": dataset} if dataset else {})}
        (runs / run_id / "result.json").write_text(json.dumps({"run_id": run_id, "config": config, "test": {}}),
                                                   encoding="utf8")


def test_expected_files_follow_the_dataset_and_the_number_of_classes():
    from hxrepro.evaluate import crossdata

    old = {"config": {"num_classes": 3}}  # written before the dataset field existed: HateXplain
    assert k.expected_files(old) == tuple(THREE_CLASS)
    assert k.expected_files({"config": {"num_classes": 3, "dataset": "hatexplain"}}) == tuple(THREE_CLASS)
    assert k.expected_files({"config": {"num_classes": 2}}) == (
        "result.json", "test_predictions.jsonl", "bias_scores.json", *CROSS)
    for num_classes in (3, 2):  # trained on Davidson: neither rationales nor communities to score
        assert k.expected_files({"config": {"num_classes": num_classes, "dataset": "davidson"}}) == (
            "result.json", "test_predictions.jsonl", *CROSS)
    assert list(k.CROSS_DATASET_FILES) == CROSS == [crossdata.CROSS_FILE, crossdata.CROSS_PREDICTIONS]


def test_the_results_zip_holds_the_files_of_every_run_and_a_checklist(tmp_path, capsys):
    from hxrepro import train
    from hxrepro.evaluate import explain

    assert set(k.RUN_FILES) == {"result.json", "test_predictions.jsonl", "explanations_top5.jsonl",
                                "attention_normal.jsonl", "eraser_scores.json", "bias_scores.json",
                                "davidson_eval.json", "test_predictions_davidson.jsonl",
                                "colab.log"}  # the report's, and the Colab notebook's log of the run; model.pt aside
    assert set(train.DERIVED_FILES) <= set(k.RUN_FILES)  # every file made from a run's model is packed
    # packed, never required: a run explained before the file existed (R0, R1), or made elsewhere than on Colab,
    # stays whole without it
    for name in (explain.NORMAL_ATTENTION_FILE, "colab.log"):
        assert name in k.RUN_FILES and all(name not in files for files in k.POST_PROCESSING.values())
    runs = tmp_path / "runs"
    trained = ["result.json", "test_predictions.jsonl"]
    _finished_run(runs, "bert_3c_lam0_s42", [*THREE_CLASS, "model.pt"])
    _finished_run(runs, "bert_2c_lam0_s42", [*trained, *CROSS, "model.pt"])  # its bias step failed
    _finished_run(runs, "bert_3c_lam0_s42_davidson", [*trained, *CROSS], dataset="davidson")
    _finished_run(runs, "bert_3c_lam0_s43", THREE_CLASS[:4])  # an earlier seed in the same folder, not cross-evaluated
    _run(runs, "bert_2c_lam0_s43", ["model.pt"])  # its training stopped before result.json
    (runs / ".matrix.lock").write_text("pid 1\n", encoding="utf8")
    extras = [_folder(tmp_path / "code", {"BUNDLE_INFO.json": "{}"}) / "BUNDLE_INFO.json", tmp_path / "missing.json"]
    planned = ["bert_3c_lam0_s42", "bert_2c_lam0_s42", "bert_3c_lam0_s42_davidson", "bert_hatexplain_3c_lam100_s42"]
    out = tmp_path / "r2_results_s42.zip"
    lines = k.write_results(runs, out, planned, extras)
    assert lines == [
        f"{out}: 2 of 4 planned runs complete",
        "  bert_3c_lam0_s42: complete",
        "  bert_2c_lam0_s42: missing bias_scores.json",
        "  bert_3c_lam0_s42_davidson: complete",
        "  bert_hatexplain_3c_lam100_s42: not started",
        "  bert_2c_lam0_s43: missing result.json (not planned)",
        "  bert_3c_lam0_s43: missing davidson_eval.json, test_predictions_davidson.jsonl (not planned)",
        "  r2_results_s42/BUNDLE_INFO.json: packed",
        "  r2_results_s42/missing.json: missing",
    ]
    assert capsys.readouterr().out.splitlines() == lines
    with zipfile.ZipFile(out) as zf:
        names = sorted(zf.namelist())
        assert zf.read("bert_2c_lam0_s42/davidson_eval.json") == b"bert_2c_lam0_s42/davidson_eval.json"
    assert names == sorted([
        *(f"bert_3c_lam0_s42/{name}" for name in THREE_CLASS),
        *(f"bert_2c_lam0_s42/{name}" for name in ["result.json", "test_predictions.jsonl", *CROSS]),
        *(f"bert_3c_lam0_s42_davidson/{name}" for name in ["result.json", "test_predictions.jsonl", *CROSS]),
        *(f"bert_3c_lam0_s43/{name}" for name in THREE_CLASS[:4]),
        "r2_results_s42/BUNDLE_INFO.json"])  # never model.pt, never the lock
    _run(runs, "bert_2c_lam0_s42", ["bias_scores.json"])  # packing again replaces the zip
    assert k.write_results(runs, out, planned, extras)[2] == "  bert_2c_lam0_s42: complete"
    assert "bert_2c_lam0_s42/bias_scores.json" in zipfile.ZipFile(out).namelist()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["code", "r2_results_s42.zip", "runs"]  # no temporary zip


def test_a_run_of_no_known_kind_never_costs_the_zip(tmp_path):
    runs = tmp_path / "runs"
    _finished_run(runs, "bert_3c_lam0_s42", THREE_CLASS)
    (runs / "odd").mkdir()  # a finished result.json, but of a config that no post-processing covers
    (runs / "odd" / "result.json").write_text(json.dumps({"config": {"num_classes": 4}, "test": {}}), encoding="utf8")
    lines = k.write_results(runs, tmp_path / "out.zip", ["bert_3c_lam0_s42"], [])
    assert lines[1:] == ["  bert_3c_lam0_s42: complete", "  odd: no post-processing known for its config (not planned)"]
    assert {"bert_3c_lam0_s42/result.json", "odd/result.json"} <= set(zipfile.ZipFile(tmp_path / "out.zip").namelist())


def test_the_state_of_a_run_comes_from_its_result_json_and_the_names_of_its_files():
    result = {"config": {"num_classes": 2}, "test": {}}
    raw = json.dumps(result).encode("utf8")
    two_class = ["result.json", "test_predictions.jsonl", "bias_scores.json", *CROSS]
    assert k.finished(raw) == result
    assert k.run_state(raw, two_class) == "complete"
    # the files it lacks, in the order of expected_files, whatever the order of the names
    assert k.run_state(raw, reversed(two_class[:2])) == (
        "missing bias_scores.json, davidson_eval.json, test_predictions_davidson.jsonl")
    # no finished run's result.json: none, cut short, not UTF-8 or behind a byte-order mark (hx reads it as UTF-8
    # text, cli.finished_result, so the matrix would train the run again), not an object, no test score, no config
    for content in (None, raw[:-1], json.dumps(result).encode("utf-16"), codecs.BOM_UTF8 + raw, b"[]",
                    json.dumps({"config": result["config"]}).encode("utf8"), b'{"config": 2, "test": {}}'):
        assert k.finished(content) is None and k.run_state(content, two_class) == "missing result.json", content
    unknown = json.dumps({"config": {"num_classes": 4}, "test": {}}).encode("utf8")
    assert k.run_state(unknown, two_class) == "no post-processing known for its config"


class StepFiles:
    """Steps of the run matrix that write the files the real steps write (made-up contents, the names the modules
    give them), so that a run the matrix finished holds what a real one does."""

    def __init__(self):
        from hxrepro import train
        from hxrepro.evaluate import bias, crossdata, eraser

        self.files = {"train": (train.MODEL_FILE, train.PREDICTIONS_FILE, train.RESULT_FILE),
                      "explain": (eraser.EXPLANATIONS_FILE, eraser.SCORES_FILE), "bias": (bias.BIAS_FILE,),
                      "crosseval": (crossdata.CROSS_PREDICTIONS, crossdata.CROSS_FILE)}

    def _write(self, step, out_dir, result=None):
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in self.files[step]:
            (out_dir / name).write_text(json.dumps(result) if name == "result.json" else "{}\n", encoding="utf8")

    def train(self, cfg, out_dir):
        self._write("train", out_dir, {"run_id": cfg.run_id, "config": asdict(cfg), "test": {}})

    def explain(self, out_dir):
        self._write("explain", out_dir)

    def bias(self, out_dir):
        self._write("bias", out_dir)

    def crosseval(self, out_dir):
        self._write("crosseval", out_dir)


@pytest.mark.parametrize("preset", sorted(matrix.PRESETS))
def test_a_run_the_matrix_finished_is_complete_and_packed_whole(tmp_path, monkeypatch, preset):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path / "data"))  # Davidson's caches there, as Colab installs them
    from hxrepro.data import davidson

    for mode in ("word", "bert"):
        davidson.cache_path(mode).parent.mkdir(parents=True, exist_ok=True)
        davidson.cache_path(mode).write_bytes(b"")
    configs = matrix.plan(preset, [42])
    assert matrix.execute(configs, tmp_path / "runs", StepFiles()) == []
    planned = [cfg.run_id for cfg in configs]
    lines = k.write_results(tmp_path / "runs", tmp_path / "out.zip", planned, [])
    assert lines[0].endswith(f": {len(planned)} of {len(planned)} planned runs complete")
    names = set(zipfile.ZipFile(tmp_path / "out.zip").namelist())
    for run_id in planned:
        result = json.loads((tmp_path / "runs" / run_id / "result.json").read_text(encoding="utf8"))
        assert {f"{run_id}/{name}" for name in k.expected_files(result)} <= names
        assert f"{run_id}/model.pt" not in names


def test_pack_results_checks_the_runs_of_its_preset(tmp_path):
    code = _folder(tmp_path / "code", {"BUNDLE_INFO.json": "{}"})
    data = _folder(tmp_path / "data", {"cache/aligned_bert.report.json": "{}"})
    shutil.copytree(REPO / "scripts", code / "scripts")  # planned_runs reads the plan of the bundle's code
    shutil.copytree(REPO / "configs", code / "configs")
    _finished_run(tmp_path / "runs", "bert_3c_lam0_s42_davidson", ["result.json", "test_predictions.jsonl"],
                  dataset="davidson")
    out = tmp_path / "gpu_results_davidson_bert.zip"
    lines = k.pack_results(code, data, tmp_path / "runs", [42, 43], out, preset="davidson_bert",
                           only=["bert_3c_lam0_s42_davidson"])
    assert lines[:2] == [f"{out}: 0 of 1 planned runs complete",
                         "  bert_3c_lam0_s42_davidson: missing davidson_eval.json, test_predictions_davidson.jsonl"]


def test_pack_results_adds_the_bundle_info_and_the_cache_report(tmp_path):
    code = _folder(tmp_path / "code", {"BUNDLE_INFO.json": "{}"})
    data = _folder(tmp_path / "data", {"cache/aligned_bert.report.json": "{}"})
    _run(tmp_path / "runs", "bert_3c_lam0_s42", ["result.json"])
    shutil.copytree(REPO / "scripts", code / "scripts")  # planned_runs reads the plan of the bundle's code
    shutil.copytree(REPO / "configs", code / "configs")
    lines = k.pack_results(code, data, tmp_path / "runs", [42], tmp_path / "r2_results_s42.zip")
    assert lines[0].endswith("0 of 6 planned runs complete")
    names = zipfile.ZipFile(tmp_path / "r2_results_s42.zip").namelist()
    assert {"r2_results_s42/BUNDLE_INFO.json", "r2_results_s42/aligned_bert.report.json"} <= set(names)


# The Kaggle kernel when cell 5 or 6 packs: its working directory, /kaggle/working, is on sys.path (as '') and holds
# CODE = /kaggle/working/hxrepro, the bundle, a folder without __init__.py; the package pip installed from CODE is not
# importable there (pip ran after the kernel started). Run with `python -S` (no site-packages) in the parent of CODE.
KAGGLE_KERNEL = """\
import importlib.util, os, sys
work = os.getcwd()
code = os.path.join(work, "hxrepro")
spec = importlib.util.find_spec("hxrepro")
assert spec is not None and spec.origin is None, "hxrepro is importable: not the layout of the Kaggle kernel"
assert [os.path.normcase(p) for p in spec.submodule_search_locations] == [os.path.normcase(code)], spec
sys.path.insert(0, os.path.join(code, "scripts"))
import kaggle_r2 as k
k.pack_results(code, os.path.join(work, "data"), os.path.join(work, "runs"), [42],
               os.path.join(work, "r2_results_s42.zip"))
assert "hxrepro" not in sys.modules, "the kernel imported hxrepro"
"""


def test_packing_in_the_kaggle_kernel_never_imports_hxrepro(tmp_path):
    work = tmp_path / "working"
    code = work / "hxrepro"
    for name in ("src", "scripts", "configs"):  # the bundle as cell 2 copies it to CODE
        shutil.copytree(REPO / name, code / name, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    _folder(code, {"BUNDLE_INFO.json": "{}"})
    _folder(work / "data", {"cache/aligned_bert.report.json": "{}"})
    _run(work / "runs", "bert_3c_lam0_s42", ["result.json"])
    env = {name: value for name, value in os.environ.items() if name not in ("PYTHONPATH", "PYTHONSAFEPATH")}
    done = subprocess.run([sys.executable, "-S", "-c", KAGGLE_KERNEL], cwd=work, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stderr
    assert "0 of 6 planned runs complete" in done.stdout
    assert "bert_3c_lam0_s42/result.json" in zipfile.ZipFile(work / "r2_results_s42.zip").namelist()


def test_a_plan_that_cannot_be_computed_still_leaves_the_zip(tmp_path):
    code = _folder(tmp_path / "code", {"BUNDLE_INFO.json": "{}",
                                       "scripts/run_matrix.py": "raise SystemExit('this plan is broken')\n"})
    data = _folder(tmp_path / "data", {"cache/aligned_bert.report.json": "{}"})
    _run(tmp_path / "runs", "bert_3c_lam0_s42", ["result.json"])
    with pytest.raises(k.CommandFailed, match="this plan is broken"):  # raised once the zip is written
        k.pack_results(code, data, tmp_path / "runs", [42], tmp_path / "r2_results_s42.zip")
    assert "bert_3c_lam0_s42/result.json" in zipfile.ZipFile(tmp_path / "r2_results_s42.zip").namelist()


def test_locate_bundle_ignores_code_dir(tmp_path, monkeypatch):
    # the default Colab layout puts the code folder under the folder that is searched for the bundle
    zipped = _zip(tmp_path / "ds" / "hxrepro_kaggle.zip", _bundle_files())
    code = tmp_path / "hxrepro_code"
    _folder(code, _bundle_files())
    _zip(code / "hxrepro_kaggle.zip", _bundle_files())  # a zip left inside the copy counts as part of it
    with pytest.raises(RuntimeError, match="code bundles"):
        k.locate_bundle(tmp_path)
    assert k.locate_bundle(tmp_path, exclude=(code,)) == zipped
    with pytest.raises(FileNotFoundError):
        k.locate_bundle(tmp_path / "hxrepro_code", exclude=(code,))
    # install_bundle passes the code folder, so the install cell can run a second time
    monkeypatch.setattr(k, "run", lambda *args, **kwargs: None)
    assert k.install_bundle(tmp_path, code) == INFO
    assert k.install_bundle(tmp_path, code) == INFO


# --- Colab: whether a lock's matrix still runs, from Linux's /proc (the preflight runs this file) ------

def _proc_state(pid):
    """The state that /proc gives of the process ``pid`` (``S``, ``Z``, ...); None once it is gone."""
    try:
        return Path(f"/proc/{pid}/stat").read_text(encoding="utf8").rpartition(")")[2].split()[0]
    except OSError:
        return None


@pytest.mark.skipif(not Path("/proc/self/stat").is_file(), reason="no /proc file system: Linux's, as on Colab")
def test_colab_tells_from_proc_whether_the_matrix_of_a_lock_still_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "kaggle_r2", k)  # colab_gpu imports kaggle_r2 by name, from its folder
    colab = _load("colab_gpu")
    stand_in = tmp_path / "scripts" / "run_matrix.py"  # a matrix that sleeps for argv[1] seconds
    stand_in.parent.mkdir()
    stand_in.write_text("import sys, time\ntime.sleep(float(sys.argv[1]))\n", encoding="utf8")
    training = subprocess.Popen([sys.executable, str(stand_in), "60"])
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    ended = subprocess.Popen([sys.executable, str(stand_in), "0"])  # never waited for: a zombie once it ends
    try:
        deadline = time.monotonic() + 60
        while _proc_state(ended.pid) not in ("Z", None):  # None: reaped at once, where SIGCHLD is ignored
            assert time.monotonic() < deadline, _proc_state(ended.pid)
            time.sleep(0.01)
        assert colab._matrix_alive(training.pid) is True
        assert colab._matrix_alive(other.pid) is False and colab._matrix_alive(ended.pid) is False
        assert colab._matrix_alive(None) is False  # a lock that names no pid
        lock = tmp_path / "runs" / ".matrix.lock"
        lock.parent.mkdir()
        lock.write_text(f"pid {ended.pid}, started 2026-11-21 10:00:00\n", encoding="utf8")
        colab._clear_dead_lock(lock.parent)
        assert not lock.exists()
        assert capsys.readouterr().out == f"removed {lock}, left by matrix pid {ended.pid} that is no longer running\n"
        ended.wait()
        assert colab._matrix_alive(ended.pid) is False  # reaped: no such process
    finally:
        for process in (training, other, ended):
            process.kill()
            process.wait()
