"""The archive step, ``scripts/archive_runs.py``: the finished runs of a runs folder in the layout of ``results/``.

Made-up runs of every preset (BiRNN as on the CPU, BERT as on the GPU with its ``colab.log``), each with the files of a
whole run, their numbers computed from made-up per-post predictions by the library's own functions (ids and numbers
only), are archived: each run in the block of the first preset that plans it, with the two records of lambda*, the same
bytes twice, and ``hx table`` reads the archived blocks as it reads the runs folder. ``--check`` finds a changed, a
missing and an extra file, and a run in another block than its own, but not a run that the runs folder does not hold;
an incomplete run, a conditional block without its record, a JSON file that does not parse, a plan that fails and R0
without its result each stop the archive before it writes anything. The committed archive round-trips: its files,
unpacked into a runs folder, archive into the same bytes.
Where the team's ``runs/`` holds every archived run, archiving it gives the whole committed archive byte for byte: every
block, CPU and GPU, r0 and both records of lambda*.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import os
import shutil
import sys
import zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from hxrepro import analysis_tables, cli, paths, selection
from hxrepro.data.batching import LABELS
from hxrepro.evaluate import crossdata
from hxrepro.evaluate.performance import performance

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"


def _load(name, **imports):
    """scripts/<name>.py as a module; ``imports``, the modules it imports by name, are in sys.modules only while it
    loads (archive_runs imports run_matrix and kaggle_r2, as it does from its own folder)."""
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        for imported, value in imports.items():
            patch.setitem(sys.modules, imported, value)
        spec.loader.exec_module(module)
    return module


kaggle_r2 = _load("kaggle_r2")
run_matrix = _load("run_matrix")
archive_runs = _load("archive_runs", kaggle_r2=kaggle_r2, run_matrix=run_matrix)

N_POSTS = 6  # per run: every class twice (three classes), three times (two)
#: The val macro-F1 of the seed-42 three-class runs of each lambda grid, by (arm, lambda): as_run keeps lambda 10 and
#: proposed lambda 1, so that both conditional blocks plan runs of both arms.
GRID_VAL = {("as_run", 1.0): 0.60, ("as_run", 10.0): 0.66, ("as_run", 100.0): 0.62,
            ("proposed", 1.0): 0.67, ("proposed", 10.0): 0.61, ("proposed", 100.0): 0.63}
#: The runs that each block archives: every run its preset plans but those an earlier preset plans (the seed-42
#: three-class run of each arm at its lambda* belongs to the grid's block).
BLOCK_RUNS = {"r1": 12, "r2": 18, "opt2_birnn": 16, "ablation_birnn": 6, "opt2_bert": 6, "opt2_bert_2x2": 6,
              "ablation_bert": 6, "opt2_bert_lambda": 4, "davidson_birnn": 3, "davidson_bert": 3, "opt2_birnn_best": 10,
              "opt2_bert_best": 10}


def _json(path, record):
    """A JSON file as a Windows run may write it: indented, with CRLF line ends (the archive keeps LF)."""
    path.write_bytes((json.dumps(record, indent=2) + "\n").replace("\n", "\r\n").encode("utf8"))


def _jsonl(path, records):
    path.write_bytes("".join(json.dumps(record) + "\n" for record in records).encode("utf8"))


def _write_run(runs, cfg, rng):
    """A whole run of ``cfg`` (``kaggle_r2.expected_files``, plus the normal posts' attention and, for BERT, the Colab
    log) whose summaries are what its made-up per-post files give."""
    run, classes = runs / cfg.run_id, cfg.num_classes
    run.mkdir(parents=True)
    group = analysis_tables.group_of(cfg)
    seed42 = cfg.variant in analysis_tables.FAMILIES and (classes, cfg.seed) == (3, selection.SELECTION_SEED)
    val = GRID_VAL.get((group.arm, cfg.att_lambda), 0.5) if seed42 else 0.5
    labels = [i % classes for i in range(N_POSTS)]
    probs = rng.dirichlet(np.ones(classes), size=N_POSTS)
    test = performance(labels, probs, classes)
    _jsonl(run / "test_predictions.jsonl", [{"post_id": f"p{i}", "label": labels[i], "probs": probs[i].tolist()}
                                            for i in range(N_POSTS)])
    gpu = cfg.model == "bert"
    _json(run / "result.json", {
        "run_id": cfg.run_id, "config": asdict(cfg), "env": {"device": "cuda" if gpu else "cpu"},
        "epochs": [{"epoch": e, "train_loss_att": 2.5, "val": {"macro_f1": val if e == 2 else val - 0.05}}
                   for e in (1, 2, 3)],
        "best_epoch": 2, "seconds": 600.0, "test": {**test, "confusion": test["confusion"].tolist()}})
    if cfg.dataset == "hatexplain" and classes == 3:
        records = [{"annotation_id": f"p{i}", "classification": LABELS[3][int(np.argmax(probs[i]))],
                    "classification_scores": dict(zip(LABELS[3], probs[i].tolist())),
                    **{f"{name}_classification_scores": dict(zip(LABELS[3], rng.dirichlet(np.ones(3)).tolist()))
                       for name in crossdata.FAITHFULNESS}} for i in range(N_POSTS)]
        _jsonl(run / "explanations_top5.jsonl", records)
        _jsonl(run / "attention_normal.jsonl", [{"post_id": "p1", "label": 1, "scores": [0.5, 0.5]}])
        _json(run / "eraser_scores.json", {
            "summary": {"iou_f1": 0.2, "token_f1": 0.3, "auprc": 0.4, **crossdata.eraser_faithfulness(records)},
            "explanation_stats": {"n_posts": N_POSTS, "n_empty_contrast": 0, "empty_post_ids": []}})
    if cfg.dataset == "hatexplain" and classes == 2:
        _json(run / "bias_scores.json", {"gmb": dict(zip(("subgroup", "bpsn", "bnsp"), rng.uniform(0.5, 0.9, 3)))})
    tweets = rng.dirichlet(np.ones(classes), size=N_POSTS)
    _jsonl(run / "test_predictions_davidson.jsonl", [{"post_id": f"davidson_{i}", "label": labels[i],
                                                      "probs": tweets[i].tolist()} for i in range(N_POSTS)])
    scores = {"run_id": cfg.run_id, "trained_on": cfg.dataset, "n_test": N_POSTS}
    binary = (labels, tweets)
    if classes == 3:
        three = performance(labels, tweets, 3)
        scores["three_class"] = {"performance": {**three, "confusion": three["confusion"].tolist()},
                                 "per_class": crossdata._per_class(labels, tweets)}
        binary = crossdata._merged_binary(labels, tweets)
    two = performance(*binary, 2)
    scores["binary"] = {"performance": {**two, "confusion": two["confusion"].tolist()}}
    _json(run / "davidson_eval.json", scores)
    if gpu:
        (run / "colab.log").write_bytes(f"colab: {cfg.run_id} took 600.0 s\r\n".encode("utf8"))


def make_runs(runs):
    """Every run of every preset in ``runs``, the conditional blocks planned from the made-up grids by a matrix that
    records its choice there, as ``scripts/run_matrix.py`` does."""
    rng = np.random.default_rng(0)
    for preset in run_matrix.PRESET_NAMES:
        record = preset in run_matrix.BEST_LAMBDA_PRESETS
        for cfg in run_matrix.plan(preset, runs_dir=runs, record=record) if record else run_matrix.plan(preset):
            if not (runs / cfg.run_id).is_dir():
                _write_run(runs, cfg, rng)
    return runs


@pytest.fixture(scope="module")
def made_runs(tmp_path_factory):
    return make_runs(tmp_path_factory.mktemp("made_runs") / "runs")


def _tree(folder):
    return {path.relative_to(folder): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


def test_every_run_goes_to_the_block_of_the_first_preset_that_plans_it_and_twice_gives_the_same_bytes(
        made_runs, tmp_path, capsys):
    out = tmp_path / "archive"
    assert archive_runs.main([str(made_runs), str(out)]) == 0
    printed = capsys.readouterr().out
    runs = sorted(path.name for path in made_runs.iterdir() if path.is_dir())
    archived = {path.parent.name: path.parent.parent.name for path in out.glob("*/*/result.json")}
    assert sorted(archived) == runs  # each run once
    assert {block: list(archived.values()).count(block) for block in BLOCK_RUNS} == BLOCK_RUNS
    for preset in BLOCK_RUNS:
        assert f"{preset}: " in printed
    # the seed-42 three-class run of an arm at its lambda* stays in its grid's block
    assert archived["birnn_hatexplain_3c_lam10_s42"] == "opt2_birnn"
    assert archived["bert_hatexplain_3c_lam10_s42"] == archived["bert_hatexplain_3c_lam1_s42_ce_tau0.2"] == \
        "opt2_bert_lambda"
    assert archived["bert_hatexplain_2c_lam10_s42"] == archived["bert_hatexplain_3c_lam1_s43_ce_tau0.2"] == \
        "opt2_bert_best"
    # each record of lambda* beside its conditional block, with LF line ends
    for block, variant in run_matrix.BEST_LAMBDA_PRESETS.items():
        name = selection.SELECTION_FILES[variant]
        assert (out / block / name).read_bytes() == (made_runs / name).read_bytes().replace(b"\r\n", b"\n")
    # the files of a run: its JSON with LF line ends, the others gzipped with neither a time nor a name
    for run_id, block in archived.items():
        names = sorted(path.name for path in (made_runs / run_id).iterdir())
        kept = {path.name: path.read_bytes() for path in (out / block / run_id).iterdir()}
        assert sorted(kept) == sorted(name if name.endswith(".json") else f"{name}.gz" for name in names), run_id
        for name in names:
            source = (made_runs / run_id / name).read_bytes().replace(b"\r\n", b"\n")
            if name.endswith(".json"):
                assert kept[name] == source and b"\r" not in source, (run_id, name)
            else:
                data = kept[f"{name}.gz"]
                assert gzip.decompress(data) == source and data[3] == 0 and data[4:8] == bytes(4), (run_id, name)
    assert "colab.log.gz" in {path.name for path in (out / "r2").glob("*/*")}
    total = sum(len(data) for data in _tree(out).values())
    assert printed.splitlines()[-1] == (f"100 runs, {len(_tree(out))} files, {len(_tree(out))} written: the archive "
                                        f"adds {total:,} bytes ({total / 1e6:.1f} MB) to {out} and holds {total:,} "
                                        f"bytes ({total / 1e6:.1f} MB)")
    again = tmp_path / "again"
    assert archive_runs.main([str(made_runs), str(again)]) == 0
    assert _tree(again) == _tree(out)
    assert archive_runs.main([str(made_runs), str(out)]) == 0  # an archive that holds them all: nothing added
    assert ", 0 written: the archive adds 0 bytes (0.0 MB)" in capsys.readouterr().out.splitlines()[-1]


def test_hx_table_reads_the_archived_blocks_as_it_reads_the_runs_folder(made_runs, tmp_path, monkeypatch):
    """Every block of the archive as the roots of ``hx table`` give the tables of the runs folder, but for the path of
    each record of lambda*, which lies beside its conditional block."""
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path / "data"))  # no cache: what needs one is noted alike in both
    out = tmp_path / "archive"
    assert archive_runs.main([str(made_runs), str(out)]) == 0
    from_runs, from_archive = tmp_path / "from_runs", tmp_path / "from_archive"
    assert cli.main(["table", "--runs", str(made_runs), "--out", str(from_runs)]) == 0
    blocks = sorted(path for path in out.iterdir() if path.is_dir())
    assert [path.name for path in blocks] == sorted(BLOCK_RUNS)
    assert cli.main(["table", "--runs", *map(str, blocks), "--out", str(from_archive)]) == 0
    names = sorted(path.name for path in from_runs.iterdir())
    assert names == sorted(path.name for path in from_archive.iterdir()) and "option2.csv" in names
    for name in names:
        text = (from_archive / name).read_text(encoding="utf8")
        for block, variant in run_matrix.BEST_LAMBDA_PRESETS.items():
            record = selection.SELECTION_FILES[variant]
            text = text.replace(str(out / block / record), str(made_runs / record))
        assert text == (from_runs / name).read_text(encoding="utf8"), name
    assert f"khớp `{made_runs / selection.SELECTION_FILES['bert_hatexplain']}`" in \
        (from_runs / "option2.md").read_text(encoding="utf8")


def test_check_finds_a_changed_a_missing_and_an_extra_file(made_runs, tmp_path, capsys):
    out = tmp_path / "archive"
    assert archive_runs.main([str(made_runs), str(out)]) == 0
    assert archive_runs.main([str(made_runs), str(out), "--check"]) == 0
    assert capsys.readouterr().out.splitlines()[-1].startswith(f"100 runs, {len(_tree(out))} files: {out} holds each")
    run, other = out / "opt2_bert_best" / "bert_hatexplain_2c_lam10_s43", out / "r1" / "birnn_attn_2c_lam0_s42"
    (run / "result.json").write_bytes((run / "result.json").read_bytes() + b" ")
    (run / "notes.txt").write_text("a file the run does not hold\n", encoding="utf8")
    (other / "bias_scores.json").unlink()
    changed = _tree(out)
    assert archive_runs.main([str(made_runs), str(out), "--check"]) == 1
    printed = capsys.readouterr().out
    for problem in (f"differs {run / 'result.json'}", f"extra {run / 'notes.txt'}",
                    f"missing {other / 'bias_scores.json'}"):
        assert f"PROBLEM {problem}" in printed, problem
    assert printed.splitlines()[-1] == "100 runs: 3 problems; nothing written"
    assert _tree(out) == changed  # --check writes nothing


def test_an_incomplete_run_or_a_conditional_block_without_its_record_stops_the_archive(made_runs, tmp_path, capsys):
    # the runs, as links to the module's files (cheap): the test removes two of them, and writes into none
    runs, out = shutil.copytree(made_runs, tmp_path / "runs", copy_function=os.link), tmp_path / "archive"
    lacking = runs / "bert_hatexplain_3c_lam100_s43"  # an R2 run saved without its ERASER scores
    (lacking / "eraser_scores.json").unlink()
    (runs / selection.SELECTION_FILES["bert_hatexplain"]).unlink()
    assert archive_runs.main([str(runs), str(out)]) == 1
    printed = capsys.readouterr().out
    assert f"PROBLEM {lacking}: missing eraser_scores.json (planned by r2)" in printed
    assert "PROBLEM opt2_bert_best: 10 runs but no lambda_selection_bert_hatexplain.json in " in printed
    assert printed.splitlines()[-1].endswith("2 problems; nothing written") and not out.exists()
    assert archive_runs.main([str(tmp_path / "no_runs"), str(out)]) == 1
    assert "no_runs is no directory of runs" in capsys.readouterr().err and not out.exists()


#: The seed-42 three-class runs of BiRNN-HateXplain's lambda grid (as_run, then proposed), which plan opt2_birnn_best.
BIRNN_GRID = tuple(f"birnn_hatexplain_3c_lam{value:g}_s42{suffix}" for suffix in ("", "_ce_tau0.2")
                   for value in selection.GRID)


def _spoil(case, runs):
    """``runs`` made such that archiving it meets the problem ``case``, which it returns as the archive names it."""
    if case == "json":  # a JSON file of a whole run that does not parse
        path = runs / BIRNN_GRID[0] / "eraser_scores.json"
        path.write_bytes(b'{"summary": ')
        return f"PROBLEM {path} is no JSON file ("
    if case == "plan":  # the grid holds every run, but one of them names an epoch it does not have
        path = runs / BIRNN_GRID[1] / "result.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf8")), "best_epoch": 9}), encoding="utf8")
        return f"PROBLEM opt2_birnn_best cannot be planned from {runs}: {path}: no single epoch numbered best_epoch 9"
    (runs / "r0").mkdir()  # R0's folder without its result.json
    (runs / "r0" / "test_predictions.jsonl").write_text("", encoding="utf8")
    return f"PROBLEM {runs / 'r0'}: no result.json (run hx r0, then its Davidson evaluation)"


@pytest.mark.parametrize("case", ["json", "plan", "r0"])
def test_a_json_file_that_does_not_parse_a_plan_that_fails_or_r0_without_its_result_stops_the_archive(
        made_runs, tmp_path, capsys, case):
    """Each problem but an incomplete grid (which only says "not planned yet") is printed, and nothing is written."""
    runs, out = tmp_path / "runs", tmp_path / "archive"
    for run_id in BIRNN_GRID:  # what the problems need: BiRNN's grid, from which its conditional block is planned
        shutil.copytree(made_runs / run_id, runs / run_id)
    problem = _spoil(case, runs)
    assert archive_runs.main([str(runs), str(out)]) == 1
    printed = capsys.readouterr().out
    assert problem in printed, printed
    assert printed.splitlines()[-1].endswith(": 1 problem; nothing written") and not out.exists()


def test_check_finds_a_run_in_another_block_than_its_own_and_leaves_runs_it_does_not_hold(made_runs, tmp_path,
                                                                                          capsys):
    """An earlier archive's placement: a run's folder in a block other than the one the archive places it in is a
    problem; a folder of a run that the runs folder does not hold (a GPU run beside a CPU-only runs/) is none."""
    runs, out = tmp_path / "runs", tmp_path / "archive"
    for run_id in ("birnn_attn_3c_lam0_s42", "birnn_hatexplain_3c_lam0_s42"):  # an R1 run, an ablation run
        shutil.copytree(made_runs / run_id, runs / run_id)
    assert archive_runs.main([str(runs), str(out)]) == 0
    (out / "r2" / "bert_3c_lam0_s42").mkdir(parents=True)  # a GPU run that this runs folder does not hold
    (out / "r2" / "bert_3c_lam0_s42" / "result.json").write_text("{}", encoding="utf8")
    assert archive_runs.main([str(runs), str(out), "--check"]) == 0
    moved = out / "ablation_birnn" / "birnn_attn_3c_lam0_s42"  # an R1 run, placed again in another block
    shutil.copytree(out / "r1" / "birnn_attn_3c_lam0_s42", moved)
    capsys.readouterr()
    assert archive_runs.main([str(runs), str(out), "--check"]) == 1
    printed = capsys.readouterr().out
    assert f"PROBLEM misplaced {moved}: the archive places run birnn_attn_3c_lam0_s42 in r1" in printed
    assert "bert_3c_lam0_s42" not in printed and printed.splitlines()[-1].endswith("1 problem; nothing written")


def _same_deflate(committed):
    """Whether this machine's zlib deflates a file's content at level 9 into the stream that the committed ``.gz``
    file holds (between its 10-byte header and its 8-byte trailer): then the archive can give its very bytes."""
    compressor = zlib.compressobj(9, zlib.DEFLATED, -zlib.MAX_WBITS)
    return compressor.compress(gzip.decompress(committed)) + compressor.flush() == committed[10:-8]


#: Committed runs whose files the round trip unpacks, by block: the six seed-42 three-class runs of BiRNN's lambda grid
#: (in r1 and opt2_birnn), from which the conditional block is planned again, and one more run of each CPU block; all of
#: opt2_birnn_best and r0 besides.
ROUND_TRIP = {"r1": ("birnn_hatexplain_3c_lam100_s42", "birnn_attn_2c_lam0_s43"),
              "opt2_birnn": ("birnn_hatexplain_3c_lam100_s42_ce_tau0.2", "birnn_hatexplain_3c_lam1_s42",
                             "birnn_hatexplain_3c_lam10_s42", "birnn_hatexplain_3c_lam1_s42_ce_tau0.2",
                             "birnn_hatexplain_3c_lam10_s42_ce_tau0.2", "birnn_hatexplain_2c_lam100_s44_ce_tau0.2"),
              "ablation_birnn": ("birnn_hatexplain_2c_lam0_s44",),
              "davidson_birnn": ("birnn_attn_3c_lam0_s42_davidson",)}


@pytest.mark.skipif(not (RESULTS / "opt2_birnn_best").is_dir(), reason="no committed results/ in this checkout")
def test_the_committed_archive_unpacked_into_a_runs_folder_archives_into_the_same_bytes(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "archive"
    folders = {RESULTS / block / run_id: runs / run_id for block, run_ids in ROUND_TRIP.items() for run_id in run_ids}
    folders.update({path: runs / path.name for path in (RESULTS / "opt2_birnn_best").iterdir() if path.is_dir()})
    folders[RESULTS / "r0"] = runs / "r0"
    for source, run in folders.items():
        run.mkdir(parents=True)
        for path in source.iterdir():
            data = path.read_bytes()
            if path.suffix == ".gz":
                (run / path.stem).write_bytes(gzip.decompress(data))
            else:
                (run / path.name).write_bytes(data)
    record = selection.SELECTION_FILES["birnn_hatexplain"]
    shutil.copy(RESULTS / "opt2_birnn_best" / record, runs / record)
    assert archive_runs.main([str(runs), str(out)]) == 0
    expected = {path.relative_to(RESULTS) for source in folders for path in source.iterdir()}
    assert set(_tree(out)) == expected | {Path("opt2_birnn_best", record)}
    for path, data in _tree(out).items():
        committed = (RESULTS / path).read_bytes()
        if path.suffix == ".gz" and not _same_deflate(committed):  # another zlib: the same content
            assert gzip.decompress(data) == gzip.decompress(committed), path
        else:
            assert data == committed, path


#: The folders that the archive writes: r0 and the block of every preset, CPU and GPU (the records of lambda* lie in the
#: two conditional blocks).
BLOCKS = (archive_runs.RELEASED, *run_matrix.PRESET_NAMES)


def test_archiving_the_team_s_runs_gives_the_committed_archive_byte_for_byte(tmp_path):
    """The team's runs/ (the machine that ran them) archived anew: every committed block, r0 and both records of
    lambda*, byte for byte. It runs only where runs/ holds every run that results/ archives, r0 included."""
    committed = {path.relative_to(RESULTS): path.read_bytes() for block in BLOCKS
                 for path in (RESULTS / block).rglob("*") if path.is_file()}
    runs = paths.runs_dir()  # git-ignored: elsewhere than on the team machine it is missing or holds other runs
    held = {p.name for p in runs.iterdir()} if runs.is_dir() else set()
    # the folder in runs/ of each archived file: <block>/<run_id>/<file> and r0/<file> (a record is <block>/<file>)
    archived = {path.parts[-2] for path in committed if len(path.parts) == 3 or path.parts[0] == archive_runs.RELEASED}
    absent = sorted(archived - held)
    if absent:
        pytest.skip(f"runs/ lacks {len(absent)} of the archived runs, e.g. {absent[0]}")
    out = tmp_path / "archive"
    assert archive_runs.main([str(runs), str(out)]) == 0
    made = _tree(out)
    assert sorted(made) == sorted(committed)
    assert [path for path in committed if made[path] != committed[path]] == []
