"""CLI, idempotent run matrix (scripts/run_matrix.py) and the Table 5 report."""
import csv
import gzip
import hashlib
import importlib.util
import json
import logging
import math
import re
import shutil
import subprocess
import sys
import types
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hxrepro import paths, report, selection
from hxrepro.config import load_config
from hxrepro.data import davidson
from hxrepro.train import RESULT_FILE

REPO = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


matrix = _load_script("run_matrix")


@pytest.fixture(autouse=True)
def _quick_test_cis(monkeypatch):
    """A run's test CIs take 1,000 bootstrap resamples (seconds); the runs trained here take 20."""
    monkeypatch.setattr("hxrepro.evaluate.performance.CI_RESAMPLES", 20)


@pytest.fixture(autouse=True)
def _no_local_data(request, monkeypatch, tmp_path_factory):
    """A test that needs no data file (no ``data`` marker) runs on a data directory of its own, empty: what this
    machine holds, Davidson's caches for one, never decides what the matrix calls. Returns that directory (None for a
    ``data`` test, which reads this machine's)."""
    if request.node.get_closest_marker("data") is not None:
        return None
    folder = tmp_path_factory.mktemp("data")
    monkeypatch.setenv("HX_DATA_DIR", str(folder))
    return folder


@pytest.fixture
def davidson_caches(_no_local_data):
    """Davidson's word and BERT caches in the test's own data directory: empty files, as the matrix only looks for
    them."""
    assert _no_local_data is not None, "never in this machine's data directory"
    for mode in ("word", "bert"):
        path = davidson.cache_path(mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")


def _finished(run_dir, cfg):
    """``run_dir`` holds a finished run of ``cfg``: its ``result.json``, as training writes it last."""
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {"run_id": cfg.run_id, "config": asdict(cfg), "test": {"macro_f1": 0.5}}
    (run_dir / RESULT_FILE).write_text(json.dumps(result), encoding="utf8")


class FakeRunner:
    """Records the calls of the matrix and writes the artifacts the real steps would; the ``(step, run_id)``
    pairs in ``fail`` raise instead."""

    def __init__(self, fail=()):
        self.calls = []
        self.fail = set(fail)

    def _call(self, step, run_id):
        self.calls.append((step, run_id))
        if (step, run_id) in self.fail:
            raise RuntimeError(f"{step} broke")

    def train(self, cfg, out_dir):
        self._call("train", cfg.run_id)
        _finished(out_dir, cfg)

    def explain(self, out_dir):
        self._call("explain", out_dir.name)
        (out_dir / "eraser_scores.json").write_text("{}", encoding="utf8")

    def bias(self, out_dir):
        self._call("bias", out_dir.name)
        (out_dir / "bias_scores.json").write_text("{}", encoding="utf8")

    def crosseval(self, out_dir):
        self._call("crosseval", out_dir.name)
        (out_dir / "davidson_eval.json").write_text("{}", encoding="utf8")


def test_plan_sizes_and_names():
    r1 = matrix.plan("r1", seeds=[42, 43, 44], config_dir=REPO / "configs")
    r2 = matrix.plan("r2", seeds=[42, 43, 44], config_dir=REPO / "configs")
    assert len(r1) == 12 and len(r2) == 18
    assert len({c.run_id for c in r1}) == 12 and len({c.run_id for c in r2}) == 18
    assert {(c.variant, c.num_classes) for c in r1} == {
        (v, n) for v in ("birnn_attn", "birnn_hatexplain") for n in (3, 2)}
    lambdas = {(c.variant, c.att_lambda) for c in r2 if c.variant == "bert_hatexplain"}
    assert lambdas == {("bert_hatexplain", 100.0), ("bert_hatexplain", 0.001)}
    assert {c.att_lambda for c in r2 if c.variant == "bert"} == {0.0}
    with pytest.raises(ValueError):
        matrix.plan("r3", seeds=[42], config_dir=REPO / "configs")


def test_planned_run_ids_keep_the_plan_format():
    # the run ids of R1 and R2 name their directories: no setting of theirs may add a suffix
    def ids(variants):
        return {f"{v}_{n}c_lam{lam}_s{s}" for v, lam in variants for n in (3, 2) for s in (42, 43, 44)}

    assert {c.run_id for c in matrix.plan("r1")} == ids([("birnn_attn", "0"), ("birnn_hatexplain", "100")])
    assert {c.run_id for c in matrix.plan("r2")} == ids([("bert", "0"), ("bert_hatexplain", "100"),
                                                         ("bert_hatexplain", "0.001")])


R2_RUN_IDS = [  # in plan order: variant and lambda, then classes, then seed
    "bert_3c_lam0_s42", "bert_3c_lam0_s43", "bert_3c_lam0_s44",
    "bert_2c_lam0_s42", "bert_2c_lam0_s43", "bert_2c_lam0_s44",
    "bert_hatexplain_3c_lam100_s42", "bert_hatexplain_3c_lam100_s43", "bert_hatexplain_3c_lam100_s44",
    "bert_hatexplain_2c_lam100_s42", "bert_hatexplain_2c_lam100_s43", "bert_hatexplain_2c_lam100_s44",
    "bert_hatexplain_3c_lam0.001_s42", "bert_hatexplain_3c_lam0.001_s43", "bert_hatexplain_3c_lam0.001_s44",
    "bert_hatexplain_2c_lam0.001_s42", "bert_hatexplain_2c_lam0.001_s43", "bert_hatexplain_2c_lam0.001_s44",
]


def test_presets_r1_r2_run_ids_unchanged():
    """Option 2's settings leave the 12 R1 and 18 R2 run ids as they were; a committed R1 result.json, written before
    att_loss existed, still reads as its planned run (the field takes its default)."""
    from hxrepro.config import TrainConfig, config_differences

    assert [cfg.run_id for cfg in matrix.plan("r2")] == R2_RUN_IDS
    committed = REPO / "results" / "r1"
    r1 = matrix.plan("r1")
    assert sorted(cfg.run_id for cfg in r1) == sorted(path.name for path in committed.iterdir() if path.is_dir())
    for cfg in r1:
        stored = json.loads((committed / cfg.run_id / RESULT_FILE).read_text(encoding="utf8"))
        old = {name: value for name, value in stored["config"].items() if name != "att_loss"}
        for config in (old, {**old, "att_loss": "auto"}):
            assert TrainConfig(**config).run_id == stored["run_id"] == cfg.run_id
            assert config_differences(config, cfg) == []
    r0 = json.loads((REPO / "results" / "r0" / RESULT_FILE).read_text(encoding="utf8"))
    assert TrainConfig(**r0["config"]).run_id == r0["run_id"] == "bert_hatexplain_released_3c_lam0_s42"


def test_plan_overrides_reach_every_config():
    r2 = matrix.plan("r2", seeds=[42], config_dir=REPO / "configs", epochs=1, limit=32)
    assert {(c.epochs, c.limit) for c in r2} == {(1, 32)}
    assert all(c.run_id.endswith("_lim32_ep1") for c in r2)  # never the name of a planned run


R1_RUN_IDS = [  # in plan order: variant, then classes, then seed
    "birnn_attn_3c_lam0_s42", "birnn_attn_3c_lam0_s43", "birnn_attn_3c_lam0_s44",
    "birnn_attn_2c_lam0_s42", "birnn_attn_2c_lam0_s43", "birnn_attn_2c_lam0_s44",
    "birnn_hatexplain_3c_lam100_s42", "birnn_hatexplain_3c_lam100_s43", "birnn_hatexplain_3c_lam100_s44",
    "birnn_hatexplain_2c_lam100_s42", "birnn_hatexplain_2c_lam100_s43", "birnn_hatexplain_2c_lam100_s44",
]
# R1 and R2 as the matrix planned them before its presets had settings per entry: (variant, lambda or None for the
# YAML's), each with 3 then 2 classes and every seed.
OLD_PRESETS = {"r1": (("birnn_attn", None), ("birnn_hatexplain", None)),
               "r2": (("bert", None), ("bert_hatexplain", 100.0), ("bert_hatexplain", 0.001))}


def _old_plan(preset, seeds, **extra):
    configs = []
    for variant, lam in OLD_PRESETS[preset]:
        for num_classes in (3, 2):
            for seed in seeds:
                overrides = dict(num_classes=num_classes, seed=seed, **extra)
                if lam is not None:
                    overrides["att_lambda"] = lam
                configs.append(load_config(REPO / "configs" / f"{variant}.yaml", **overrides))
    return configs


@pytest.mark.parametrize("preset", ["r1", "r2"])
def test_r1_and_r2_plan_the_same_configurations_in_the_same_order(preset):
    for seeds, extra in (((42, 43, 44), {}), ((7,), {}), ((42,), {"epochs": 1, "limit": 32})):
        assert matrix.plan(preset, seeds, **extra) == _old_plan(preset, seeds, **extra)
    assert [cfg.run_id for cfg in matrix.plan(preset)] == {"r1": R1_RUN_IDS, "r2": R2_RUN_IDS}[preset]


def _run_ids(variant, classes, lam, suffix="", seeds=(42, 43, 44)):
    return [f"{variant}_{n}c_lam{lam}_s{seed}{suffix}" for n in classes for seed in seeds]


# The runs of each preset of Option 2 and Davidson, in plan order (plan section Task 7).
PHASE2_RUN_IDS = {
    "opt2_birnn": [*_run_ids("birnn_hatexplain", (3, 2), "100", "_ce_tau0.2"),  # proposed
                   *_run_ids("birnn_hatexplain", (3,), "100", "_ce"),  # b1_only
                   *_run_ids("birnn_hatexplain", (3,), "100", "_tau0.2"),  # b2_only
                   # lambda sensitivity: lambda 1 then 10, as_run then proposed, 3 classes, seed 42
                   "birnn_hatexplain_3c_lam1_s42", "birnn_hatexplain_3c_lam1_s42_ce_tau0.2",
                   "birnn_hatexplain_3c_lam10_s42", "birnn_hatexplain_3c_lam10_s42_ce_tau0.2"],
    "ablation_birnn": _run_ids("birnn_hatexplain", (3, 2), "0"),
    "opt2_bert": _run_ids("bert_hatexplain", (3, 2), "100", "_ce_tau0.2"),
    "opt2_bert_2x2": [*_run_ids("bert_hatexplain", (3,), "100", "_ce"),
                      *_run_ids("bert_hatexplain", (3,), "100", "_tau0.2")],
    "ablation_bert": _run_ids("bert_hatexplain", (3, 2), "0"),
    # BERT's lambda sensitivity (spec section 12.1): as opt2_birnn's, lambda 1 then 10, as_run then proposed
    "opt2_bert_lambda": ["bert_hatexplain_3c_lam1_s42", "bert_hatexplain_3c_lam1_s42_ce_tau0.2",
                         "bert_hatexplain_3c_lam10_s42", "bert_hatexplain_3c_lam10_s42_ce_tau0.2"],
    "davidson_birnn": _run_ids("birnn_attn", (3,), "0", "_davidson"),
    "davidson_bert": _run_ids("bert", (3,), "0", "_davidson"),
}


@pytest.mark.parametrize("preset, size", [("opt2_birnn", 16), ("ablation_birnn", 6), ("opt2_bert", 6),
                                          ("opt2_bert_2x2", 6), ("ablation_bert", 6), ("opt2_bert_lambda", 4),
                                          ("davidson_birnn", 3), ("davidson_bert", 3)])
def test_phase2_presets_plan_their_runs(preset, size):
    configs = matrix.plan(preset)
    assert len(configs) == size and [cfg.run_id for cfg in configs] == PHASE2_RUN_IDS[preset]
    assert all(cfg.mode == "faithful" for cfg in configs)


def test_phase2_presets_supervise_the_attention_as_their_block_says():
    for preset in ("opt2_birnn", "opt2_bert", "opt2_bert_2x2", "opt2_bert_lambda"):
        assert all(cfg.train_att for cfg in matrix.plan(preset)), preset
    for preset in ("ablation_birnn", "ablation_bert", "davidson_birnn", "davidson_bert"):
        assert all(not cfg.train_att and cfg.att_lambda == 0 for cfg in matrix.plan(preset)), preset
    # an ablation run is the lambda-100 run of R1 or R2 with the supervision switched off, nothing else
    for preset, planned in (("ablation_birnn", matrix.plan("r1")[6:]), ("ablation_bert", matrix.plan("r2")[6:12])):
        assert [replace(cfg, train_att=True, att_lambda=100.0) for cfg in matrix.plan(preset)] == planned, preset
    davidson_runs = [cfg for preset in ("davidson_birnn", "davidson_bert") for cfg in matrix.plan(preset)]
    assert {cfg.dataset for cfg in davidson_runs} == {"davidson"}


def test_preset_entries_without_seeds_take_the_command_line_seeds():
    assert [cfg.run_id for cfg in matrix.plan("opt2_birnn", seeds=[7])] == [
        *_run_ids("birnn_hatexplain", (3, 2), "100", "_ce_tau0.2", seeds=(7,)),
        *_run_ids("birnn_hatexplain", (3,), "100", "_ce", seeds=(7,)),
        *_run_ids("birnn_hatexplain", (3,), "100", "_tau0.2", seeds=(7,)),
        *PHASE2_RUN_IDS["opt2_birnn"][-4:]]  # the lambda sensitivity has seed 42 of its own
    assert [cfg.run_id for cfg in matrix.plan("davidson_bert", seeds=[43])] == ["bert_3c_lam0_s43_davidson"]


def test_no_two_presets_plan_the_same_run():
    ids = [cfg.run_id for preset in matrix.PRESETS for cfg in matrix.plan(preset)]
    assert len(ids) == len(set(ids))
    assert set(matrix.PRESETS) == {"r1", "r2", *PHASE2_RUN_IDS}


def test_every_planned_run_builds_its_configuration_within_the_bounds():
    """TrainConfig refuses a lambda that is negative or not finite, a count below 1 (epochs, limit, batch size), a
    max_length below 2, a seed outside numpy's range and lambda 0 with attention supervision (the ablation's run id):
    no run that a preset plans is one of them, with the seeds of the plan or a smoke matrix's epochs and limit, and
    each still reads back from the config its result.json stores."""
    from hxrepro.config import TrainConfig

    for extra in ({}, {"epochs": 1, "limit": 16}):
        for preset in matrix.PRESETS:
            configs = matrix.plan(preset, **extra)
            assert configs and [TrainConfig(**asdict(cfg)) for cfg in configs] == configs, preset
            assert not [cfg.run_id for cfg in configs if cfg.train_att and cfg.att_lambda == 0], preset


def test_the_lambda_grid_of_the_selection_is_planned_by_r1_and_opt2_birnn():
    planned = {cfg.run_id for preset in ("r1", "opt2_birnn") for cfg in matrix.plan(preset)}
    for arm in selection.LAMBDA_ARMS:
        for lam in selection.GRID:
            cfg = load_config(REPO / "configs" / "birnn_hatexplain.yaml", **selection.ARMS[arm], att_lambda=lam)
            assert cfg.run_id in planned, (arm, lam)


def _lambda_grid(runs, best, variant="birnn_hatexplain", **overrides):
    """Finished seed-42 3-class runs of the lambda grid of ``variant`` for the arms as_run and proposed; ``best``
    (arm -> lambda, or a tuple of lambdas that tie) has the highest val macro-F1 of each arm."""
    for arm, settings in (("as_run", {}), ("proposed", {"att_loss": "ce", "tau": 0.2})):
        top = best[arm] if isinstance(best[arm], tuple) else (best[arm],)
        for lam in (1.0, 10.0, 100.0):
            cfg = load_config(REPO / "configs" / f"{variant}.yaml", att_lambda=lam, **settings, **overrides)
            (runs / cfg.run_id).mkdir(parents=True)
            result = {"run_id": cfg.run_id, "config": asdict(cfg), "test": {"macro_f1": 0.5}, "best_epoch": 1,
                      "epochs": [{"epoch": 1, "val": {"macro_f1": 0.7 if lam in top else 0.6}}]}
            (runs / cfg.run_id / RESULT_FILE).write_text(json.dumps(result), encoding="utf8")


def test_opt2_birnn_best_is_planned_from_the_lambda_grid_in_the_runs_directory(tmp_path, capsys):
    with pytest.raises(ValueError, match="runs_dir"):
        matrix.plan("opt2_birnn_best")
    assert matrix.main(["--preset", "opt2_birnn_best", "--runs-dir", str(tmp_path), "--dry-run"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("run_matrix: error: ") and "birnn_hatexplain_3c_lam1_s42" in err  # grid not trained yet
    _lambda_grid(tmp_path, {"as_run": 10.0, "proposed": 100.0})
    configs = matrix.plan("opt2_birnn_best", runs_dir=tmp_path)
    assert configs == selection.conditional_configs(tmp_path, record=False)
    assert [cfg.run_id for cfg in configs] == _run_ids("birnn_hatexplain", (3, 2), "10")
    assert matrix.main(["--preset", "opt2_birnn_best", "--runs-dir", str(tmp_path), "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "done  birnn_hatexplain_3c_lam10_s42" in printed  # the sensitivity run of seed 42 is not trained again
    assert "6 runs, 5 to train, 0 in conflict" in printed
    assert not (tmp_path / selection.SELECTION_FILE).exists()  # neither a plan nor a dry run records the choice
    assert matrix.plan("opt2_birnn_best", runs_dir=tmp_path, only=["birnn_hatexplain_2c_lam10_s43"]) == [configs[4]]


def test_a_shortened_opt2_birnn_best_reads_the_shortened_grid(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(paths, "runs_dir", lambda: tmp_path / "runs")
    assert matrix.main(["--preset", "opt2_birnn_best", "--epochs", "1", "--limit", "16", "--dry-run"]) == 2
    err = capsys.readouterr().err
    assert "birnn_hatexplain_3c_lam1_s42_lim16_ep1" in err and str(tmp_path / "runs" / "smoke") in err
    _lambda_grid(tmp_path / "runs" / "smoke", {"as_run": 1.0, "proposed": 100.0}, epochs=1, limit=16)
    assert [cfg.run_id for cfg in matrix.plan("opt2_birnn_best", seeds=[42], epochs=1, limit=16,
                                              runs_dir=tmp_path / "runs" / "smoke")] == [
        "birnn_hatexplain_3c_lam1_s42_lim16_ep1", "birnn_hatexplain_2c_lam1_s42_lim16_ep1"]


# --- BERT-HateXplain's lambda block (spec section 4.3, its two rows added in section 12.1) ---------------------------

BEST_LAMBDA_PRESETS = {"opt2_birnn_best": "birnn_hatexplain", "opt2_bert_best": "bert_hatexplain"}
# What the refusal of a conditional preset before its grid is trained names: the presets that train the grid.
GRID_HINTS = {"birnn_hatexplain": "--preset opt2_birnn; lambda 100 of as_run: --preset r1",
              "bert_hatexplain": "--preset opt2_bert_lambda; lambda 100 of as_run: --preset r2; "
                                 "lambda 100 of proposed: --preset opt2_bert"}


def test_the_bert_lambda_grid_is_planned_by_r2_opt2_bert_and_opt2_bert_lambda():
    # lambda 100: R2's run (as_run) and opt2_bert's (proposed); lambda 1 and 10: opt2_bert_lambda, which keeps the
    # selection's seed whatever the seeds of the command line
    assert matrix.plan("opt2_bert_lambda", seeds=[7]) == matrix.plan("opt2_bert_lambda")
    preset_of = {("as_run", 100.0): "r2", ("proposed", 100.0): "opt2_bert"}
    for arm in selection.LAMBDA_ARMS:
        for lam in selection.GRID:
            cfg = load_config(REPO / "configs" / "bert_hatexplain.yaml", **selection.ARMS[arm], att_lambda=lam)
            assert cfg in matrix.plan(preset_of.get((arm, lam), "opt2_bert_lambda")), (arm, lam)


def test_opt2_bert_best_is_planned_from_the_bert_lambda_grid(monkeypatch, tmp_path, capsys):
    with pytest.raises(ValueError, match="runs_dir"):
        matrix.plan("opt2_bert_best")
    _lambda_grid(tmp_path, {"as_run": 10.0, "proposed": (1.0, 100.0)}, "bert_hatexplain")  # proposed: a tie, 100
    configs = matrix.plan("opt2_bert_best", runs_dir=tmp_path)
    assert configs == selection.conditional_configs(tmp_path, variant="bert_hatexplain", record=False)
    assert [cfg.run_id for cfg in configs] == _run_ids("bert_hatexplain", (3, 2), "10")  # as_run's lambda* only
    assert [cfg.run_id for cfg in matrix.plan("opt2_bert_best", seeds=[7], runs_dir=tmp_path)] == [
        "bert_hatexplain_3c_lam10_s7", "bert_hatexplain_2c_lam10_s7"]
    assert matrix.main(["--preset", "opt2_bert_best", "--runs-dir", str(tmp_path), "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "done  bert_hatexplain_3c_lam10_s42" in printed  # opt2_bert_lambda's seed-42 run is not trained again
    assert "6 runs, 5 to train, 0 in conflict" in printed
    _lambda_grid(tmp_path / "kept", {"as_run": (1.0, 100.0), "proposed": 100.0}, "bert_hatexplain")
    assert matrix.plan("opt2_bert_best", runs_dir=tmp_path / "kept") == []  # both arms keep lambda 100
    runner = FakeRunner()
    monkeypatch.setattr(matrix, "CliRunner", lambda: runner)
    assert matrix.main(["--preset", "opt2_bert_best", "--runs-dir", str(tmp_path / "kept")]) == 0 and not runner.calls
    record = json.loads((tmp_path / "kept" / "lambda_selection_bert_hatexplain.json").read_text(encoding="utf8"))
    assert record["conditional_runs"] == [] and {arm: record["arms"][arm]["selected_lambda"] for arm in (
        "as_run", "proposed")} == {"as_run": 100.0, "proposed": 100.0}  # a matrix of no run still records why


@pytest.mark.parametrize("preset, variant", BEST_LAMBDA_PRESETS.items())
def test_a_conditional_preset_is_refused_until_its_grid_is_trained(monkeypatch, tmp_path, capsys, preset, variant):
    _lambda_grid(tmp_path, {"as_run": 10.0, "proposed": 100.0}, variant)
    lacking = [load_config(REPO / "configs" / f"{variant}.yaml", **selection.ARMS[arm], att_lambda=lam).run_id
               for arm, lam in (("as_run", 1.0), ("proposed", 10.0))]
    for run_id in lacking:
        shutil.rmtree(tmp_path / run_id)
    with pytest.raises(selection.GridIncomplete) as incomplete:
        matrix.plan(preset, runs_dir=tmp_path)
    assert list(incomplete.value.missing) == lacking  # every run the grid lacks, both arms
    runner = FakeRunner()
    monkeypatch.setattr(matrix, "CliRunner", lambda: runner)
    for dry_run in (["--dry-run"], []):
        assert matrix.main(["--preset", preset, "--runs-dir", str(tmp_path), *dry_run]) == 2
        err = capsys.readouterr().err
        assert err.startswith("run_matrix: error: ") and all(run_id in err for run_id in lacking)
        assert f"train them first (scripts/run_matrix.py {GRID_HINTS[variant]})" in err
    assert runner.calls == [] and not [path for path in tmp_path.iterdir() if path.is_file()]  # no record, no lock


def test_a_run_id_names_one_configuration_across_every_preset(tmp_path):
    assert matrix.BEST_LAMBDA_PRESETS == BEST_LAMBDA_PRESETS
    assert set(matrix.PRESET_NAMES) == {*matrix.PRESETS, *BEST_LAMBDA_PRESETS}
    static = [cfg for preset in matrix.PRESETS for cfg in matrix.plan(preset)]
    by_id = {cfg.run_id: cfg for cfg in static}
    assert len(by_id) == len(static)  # no static preset plans a run of another, nor one run twice
    conditional = []
    for best in ({"as_run": 1.0, "proposed": 10.0}, {"as_run": 10.0, "proposed": 1.0}):  # every lambda* that plans runs
        for preset, variant in BEST_LAMBDA_PRESETS.items():
            runs = tmp_path / f"{preset}_{best['as_run']:g}"
            _lambda_grid(runs, best, variant)
            conditional += matrix.plan(preset, runs_dir=runs)
    assert len({cfg.run_id for cfg in conditional}) == len(conditional) == 2 * 2 * 12
    shared = [cfg for cfg in conditional if cfg.run_id in by_id]
    assert all(cfg == by_id[cfg.run_id] for cfg in shared)  # the very same run, never another configuration
    # what a conditional block shares with the other presets: its grid's seed-42 3-class runs, found done
    assert {cfg.run_id for cfg in shared} == {*PHASE2_RUN_IDS["opt2_birnn"][-4:], *PHASE2_RUN_IDS["opt2_bert_lambda"]}


@pytest.mark.parametrize("preset, variant", BEST_LAMBDA_PRESETS.items())
def test_only_an_executing_matrix_records_the_choice_of_lambda(monkeypatch, tmp_path, capsys, preset, variant):
    record = tmp_path / selection.SELECTION_FILES[variant]
    _lambda_grid(tmp_path, {"as_run": 10.0, "proposed": 100.0}, variant)
    args = ["--preset", preset, "--runs-dir", str(tmp_path)]
    assert matrix.main([*args, "--dry-run"]) == 0 and matrix.plan(preset, runs_dir=tmp_path)
    assert not record.exists()  # listing the plan writes nothing
    record.write_bytes(b"an earlier record\n")
    assert matrix.main([*args, "--dry-run"]) == 0 and matrix.plan(preset, runs_dir=tmp_path)
    (tmp_path / ".matrix.lock").write_text("pid 4242\n", encoding="utf8")  # another matrix holds the directory
    runner = FakeRunner()
    monkeypatch.setattr(matrix, "CliRunner", lambda: runner)
    assert matrix.main(args) == 2 and runner.calls == []
    assert record.read_bytes() == b"an earlier record\n"  # neither a dry run nor a refused matrix rewrites it
    (tmp_path / ".matrix.lock").unlink()

    class Recorded(FakeRunner):
        def _call(self, step, run_id):
            assert json.loads(record.read_text(encoding="utf8"))["seeds"] == [42, 43]  # written before any step
            super()._call(step, run_id)

    monkeypatch.setattr(matrix, "CliRunner", Recorded)
    assert matrix.main([*args, "--seeds", "42", "43"]) == 0
    written = json.loads(record.read_text(encoding="utf8"))
    assert (written["variant"], written["seeds"]) == (variant, [42, 43])
    assert written["conditional_runs"] == _run_ids(variant, (3, 2), "10", seeds=(42, 43))
    assert {arm: written["arms"][arm]["selected_lambda"] for arm in selection.LAMBDA_ARMS} == {
        "as_run": 10.0, "proposed": 100.0}
    assert [path.name for path in tmp_path.iterdir() if path.is_file()] == [record.name]  # the other variant's: none


def test_only_keeps_the_runs_it_names_in_plan_order_and_refuses_any_other():
    r2 = matrix.plan("r2", seeds=[42])
    assert matrix.plan("r2", seeds=[42], only=[r2[4].run_id, r2[1].run_id, r2[4].run_id]) == [r2[1], r2[4]]
    with pytest.raises(ValueError, match="bert_3c_lam0_s43") as refused:  # seed 43 is not planned
        matrix.plan("r2", seeds=[42], only=["bert_3c_lam0_s42", "bert_3c_lam0_s43", "bert_3c_lam0_s42_davidson"])
    assert "bert_3c_lam0_s42_davidson" in str(refused.value) and "'r2'" in str(refused.value)
    assert "bert_3c_lam0_s42," not in str(refused.value)


def test_matrix_main_runs_only_the_runs_it_is_given(monkeypatch, tmp_path, capsys):
    specs = matrix.plan("r1", seeds=[42])
    runner = FakeRunner()
    monkeypatch.setattr(matrix, "CliRunner", lambda: runner)
    args = ["--preset", "r1", "--seeds", "42", "--runs-dir", str(tmp_path)]
    assert matrix.main([*args, "--only", specs[3].run_id]) == 0
    assert runner.calls == [("train", specs[3].run_id), ("bias", specs[3].run_id)]
    assert matrix.main([*args, "--only", specs[0].run_id, "birnn_attn_3c_lam0_s43"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("run_matrix: error: ") and "birnn_attn_3c_lam0_s43" in err
    assert len(runner.calls) == 2 and not (tmp_path / ".matrix.lock").exists()  # refused before any run


def test_matrix_skips_completed_and_redoes_partial(tmp_path):
    specs = matrix.plan("r1", seeds=[42], config_dir=REPO / "configs")
    done, partial = specs[0], specs[1]
    _finished(tmp_path / done.run_id, done)
    (tmp_path / partial.run_id).mkdir()
    for name in ("eraser_scores.json", "bias_scores.json"):  # the post-processing of the finished run is there too
        (tmp_path / done.run_id / name).write_text("{}", encoding="utf8")
    (tmp_path / partial.run_id / "model.pt").write_bytes(b"half")  # directory without a valid result.json
    runner = FakeRunner()
    matrix.execute([done, partial], tmp_path, runner)
    assert not any(name == done.run_id for _, name in runner.calls)
    assert ("train", partial.run_id) in runner.calls


def test_matrix_runs_explain_for_3_classes_and_bias_for_2(tmp_path):
    specs = matrix.plan("r1", seeds=[42], config_dir=REPO / "configs")
    runner = FakeRunner()
    matrix.execute(specs, tmp_path, runner)
    for cfg in specs:
        step = "explain" if cfg.num_classes == 3 else "bias"
        other = "bias" if step == "explain" else "explain"
        assert (step, cfg.run_id) in runner.calls and (other, cfg.run_id) not in runner.calls
    again = FakeRunner()  # a second pass finds everything done and calls nothing
    matrix.execute(specs, tmp_path, again)
    assert again.calls == []


def test_matrix_finishes_missing_post_processing(tmp_path):
    cfg = matrix.plan("r1", seeds=[42], config_dir=REPO / "configs")[0]
    assert cfg.num_classes == 3
    _finished(tmp_path / cfg.run_id, cfg)
    runner = FakeRunner()
    matrix.execute([cfg], tmp_path, runner)
    assert runner.calls == [("explain", cfg.run_id)]


@pytest.mark.parametrize("content", ["", "{", json.dumps({"epochs": []}), json.dumps([1])])
def test_invalid_result_is_incomplete(tmp_path, content):
    cfg = matrix.plan("r1", seeds=[42], config_dir=REPO / "configs")[0]
    (tmp_path / RESULT_FILE).write_text(content, encoding="utf8")
    assert not matrix.is_complete(tmp_path, cfg)
    assert not matrix.is_complete(tmp_path / "missing", cfg)


def test_a_finished_run_of_another_config_is_never_taken_for_the_planned_one(tmp_path):
    cfg = matrix.plan("r1", seeds=[42], config_dir=REPO / "configs")[0]
    run = tmp_path / cfg.run_id
    _finished(run, replace(cfg, limit=32, epochs=1))  # e.g. a smoke run left by an older version
    with pytest.raises(matrix.RunConflict) as conflict:
        matrix.is_complete(run, cfg)
    message = str(conflict.value)
    assert str(run) in message and "limit=32" in message and "epochs=1" in message
    (run / RESULT_FILE).write_text(json.dumps({"test": {}}), encoding="utf8")  # no config to compare
    with pytest.raises(matrix.RunConflict, match="config"):
        matrix.is_complete(run, cfg)


def test_a_finished_run_of_the_planned_config_is_complete(tmp_path):
    cfg = matrix.plan("r1", seeds=[42], config_dir=REPO / "configs")[0]
    _finished(tmp_path, replace(cfg, device="cuda"))  # trained elsewhere: the device is not part of the run
    assert matrix.is_complete(tmp_path, cfg)
    result = json.loads((tmp_path / RESULT_FILE).read_text(encoding="utf8"))
    del result["config"]["tau"]  # a result.json from before the field existed: its default applies
    (tmp_path / RESULT_FILE).write_text(json.dumps(result), encoding="utf8")
    assert matrix.is_complete(tmp_path, cfg)


def test_config_differences_ignores_the_device_and_reads_missing_fields_as_defaults():
    from hxrepro import config

    cfg = load_config(REPO / "configs" / "birnn_hatexplain.yaml", seed=43)
    stored = {**asdict(cfg), "device": "cuda"}  # trained elsewhere: the device is not part of the run
    assert config.config_differences(stored, cfg) == []
    del stored["tau"]  # a result.json from before the field existed: its default applies
    assert config.config_differences(stored, cfg) == []
    stored["hidden_size"] = 128
    assert config.config_differences(stored, cfg) == ["hidden_size=128 (planned 64)"]
    assert config.config_differences(None, cfg) and config.config_differences({"variant": "x"}, cfg)
    assert matrix.config_differences is config.config_differences  # the matrix and the report compare alike


def test_config_differences_compares_the_attention_loss_a_run_trains_with(tmp_path):
    # att_loss "auto" stands for the loss of the mode: a run given that loss by name is the planned run, as its run
    # id (no suffix) and directory say, so the matrix takes it as complete; another loss is another run
    from hxrepro import config

    cfg = matrix.plan("r1", seeds=[42], config_dir=REPO / "configs")[-1]
    assert cfg.variant == "birnn_hatexplain" and cfg.att_loss == "auto"
    named = replace(cfg, att_loss="faithful")
    assert named.run_id == cfg.run_id and config.config_differences(asdict(named), cfg) == []
    _finished(tmp_path / cfg.run_id, named)
    assert matrix.is_complete(tmp_path / cfg.run_id, cfg)
    assert config.config_differences(asdict(replace(cfg, att_loss="ce")), cfg) == ["att_loss='ce' (planned 'faithful')"]
    paper = replace(cfg, mode="paper")
    assert config.config_differences(asdict(replace(paper, att_loss="ce")), paper) == []
    assert config.config_differences(asdict(replace(paper, att_loss="faithful")), paper) == [
        "att_loss='faithful' (planned 'ce')"]


def test_a_smoke_matrix_does_not_stand_in_for_the_planned_runs(tmp_path):
    smoke = matrix.plan("r1", config_dir=REPO / "configs", epochs=1, limit=32)
    real = matrix.plan("r1", config_dir=REPO / "configs")
    matrix.execute(smoke, tmp_path, FakeRunner())
    runner = FakeRunner()
    matrix.execute(real, tmp_path, runner)
    assert [run_id for step, run_id in runner.calls if step == "train"] == [cfg.run_id for cfg in real]


def test_matrix_keeps_going_after_a_failing_step(tmp_path, capsys):
    specs = matrix.plan("r1", seeds=[42], config_dir=REPO / "configs")
    broken_train, broken_explain = specs[0].run_id, specs[2].run_id  # two 3-class runs
    runner = FakeRunner(fail={("train", broken_train), ("explain", broken_explain)})
    failures = matrix.execute(specs, tmp_path, runner)
    assert failures == [(broken_train, "train", "RuntimeError", "train broke"),
                        (broken_explain, "explain", "RuntimeError", "explain broke")]
    assert [run_id for step, run_id in runner.calls if step == "train"] == [c.run_id for c in specs]
    assert ("explain", broken_train) not in runner.calls  # no post-processing for a run that was not trained
    assert {("bias", specs[1].run_id), ("bias", specs[3].run_id)} <= set(runner.calls)
    summary = capsys.readouterr().out.splitlines()[-2:]
    assert broken_train in summary[0] and "train" in summary[0] and "RuntimeError: train broke" in summary[0]
    assert broken_explain in summary[1] and "explain" in summary[1] and "RuntimeError: explain broke" in summary[1]


def test_matrix_records_a_conflicting_directory_and_goes_on(tmp_path):
    conflicting, other = matrix.plan("r1", seeds=[42], config_dir=REPO / "configs")[:2]
    _finished(tmp_path / conflicting.run_id, replace(conflicting, epochs=1))
    runner = FakeRunner()
    failures = matrix.execute([conflicting, other], tmp_path, runner)
    assert [(f.run_id, f.step, f.error_type) for f in failures] == [(conflicting.run_id, "train", "RunConflict")]
    assert runner.calls == [("train", other.run_id), ("bias", other.run_id)]


def test_matrix_main_exits_non_zero_when_a_step_failed(monkeypatch, tmp_path):
    cfg = matrix.plan("r1", seeds=[42], config_dir=REPO / "configs")[0]
    args = ["--preset", "r1", "--seeds", "42", "--runs-dir", str(tmp_path)]
    monkeypatch.setattr(matrix, "CliRunner", lambda: FakeRunner(fail={("explain", cfg.run_id)}))
    assert matrix.main(args) == 1
    runner = FakeRunner()
    monkeypatch.setattr(matrix, "CliRunner", lambda: runner)
    assert matrix.main(args) == 0 and runner.calls == [("explain", cfg.run_id)]  # the next pass redoes it


def test_a_second_matrix_on_the_same_runs_directory_is_refused(monkeypatch, tmp_path, capsys):
    specs = matrix.plan("r1", seeds=[42], config_dir=REPO / "configs")
    lock = tmp_path / ".matrix.lock"
    lock.write_text("pid 4242\n", encoding="utf8")  # a matrix running there
    runner = FakeRunner()
    with pytest.raises(matrix.MatrixLocked, match="another run matrix") as locked:
        matrix.execute(specs, tmp_path, runner)
    assert str(lock) in str(locked.value) and runner.calls == []
    monkeypatch.setattr(matrix, "CliRunner", lambda: runner)
    assert matrix.main(["--preset", "r1", "--seeds", "42", "--runs-dir", str(tmp_path)]) == 2
    assert "another run matrix" in capsys.readouterr().err and runner.calls == []
    lock.unlink()

    class Interrupted(FakeRunner):
        def train(self, cfg, out_dir):
            assert lock.exists()  # held while the matrix runs
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        matrix.execute(specs, tmp_path, Interrupted())
    assert not lock.exists()  # and removed when it stops
    matrix.execute(specs, tmp_path, FakeRunner())
    assert not lock.exists()


@pytest.mark.data("word_cache")
def test_matrix_shows_the_progress_of_training(monkeypatch, tmp_path, capsys):
    from hxrepro import train

    class Trainer(FakeRunner):  # the real training step; the post-processing stays fake
        def train(self, cfg, out_dir):
            self.calls.append(("train", cfg.run_id))
            train.run(cfg, out_dir, vectors={"unk": np.zeros(300, dtype=np.float32)})

    monkeypatch.setattr(matrix, "CliRunner", Trainer)
    root = logging.getLogger()
    handlers, level = root.handlers, root.level
    root.handlers = []  # what `python scripts/run_matrix.py` starts from: no handler, level WARNING
    root.setLevel(logging.WARNING)
    try:
        code = matrix.main(["--preset", "r1", "--seeds", "42", "--limit", "16", "--epochs", "1",
                            "--runs-dir", str(tmp_path)])
    finally:
        root.handlers = handlers
        root.setLevel(level)
    assert code == 0
    err = capsys.readouterr().err
    for cfg in matrix.plan("r1", seeds=[42], epochs=1, limit=16):
        assert f"{cfg.run_id} epoch 1/1: train loss" in err and f"{cfg.run_id}: kept epoch 1" in err


def test_dry_run_lists_done_todo_and_conflicting_runs(tmp_path, capsys):
    done, other, todo, *_ = matrix.plan("r1", seeds=[42], config_dir=REPO / "configs")
    _finished(tmp_path / done.run_id, done)
    _finished(tmp_path / other.run_id, replace(other, class_weights="test"))
    assert matrix.main(["--preset", "r1", "--seeds", "42", "--runs-dir", str(tmp_path), "--dry-run"]) == 0
    states = {line.split()[1]: line.split()[0] for line in capsys.readouterr().out.splitlines()
              if line.startswith(("done", "todo", "conflict"))}
    assert states[done.run_id] == "done" and states[other.run_id] == "conflict" and states[todo.run_id] == "todo"


def test_every_run_is_cross_evaluated_once_davidson_is_there(tmp_path, davidson_caches):
    specs = matrix.plan("r1", seeds=[42])
    runner = FakeRunner()
    assert matrix.execute(specs, tmp_path, runner) == []
    assert runner.calls == [call for cfg in specs for call in (
        ("train", cfg.run_id), ("explain" if cfg.num_classes == 3 else "bias", cfg.run_id), ("crosseval", cfg.run_id))]
    again = FakeRunner()  # davidson_eval.json is there now
    matrix.execute(specs, tmp_path, again)
    assert again.calls == []


def test_without_the_davidson_cache_no_run_is_cross_evaluated(tmp_path):
    runner = FakeRunner()
    matrix.execute(matrix.plan("r1", seeds=[42]) + matrix.plan("davidson_birnn", seeds=[42]), tmp_path, runner)
    assert runner.calls and all(step != "crosseval" for step, _ in runner.calls)


def test_a_run_is_cross_evaluated_with_the_davidson_cache_of_its_token_mode(tmp_path):
    word = davidson.cache_path("word")
    word.parent.mkdir(parents=True)
    word.write_bytes(b"")  # no BERT cache
    birnn, bert = matrix.plan("r1", seeds=[42])[0], matrix.plan("r2", seeds=[42])[0]
    runner = FakeRunner()
    matrix.execute([birnn, bert], tmp_path, runner)
    assert [run_id for step, run_id in runner.calls if step == "crosseval"] == [birnn.run_id]
    assert (matrix.davidson_cache(birnn), matrix.davidson_cache(bert)) == (word, davidson.cache_path("bert"))


def _r1_before_phase_2(cfg, runs_dir):
    """The run of R1 ``cfg`` copied into ``runs_dir`` as results/r1 held it before phase 2, its result.json and its
    ERASER or bias scores, without the cross evaluation and per-post files that Task 14 archived beside them; returns
    the committed folder."""
    committed = REPO / "results" / "r1" / cfg.run_id
    (runs_dir / cfg.run_id).mkdir()
    for name in (RESULT_FILE, "eraser_scores.json", "bias_scores.json"):
        if (committed / name).is_file():
            shutil.copy(committed / name, runs_dir / cfg.run_id / name)
    return committed


def test_an_old_run_without_the_new_fields_only_gets_its_cross_evaluation(tmp_path, davidson_caches):
    specs = matrix.plan("r1")
    for cfg in specs:  # R1 as committed in phase 1: result.json and its ERASER or bias scores
        committed = _r1_before_phase_2(cfg, tmp_path)
        stored = json.loads((committed / RESULT_FILE).read_text(encoding="utf8"))["config"]
        assert not {"att_loss", "dataset"} & stored.keys()  # written before these fields existed
    runner = FakeRunner()
    assert matrix.execute(specs, tmp_path, runner) == []  # no RunConflict: the missing fields take their defaults
    assert runner.calls == [("crosseval", cfg.run_id) for cfg in specs]  # nothing trained again


def test_a_run_trained_on_davidson_is_never_explained_nor_scored_for_bias(tmp_path, davidson_caches):
    specs = matrix.plan("davidson_birnn", seeds=[42]) + matrix.plan("davidson_bert", seeds=[42])
    runner = FakeRunner()
    assert matrix.execute(specs, tmp_path, runner) == []
    assert runner.calls == [call for cfg in specs for call in (("train", cfg.run_id), ("crosseval", cfg.run_id))]


def test_a_failing_cross_evaluation_is_recorded_and_the_matrix_goes_on(tmp_path, davidson_caches):
    specs = matrix.plan("r1", seeds=[42])
    first, second = specs[0].run_id, specs[2].run_id  # two 3-class runs
    runner = FakeRunner(fail={("crosseval", first), ("explain", second)})
    failures = matrix.execute(specs, tmp_path, runner)
    assert failures == [(first, "crosseval", "RuntimeError", "crosseval broke"),
                        (second, "explain", "RuntimeError", "explain broke")]
    assert ("crosseval", second) in runner.calls  # its own step, whatever happened to the explanations
    assert [run_id for step, run_id in runner.calls if step == "crosseval"] == [cfg.run_id for cfg in specs]
    again = FakeRunner()  # the next pass redoes the failed steps only
    assert matrix.execute(specs, tmp_path, again) == [] and again.calls == [("crosseval", first), ("explain", second)]


def test_dry_run_names_the_post_processing_of_every_run(tmp_path, capsys, davidson_caches):
    for preset in ("r1", "davidson_birnn"):
        assert matrix.main(["--preset", preset, "--seeds", "42", "--runs-dir", str(tmp_path), "--dry-run"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("todo")]
    assert lines == [
        "todo  birnn_attn_3c_lam0_s42  (+ explain, crosseval)", "todo  birnn_attn_2c_lam0_s42  (+ bias, crosseval)",
        "todo  birnn_hatexplain_3c_lam100_s42  (+ explain, crosseval)",
        "todo  birnn_hatexplain_2c_lam100_s42  (+ bias, crosseval)", "todo  birnn_attn_3c_lam0_s42_davidson  (+ crosseval)"]


def test_dry_run_marks_each_step_done_or_to_do_as_the_matrix_will_find_it(tmp_path, capsys, davidson_caches):
    from hxrepro import train

    explained, scored, todo, conflicting = matrix.plan("r1", seeds=[42])
    _finished(tmp_path / explained.run_id, explained)
    (tmp_path / explained.run_id / "eraser_scores.json").write_text("{}", encoding="utf8")
    _finished(tmp_path / scored.run_id, scored)
    for name in ("bias_scores.json", "davidson_eval.json"):
        (tmp_path / scored.run_id / name).write_text("{}", encoding="utf8")
    (tmp_path / todo.run_id).mkdir()
    (tmp_path / todo.run_id / "eraser_scores.json").write_text("{}", encoding="utf8")  # of an earlier model
    _finished(tmp_path / conflicting.run_id, replace(conflicting, epochs=1))
    (tmp_path / conflicting.run_id / "bias_scores.json").write_text("{}", encoding="utf8")
    assert matrix.main(["--preset", "r1", "--seeds", "42", "--runs-dir", str(tmp_path), "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert {f"done  {explained.run_id}  (+ explain done, crosseval)",
            f"done  {scored.run_id}  (+ bias done, crosseval done)", f"todo  {todo.run_id}  (+ explain, crosseval)",
            f"conflict  {conflicting.run_id}  (+ bias, crosseval)"} <= set(lines)
    assert lines[-1] == "4 runs, 1 to train, 1 in conflict, 3 post-processing steps to do"  # never a conflict's

    # training removes the outputs of an earlier model, every one the post-processing writes
    assert {output for cfg in matrix.plan("r1", seeds=[42]) for _, output in matrix.post_processing(cfg)} <= set(
        train.DERIVED_FILES)

    class Retraining(FakeRunner):  # as train.run does it
        def train(self, cfg, out_dir):
            train.remove_run_results(out_dir)
            super().train(cfg, out_dir)

    runner = Retraining()  # what the dry run counts is what the matrix then does
    matrix.execute(matrix.plan("r1", seeds=[42]), tmp_path, runner)
    assert runner.calls == [("crosseval", explained.run_id), ("train", todo.run_id), ("explain", todo.run_id),
                            ("crosseval", todo.run_id)]
    assert matrix.main(["--preset", "r1", "--seeds", "42", "--runs-dir", str(tmp_path), "--dry-run"]) == 0
    summary = capsys.readouterr().out.splitlines()[-1]
    assert summary == "4 runs, 0 to train, 1 in conflict, 0 post-processing steps to do"


def test_the_dry_run_of_r1_s_phase_1_files_shows_crosseval_as_its_only_step_to_do(tmp_path, capsys, davidson_caches):
    for cfg in matrix.plan("r1"):  # result.json and its ERASER or bias scores, written before the phase-2 fields
        _r1_before_phase_2(cfg, tmp_path)
    assert matrix.main(["--preset", "r1", "--runs-dir", str(tmp_path), "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    runs = [line for line in lines if line.startswith(("done", "todo", "conflict"))]
    assert len(runs) == 12 and all(line.startswith("done  ") and line.endswith(" done, crosseval)") for line in runs)
    assert lines[-1] == "12 runs, 0 to train, 0 in conflict, 12 post-processing steps to do"


def _missing_cache_warning(path):
    # the safe rebuild: --cache-from installs the HateXplain caches already there (checked) instead of building them
    return (f"run_matrix: warning: {path} not found: the runs that read it get no crosseval (build it with "
            f"`{davidson.build_command(path.parent)}`, or point HX_DATA_DIR at the data directory that holds it)")


def test_a_missing_davidson_cache_is_named_once_before_the_plan_and_the_runs(monkeypatch, tmp_path, capsys,
                                                                            _no_local_data):
    word = davidson.cache_path("word")
    args = ["--preset", "r1", "--seeds", "42", "--runs-dir", str(tmp_path)]
    assert matrix.main([*args, "--dry-run"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[:3] == [f"runs directory: {tmp_path}", f"data directory: {_no_local_data}",
                           _missing_cache_warning(word)]  # one line for the four runs that read it
    runner = FakeRunner()
    monkeypatch.setattr(matrix, "CliRunner", lambda: runner)
    assert matrix.main(args) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed.count(_missing_cache_warning(word)) == 1 and printed.index(_missing_cache_warning(word)) == 2
    assert runner.calls and all(step != "crosseval" for step, _ in runner.calls)  # the gate itself is unchanged
    bert = davidson.cache_path("bert")
    assert matrix.main(["--preset", "r2", "--seeds", "42", "--runs-dir", str(tmp_path), "--dry-run"]) == 0
    assert _missing_cache_warning(bert) in capsys.readouterr().out.splitlines()
    word.parent.mkdir(parents=True)
    word.write_bytes(b"")
    assert matrix.main([*args, "--dry-run"]) == 0
    assert not [line for line in capsys.readouterr().out.splitlines() if line.startswith("run_matrix: warning")]


def test_require_crosseval_refuses_a_plan_whose_davidson_cache_is_missing(monkeypatch, tmp_path, capsys):
    runner = FakeRunner()
    monkeypatch.setattr(matrix, "CliRunner", lambda: runner)
    args = ["--preset", "r1", "--seeds", "42", "--runs-dir", str(tmp_path / "runs"), "--require-crosseval"]
    word = davidson.cache_path("word")
    for dry_run in (["--dry-run"], []):
        assert matrix.main([*args, *dry_run]) == 2
        err = capsys.readouterr().err
        assert err.startswith("run_matrix: error: ") and str(word) in err
        assert f"`{davidson.build_command(word.parent)}`" in err
    assert runner.calls == [] and not (tmp_path / "runs").exists()  # refused before any training
    word.parent.mkdir(parents=True)
    word.write_bytes(b"")
    assert matrix.main([*args, "--dry-run"]) == 0 and matrix.main(args) == 0
    assert [run_id for step, run_id in runner.calls if step == "crosseval"] == [
        cfg.run_id for cfg in matrix.plan("r1", seeds=[42])]
    assert matrix.main(["--preset", "r2", "--seeds", "42", "--runs-dir", str(tmp_path / "runs"),
                        "--require-crosseval", "--dry-run"]) == 2  # BERT reads the other cache
    assert str(davidson.cache_path("bert")) in capsys.readouterr().err


def test_the_notebooks_still_read_the_failed_steps_from_the_end_of_the_matrix_output(monkeypatch, tmp_path, capsys):
    # kaggle_r2 (and colab_gpu through it) takes the last line SUMMARY matches, and every line after it, as the
    # failed steps: the warnings come before it, and nothing after the failures it lists
    kaggle_r2 = _load_script("kaggle_r2")
    specs = matrix.plan("r1", seeds=[42])
    fail = {("train", specs[0].run_id), ("bias", specs[1].run_id)}
    monkeypatch.setattr(matrix, "CliRunner", lambda: FakeRunner(fail=fail))
    assert matrix.main(["--preset", "r1", "--seeds", "42", "--runs-dir", str(tmp_path)]) == 1
    printed = capsys.readouterr().out.splitlines()
    assert _missing_cache_warning(davidson.cache_path("word")) in printed
    assert kaggle_r2._failure_summary(printed) == [
        "4 runs, 2 failed steps", f"  {specs[0].run_id}  train  RuntimeError: train broke",
        f"  {specs[1].run_id}  bias  RuntimeError: bias broke"]


def test_the_cli_runner_cross_evaluates_as_hx_crosseval_does(monkeypatch, tmp_path):
    from hxrepro import cli
    from hxrepro.evaluate import crossdata

    seen = []
    monkeypatch.setattr(cli, "crosseval_run", lambda run_dir: seen.append(run_dir) or {})
    matrix.CliRunner().crosseval(tmp_path)
    assert seen == [tmp_path] and matrix.CROSS_FILE == crossdata.CROSS_FILE


def test_atomic_result_write(tmp_path):
    target = tmp_path / RESULT_FILE

    def broken(tmp):
        tmp.write_text('{"test": ', encoding="utf8")
        raise OSError("disk full")

    with pytest.raises(OSError):
        paths.write_atomic_with(target, broken)
    assert not target.exists() and list(tmp_path.iterdir()) == []
    target.write_text(json.dumps({"test": {}}), encoding="utf8")
    with pytest.raises(OSError):
        paths.write_atomic_with(target, broken)
    assert json.loads(target.read_text(encoding="utf8")) == {"test": {}}  # the old result survives


def _fake_run(runs, variant, nc, lam, seed, macro_f1=0.6, auroc=0.8, eraser=None, gmb=None, dirname=None,
              test_ci=None, bias_ci=None, best_epoch=3, **settings):
    """A finished run of ``configs/<variant>.yaml`` with ``settings`` overridden, in ``runs/<run_id>``; ``test_ci``
    and ``bias_ci`` are stored as ``result.json["test_ci"]`` and ``bias_scores.json["ci"]`` (with ``gmb``)."""
    cfg = load_config(REPO / "configs" / f"{variant}.yaml", num_classes=nc, att_lambda=lam, seed=seed, **settings)
    run = runs / (dirname or cfg.run_id)
    run.mkdir(parents=True)
    result = {
        "run_id": cfg.run_id,
        "config": asdict(cfg),
        "best_epoch": best_epoch,
        "test": {"acc": macro_f1 + 0.01, "macro_f1": macro_f1, "auroc": auroc},
    }
    if test_ci is not None:
        result["test_ci"] = test_ci
    (run / RESULT_FILE).write_text(json.dumps(result), encoding="utf8")
    if eraser is not None:
        (run / "eraser_scores.json").write_text(json.dumps({"summary": eraser}), encoding="utf8")
    if gmb is not None:
        bias = {"gmb": gmb} if bias_ci is None else {"gmb": gmb, "ci": bias_ci}
        (run / "bias_scores.json").write_text(json.dumps(bias), encoding="utf8")  # NaN as bias_report writes it
    return run


ERASER = {"iou_f1": 0.2, "token_f1": 0.5, "auprc": 0.8, "comprehensiveness": 0.28, "sufficiency": 0.04}
RELEASED_RUN_ID = "bert_hatexplain_released_3c_lam0_s42"


def _released_run(run_dir, macro_f1=0.667, auroc=0.846):
    """R0's directory as ``hx r0`` writes it: the released checkpoint's ``result.json``, whose config holds the
    ``TrainConfig`` defaults (lambda 0, seed 42) and which has no ``best_epoch``."""
    from hxrepro.config import TrainConfig

    cfg = TrainConfig(variant="bert_hatexplain_released", model="bert", learning_rate=0.0, batch_size=32)
    run_dir.mkdir(parents=True)
    result = {"run_id": cfg.run_id, "config": asdict(cfg),
              "test": {"acc": macro_f1 + 0.007, "macro_f1": macro_f1, "auroc": auroc}}
    (run_dir / RESULT_FILE).write_text(json.dumps(result), encoding="utf8")
    return run_dir


@pytest.mark.parametrize("settings", [{"limit": 200}, {"epochs": 1}, {"mode": "paper"},
                                      {"mode": "paper", "tau": 0.5}, {"class_weights": "test"},
                                      {"att_loss": "ce"}, {"tau": 0.2}, {"att_loss": "ce", "tau": 0.2},
                                      {"mode": "paper", "att_loss": "faithful"}])
def test_table5_takes_planned_runs_only(tmp_path, capsys, settings):
    for seed in (42, 43, 44):
        _fake_run(tmp_path, "birnn_hatexplain", 3, 100, seed, macro_f1=0.63)
    other = _fake_run(tmp_path, "birnn_hatexplain", 3, 100, 42, macro_f1=0.2, **settings)
    df = report.collect(tmp_path)
    assert sorted(df.run_id) == [f"birnn_hatexplain_3c_lam100_s{seed}" for seed in (42, 43, 44)]
    assert f"skipped {other}" in capsys.readouterr().out
    row = report.summarize(df).iloc[0]
    assert row.macro_f1_n == 3 and row.macro_f1_mean == pytest.approx(0.63)


def test_the_r0_directory_keeps_its_own_row(tmp_path):
    _fake_run(tmp_path, "bert_hatexplain", 3, 100, 42, macro_f1=0.68)
    _released_run(tmp_path / "r0", macro_f1=0.667)
    summary = report.summarize(report.collect(tmp_path)).set_index("variant")
    assert summary.loc["bert_hatexplain_released", "macro_f1_mean"] == 0.667
    assert summary.loc["bert_hatexplain", "macro_f1_mean"] == 0.68


def test_collect_refuses_two_directories_of_one_run(tmp_path):
    first = _fake_run(tmp_path, "bert", 3, 0, 42)
    second = _fake_run(tmp_path, "bert", 3, 0, 42, dirname="copy_of_bert_3c_lam0_s42")
    with pytest.raises(ValueError, match="bert_3c_lam0_s42") as duplicate:
        report.collect(tmp_path)
    assert str(first) in str(duplicate.value) and str(second) in str(duplicate.value)


def test_collect_skips_a_run_whose_config_is_not_valid(tmp_path, capsys):
    run = _fake_run(tmp_path, "bert", 3, 0, 42)
    result = json.loads((run / RESULT_FILE).read_text(encoding="utf8"))
    result["config"]["att_lambda"] = 100.0  # a lambda without train_att, which TrainConfig refuses
    (run / RESULT_FILE).write_text(json.dumps(result), encoding="utf8")
    assert report.collect(tmp_path).empty
    assert f"skipped {run}" in capsys.readouterr().out


def test_collect_reads_results_and_ignores_unfinished(tmp_path):
    _fake_run(tmp_path, "birnn_hatexplain", 3, 100, 42, eraser=ERASER)
    _fake_run(tmp_path, "birnn_hatexplain", 2, 100, 42, gmb={"subgroup": 0.7, "bpsn": 0.6, "bnsp": 0.65})
    (tmp_path / "unfinished").mkdir()
    (tmp_path / "unfinished" / "model.pt").write_bytes(b"x")
    df = report.collect(tmp_path)
    assert len(df) == 2
    three = df[df.num_classes == 3].iloc[0]
    two = df[df.num_classes == 2].iloc[0]
    assert three.iou_f1 == 0.2 and three.sufficiency == 0.04 and np.isnan(three.gmb_bpsn)
    assert two.gmb_subgroup == 0.7 and np.isnan(two.iou_f1)
    assert report.collect(tmp_path / "nothing").empty


def test_collect_reads_several_roots_and_one_level_deeper(tmp_path):
    results = tmp_path / "results"  # the committed copies: results/r0 is a run, results/r1 holds runs
    _released_run(results / "r0")
    runs = tmp_path / "runs"  # the machine that ran them: every run one level down, R0 included
    _released_run(runs / "r0")
    for seed in (43, 42):
        for root in (results / "r1", runs):
            _fake_run(root, "birnn_attn", 3, 0, seed, eraser=ERASER)
    (runs / "logs").mkdir()  # holds no run
    df = report.collect([results / "r0", results / "r1"])
    # ordered as in Table 5 (variant, then run id), whatever root or directory name a run comes from
    assert list(df.run_id) == ["birnn_attn_3c_lam0_s42", "birnn_attn_3c_lam0_s43", RELEASED_RUN_ID]
    pd.testing.assert_frame_equal(df, report.collect(runs))
    pd.testing.assert_frame_equal(df, report.collect(str(runs)))  # one root, as a path or a string
    assert len(report.collect([runs, runs / "r0"])) == 3  # a directory reached twice is one run
    with pytest.raises(ValueError, match=RELEASED_RUN_ID) as duplicate:  # the same run in two roots
        report.collect([runs, results / "r0"])
    assert str(runs / "r0") in str(duplicate.value) and str(results / "r0") in str(duplicate.value)


def test_collect_skips_run_whose_config_differs_from_yaml(tmp_path, capsys):
    planned = _fake_run(tmp_path, "birnn_hatexplain", 3, 100, 43, device="cuda")  # the device is no setting
    result = json.loads((planned / RESULT_FILE).read_text(encoding="utf8"))
    del result["config"]["tau"]  # a result.json from before the field existed: its default applies
    (planned / RESULT_FILE).write_text(json.dumps(result), encoding="utf8")
    edited = _fake_run(tmp_path, "birnn_hatexplain", 3, 100, 42, hidden_size=128)  # trained from an edited YAML
    assert edited.name == "birnn_hatexplain_3c_lam100_s42"  # under the planned run id
    assert list(report.collect(tmp_path).run_id) == ["birnn_hatexplain_3c_lam100_s43"]
    printed = capsys.readouterr().out
    assert f"skipped {edited}" in printed and f"skipped {planned}" not in printed
    assert "configs/birnn_hatexplain.yaml" in printed and "hidden_size=128 (planned 64)" in printed


def test_collect_skips_unplanned_lambda(tmp_path, capsys):
    _fake_run(tmp_path, "birnn_hatexplain", 3, 100, 42)
    _fake_run(tmp_path, "bert_hatexplain", 3, 0.001, 42)  # the notebooks' lambda: a row of Table 5
    unsupervised = _fake_run(tmp_path, "birnn_hatexplain", 3, 0, 42, train_att=False)  # the ablation: no row
    cnn_gru = _fake_run(tmp_path, "cnn_gru", 3, 0, 42)  # a model the plan does not run
    assert list(report.collect(tmp_path).run_id) == ["birnn_hatexplain_3c_lam100_s42",
                                                     "bert_hatexplain_3c_lam0.001_s42"]
    printed = capsys.readouterr().out
    assert f"skipped {unsupervised}" in printed and f"skipped {cnn_gru}" in printed


def _tables(markdown):
    """Every Markdown table in ``markdown``, as a list of rows ``{header: cell}``."""
    tables, block = [], []
    for line in [*markdown.splitlines(), ""]:
        if line.startswith("|"):
            block.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        elif block:
            header, _separator, *rows = block
            assert all(len(row) == len(header) for row in rows), header
            tables.append([dict(zip(header, row)) for row in rows])
            block = []
    return tables


def _table5_rows(runs):
    """The rows of the Table 5 report on ``runs``, references included, in order."""
    return _tables(report.table5(report.collect(runs)))[0]


def _direction_checks(runs):
    """The direction checks of the Table 5 report on ``runs``, by (comparison, metric)."""
    return {(row["So sánh"], row["Độ đo"]): row for row in _tables(report.table5(report.collect(runs)))[1]}


VERDICT = "§8 hiệu năng"


def test_table5_title_names_both_numberings(tmp_path):
    _fake_run(tmp_path, "birnn_hatexplain", 3, 100, 42)
    text = report.table5(report.collect(tmp_path))
    title = text.splitlines()[0]
    # the AAAI proceedings, which the repository cites, number the results table 5; arXiv v2 numbers it 6
    assert title.startswith("# ") and "Table 5 (AAAI 2021) = Table 6 (arXiv v2)" in title
    assert [row["Mô hình [Attn]"] for row in _tables(text)[0]] == [
        "birnn_hatexplain (λ=100)", "↳ bài báo (Table 5)", "↳ notebook repo"]


def test_table5_states_the_comparison_caveats(tmp_path):
    _fake_run(tmp_path, "birnn_hatexplain", 3, 100, 42)
    text = report.table5(report.collect(tmp_path))
    # the paper, the notebooks and these runs follow protocols that are not directly equivalent
    for caveat in ("không tương đương trực tiếp", "trọng số lớp từ nhãn test", "98 từ", "GloVe 42B",
                   "BERT-HateXplain với λ = 0.001"):
        assert caveat in text, caveat
    assert "không có các dòng [LIME] và các dòng CNN-GRU, BiRNN" in text  # the scope
    assert '"LGBTQ"' in text and '"Homosexual"' in text  # the AAAI paper's name of a community of the data


def test_table_mean_std_and_verdict(tmp_path):
    for seed, f1 in zip((42, 43, 44), (0.62, 0.63, 0.64)):
        _fake_run(tmp_path, "birnn_hatexplain", 3, 100, seed, macro_f1=f1, auroc=0.805, eraser=ERASER)
    table = report.table5(report.collect(tmp_path))
    row = next(line for line in table.splitlines() if line.startswith("| birnn_hatexplain"))
    assert "0.630 ± 0.010" in row  # sample std (ddof=1) over the 3 seeds
    assert "0.805 ± 0.000" in row
    assert row.rstrip().endswith("| đạt |")  # |0.630 - 0.629| and |0.805 - 0.805| are within 0.02
    assert "0.629" in table  # the paper row
    assert "0.639" in table  # the notebook row of the repository (Example_HateExplain, cell 14)


NOTEBOOK_MODELS = {"CNN-GRU": "cnn_gru", "BiRNN": "birnn", "BiRNN-Attn": "birnn_attn",
                   "BiRNN-HateXplain": "birnn_hatexplain", "BERT": "bert", "BERT-HateXplain": "bert_hatexplain"}


def test_notebook_gmb_references_are_what_the_bias_notebook_prints():
    # the vendored Bias_Calculation_NB.ipynb, cell index 24, prints one "<model> <method> <GMB>" line per pair
    notebook = json.loads((paths.third_party_dir() / "Bias_Calculation_NB.ipynb").read_text(encoding="utf8"))
    printed = {}
    for line in "".join(notebook["cells"][24]["outputs"][0]["text"]).splitlines():
        model, method, value = line.rsplit(" ", 2)
        printed[NOTEBOOK_MODELS[model], f"gmb_{method}"] = round(float(value), 3)
    ours = {(variant, metric): values[report.METRICS.index(metric)]
            for variant, values in report.NOTEBOOK.items() for metric in report.BIAS_METRICS}
    assert ours == printed


def test_table_cites_the_notebook_cells_of_its_reference_rows(tmp_path):
    _fake_run(tmp_path, "birnn_hatexplain", 3, 100, 42)
    table = report.table5(report.collect(tmp_path))
    assert "HX §" not in table  # a note outside the repository
    for citation in ("`third_party/HateXplain/Bias_Calculation_NB.ipynb` ô 24", "`Example_HateExplain.ipynb`",
                     "ô 14", "ô 56", "ô 36"):
        assert citation in table, citation
    assert "ghép hai lần chạy notebook" in table  # BiRNN-HateXplain: Example_HateExplain + Bias_Calculation_NB
    notebook_row = next(line for line in table.splitlines() if line.startswith("| ↳ notebook repo"))
    # Example_HateExplain prints sufficiency 0.0014583 (cell index 56): 0.001 at the table's 3 decimals
    assert notebook_row.split("|")[2 + len(report.METRICS)].strip() == "0.001"


def test_table_verdict_fails_outside_tolerance(tmp_path):
    for seed in (42, 43, 44):
        _fake_run(tmp_path, "birnn_hatexplain", 3, 100, seed, macro_f1=0.60, auroc=0.805)
    row = next(line for line in report.table5(report.collect(tmp_path)).splitlines()
               if line.startswith("| birnn_hatexplain"))
    assert row.rstrip().endswith("| không đạt |")


def test_table_bias_cells_come_from_2_class_runs_and_lambdas_are_separate_rows(tmp_path):
    for seed in (42, 43):
        _fake_run(tmp_path, "bert_hatexplain", 3, 100, seed, macro_f1=0.687, auroc=0.851)
        _fake_run(tmp_path, "bert_hatexplain", 2, 100, seed, gmb={"subgroup": 0.8, "bpsn": 0.7, "bnsp": 0.75})
        _fake_run(tmp_path, "bert_hatexplain", 3, 0.001, seed, macro_f1=0.68, auroc=0.85)
    rows = {row["Mô hình [Attn]"]: row for row in _table5_rows(tmp_path)}
    assert {label for label in rows if label.startswith("bert_hatexplain")} == {"bert_hatexplain (λ=100)",
                                                                               "bert_hatexplain (λ=0.001)"}
    assert rows["bert_hatexplain (λ=100)"]["GMB-Sub"] == "0.800 ± 0.000"
    assert rows["bert_hatexplain (λ=0.001)"]["GMB-Sub"] == "–"  # no 2-class run at this lambda


@pytest.mark.parametrize("variant, macro_f1, delta, verdict", [
    ("bert_hatexplain", 0.666993, "-0.020", "đạt"),  # R0's macro-F1: 0.667 against 0.687 at the paper's precision
    ("bert_hatexplain", 0.6664, "-0.021", "không đạt"),
    ("birnn_hatexplain", 0.6494, "+0.020", "đạt"),
    ("birnn_hatexplain", 0.6496, "+0.021", "không đạt"),
])
def test_verdict_compares_the_mean_at_the_papers_precision(tmp_path, variant, macro_f1, delta, verdict):
    paper = report.PAPER[variant]
    for seed in (42, 43, 44):  # accuracy, 0.01 above macro-F1, is no criterion: it may miss the paper by more
        _fake_run(tmp_path, variant, 3, 100, seed, macro_f1=macro_f1, auroc=paper[report.METRICS.index("auroc")])
    row = _table5_rows(tmp_path)[0]
    assert row["Mô hình [Attn]"] == f"{variant} (λ=100)" and row["Macro F1"] == f"{macro_f1:.3f} ± 0.000"
    assert (row["Δ F1"], row["Δ AUROC"], row[VERDICT]) == (delta, "+0.000", verdict)


def test_verdict_needs_a_three_seed_mean(tmp_path):
    for seed in (42, 43):
        _fake_run(tmp_path, "birnn_attn", 3, 0, seed, macro_f1=0.614, auroc=0.795)
    _fake_run(tmp_path, "bert", 3, 0, 42, macro_f1=0.674, auroc=0.843)
    rows = {row["Mô hình [Attn]"]: row for row in _table5_rows(tmp_path)}
    assert (rows["birnn_attn"]["Δ F1"], rows["birnn_attn"][VERDICT]) == ("+0.000", "– (n=2)")
    assert (rows["bert"]["Δ AUROC"], rows["bert"][VERDICT]) == ("+0.000", "– (n=1)")


def test_lambda_rows_of_bert_hatexplain_meet_their_own_reference(tmp_path):
    for seed in (42, 43, 44):
        for lam in (100, 0.001):
            _fake_run(tmp_path, "bert_hatexplain", 3, lam, seed, macro_f1=0.687, auroc=0.851)
    rows = _table5_rows(tmp_path)
    # Table 5 belongs to lambda 100 (spec section 6), the repository's notebook to lambda 0.001
    assert [row["Mô hình [Attn]"] for row in rows] == ["bert_hatexplain (λ=100)", "↳ bài báo (Table 5)",
                                                      "bert_hatexplain (λ=0.001)", "↳ notebook repo"]
    assert rows[0][VERDICT] == "đạt" and rows[1]["Macro F1"] == "0.687"
    assert (rows[2]["Δ F1"], rows[2]["Δ AUROC"], rows[2][VERDICT]) == ("–", "–", "– (so với notebook)")
    assert rows[3]["GMB-Sub"] == "0.780"


def test_the_r0_row_shows_its_delta_to_table5_without_a_verdict(tmp_path):
    _released_run(tmp_path / "r0", macro_f1=0.666993, auroc=0.846)
    rows = _table5_rows(tmp_path)
    assert [row["Mô hình [Attn]"] for row in rows] == ["bert_hatexplain_released", "↳ bài báo (Table 5)"]
    assert (rows[0]["Δ F1"], rows[0]["Δ AUROC"], rows[0][VERDICT]) == ("-0.020", "-0.005", "– (1 checkpoint)")


def test_cells_name_their_seed_count_when_it_differs_from_the_row(tmp_path):
    for seed in (42, 43, 44):
        _fake_run(tmp_path, "birnn_hatexplain", 3, 100, seed, eraser=None if seed == 44 else ERASER)
        _fake_run(tmp_path, "birnn_hatexplain", 2, 100, seed,
                  gmb={"subgroup": 0.7, "bpsn": 0.6, "bnsp": 0.65} if seed == 42 else None)
    row = _table5_rows(tmp_path)[0]
    assert row["seed (3 lớp/2 lớp)"] == "3/3" and row["Macro F1"] == "0.600 ± 0.000"
    assert row["Token F1"] == "0.500 ± 0.000 (n=2)" and row["GMB-Sub"] == "0.700 ± – (n=1)"


SEEDS = (42, 43, 44)
# Per-seed [Attn] ERASER scores (seeds 42, 43, 44) of the two rows of the BiRNN direction check. Every score varies
# over the seeds, as in real runs: Welch's interval needs a spread on each side.
HATEXPLAIN_ERASER = {"iou_f1": (0.15, 0.16, 0.14), "token_f1": (0.50, 0.51, 0.49), "auprc": (0.62, 0.70, 0.78),
                     "comprehensiveness": (0.28, 0.30, 0.26), "sufficiency": (0.04, 0.05, 0.03)}
ATTN_ERASER = {"iou_f1": (0.20, 0.21, 0.19), "token_f1": (0.37, 0.38, 0.36), "auprc": (0.60, 0.66, 0.72),
               "comprehensiveness": (0.27, 0.29, 0.25), "sufficiency": (0.00, 0.01, 0.02)}
BIRNN_CHECK, BERT_CHECK = "birnn_hatexplain (λ=100) − birnn_attn", "bert_hatexplain (λ=100) − bert"
SUFF = "Suff. ↓ (thấp hơn là tốt hơn; tham khảo)"


def _birnn_pair(runs, hatexplain=HATEXPLAIN_ERASER, attn=ATTN_ERASER):
    """The 3-class runs of the BiRNN direction check, three seeds a side, with these per-seed ERASER scores."""
    for i, seed in enumerate(SEEDS):
        _fake_run(runs, "birnn_hatexplain", 3, 100, seed, eraser={m: values[i] for m, values in hatexplain.items()})
        _fake_run(runs, "birnn_attn", 3, 0, seed, eraser={m: values[i] for m, values in attn.items()})


def _bert_gmb(runs, variant, lam, by_seed):
    """2-class runs of ``variant`` whose GMB-Sub, GMB-BPSN, GMB-BNSP are ``by_seed[seed]``."""
    for seed, (sub, bpsn, bnsp) in by_seed.items():
        _fake_run(runs, variant, 2, lam, seed, gmb={"subgroup": sub, "bpsn": bpsn, "bnsp": bnsp})


def _ci(cell):
    """``(lo, hi)`` of a CI cell ``[lo, hi]``."""
    lo, hi = cell.strip("[]").split(", ")
    return float(lo), float(hi)


def test_direction_ci_verdicts(tmp_path, monkeypatch):
    _birnn_pair(tmp_path)
    _bert_gmb(tmp_path, "bert_hatexplain", 100, {42: (0.80, 0.70, 0.75), 43: (0.82, 0.72, 0.77),
                                                 44: (0.84, 0.74, 0.79)})
    _bert_gmb(tmp_path, "bert", 0, {42: (0.76, 0.70, 0.75)})  # one seed only
    attn, index = list(report.PAPER["birnn_attn"]), report.METRICS.index("sufficiency")
    attn[index] = report.PAPER["birnn_hatexplain"][index]  # a paper without difference in sufficiency
    monkeypatch.setitem(report.PAPER, "birnn_attn", tuple(attn))
    checks = _direction_checks(tmp_path)
    assert {metric for comparison, metric in checks if comparison == BIRNN_CHECK} == {
        "Token F1", "AUPRC", "IOU F1 (tham khảo)", "Comp. (tham khảo)", SUFF}  # sufficiency: lower is better
    token = checks[BIRNN_CHECK, "Token F1"]
    assert (token["HateXplain"], token["Đối chứng"]) == ("0.500 ± 0.010", "0.370 ± 0.010")
    # separated seeds, the paper's sign: Welch's t-interval of the difference of the means over 3 + 3 seeds (df 4)
    assert (token["Δ"], token["CI 95% của Δ"], token["Δ bài báo"], token["Kết luận"]) == (
        "+0.130", "[+0.107, +0.153]", "+0.137", "cùng chiều")
    auprc = checks[BIRNN_CHECK, "AUPRC"]  # overlapping seeds: the interval holds 0
    lo, hi = _ci(auprc["CI 95% của Δ"])
    assert (auprc["Δ"], auprc["Kết luận"]) == ("+0.040", "không phân biệt được với nhiễu seed") and lo < 0 < hi
    iou = checks[BIRNN_CHECK, "IOU F1 (tham khảo)"]  # separated, against the paper's sign
    assert (iou["Δ"], iou["Δ bài báo"], iou["Kết luận"]) == ("-0.050", "+0.055", "ngược chiều")
    suff = checks[BIRNN_CHECK, SUFF]
    assert (suff["Δ"], suff["Δ bài báo"], suff["Kết luận"]) == ("+0.030", "+0.000", "bài báo không chênh")
    for metric in ("GMB-Sub", "GMB-BPSN", "GMB-BNSP"):
        row = checks[BERT_CHECK, metric]
        assert (row["CI 95% của Δ"], row["Kết luận"]) == ("–", "không đủ seed (n=3/1)"), metric


def test_a_direction_without_spread_on_either_side_is_not_told_apart_from_seed_noise(tmp_path):
    # every seed of a side gives the same score: Welch's interval is undefined (scipy gives NaN or a width of 0)
    same = {metric: (values[0],) * len(SEEDS) for metric, values in HATEXPLAIN_ERASER.items()}
    other = {metric: (values[0],) * len(SEEDS) for metric, values in ATTN_ERASER.items()}
    _birnn_pair(tmp_path, hatexplain=same, attn=other)
    token = _direction_checks(tmp_path)[BIRNN_CHECK, "Token F1"]
    assert (token["Δ"], token["CI 95% của Δ"], token["Kết luận"]) == (
        "+0.130", "–", "không phân biệt được với nhiễu seed")
    assert report._conclusion(math.nan, math.nan, 0.13, 0.137, at_least=False) == (
        "không phân biệt được với nhiễu seed")
    assert math.isnan(report.welch_interval(np.array([0.5, 0.5]), np.array([0.25, 0.25]))[0])


def test_direction_at_least_criterion_counts_a_zero_difference_as_met(tmp_path):
    # Spec section 8: BERT-HateXplain >= BERT in GMB. Two seeds a side are enough for an interval.
    _bert_gmb(tmp_path, "bert_hatexplain", 100, {42: (0.79, 0.70, 0.60), 43: (0.80, 0.71, 0.61),
                                                 44: (0.81, 0.72, 0.62)})
    _bert_gmb(tmp_path, "bert", 0, {42: (0.79, 0.60, 0.70), 43: (0.81, 0.62, 0.72)})
    _birnn_pair(tmp_path, hatexplain={**HATEXPLAIN_ERASER, "token_f1": (0.49, 0.50, 0.51)},
                attn={**ATTN_ERASER, "token_f1": (0.50, 0.51, 0.49)})
    checks = _direction_checks(tmp_path)
    sub = checks[BERT_CHECK, "GMB-Sub"]
    assert (sub["Đối chứng"], sub["Δ"], sub["Kết luận"]) == ("0.800 ± 0.014 (n=2)", "+0.000", "đạt (≥): không chênh")
    assert [checks[BERT_CHECK, metric]["Kết luận"] for metric in ("GMB-BPSN", "GMB-BNSP")] == [
        "cùng chiều", "ngược chiều"]
    token = checks[BIRNN_CHECK, "Token F1"]  # a strict criterion (>): a difference of 0 does not meet it
    assert (token["Δ"], token["Kết luận"]) == ("+0.000", "không phân biệt được với nhiễu seed")
    no_runs = _direction_checks(tmp_path / "none")[BERT_CHECK, "GMB-Sub"]
    assert (no_runs["HateXplain"], no_runs["Δ"], no_runs["CI 95% của Δ"], no_runs["Kết luận"]) == (
        "–", "–", "–", "không đủ seed (n=0/0)")


TEST_CI = {"acc": [0.6, 0.7], "macro_f1": [0.55, 0.65], "auroc": [0.75, 0.82], "n_boot": 1000, "seed": 0}
BIAS_CI = {"subgroup": [0.6, 0.75], "bpsn": [math.nan, math.nan], "bnsp": [0.62, 0.71],
           "n_valid": {"subgroup": 852, "bpsn": 0, "bnsp": 1000}, "n_boot": 1000}


def _runs_with_cis(runs):
    _fake_run(runs, "birnn_attn", 3, 0, 42, eraser=ERASER, test_ci=TEST_CI)
    _fake_run(runs, "birnn_attn", 3, 0, 43, eraser=ERASER)  # finished before runs stored their CIs
    _fake_run(runs, "birnn_attn", 2, 0, 42, test_ci=TEST_CI, gmb={"subgroup": 0.7, "bpsn": 0.6, "bnsp": 0.65},
              bias_ci=BIAS_CI)


def test_collect_reads_the_bootstrap_cis_of_every_run(tmp_path):
    from hxrepro.evaluate.performance import CI_METRICS

    assert report.TEST_CI_METRICS == CI_METRICS  # the metrics of result.json["test_ci"]
    _runs_with_cis(tmp_path)
    df = report.collect(tmp_path).set_index("run_id")
    with_ci, without = df.loc["birnn_attn_3c_lam0_s42"], df.loc["birnn_attn_3c_lam0_s43"]
    assert (with_ci.macro_f1_ci_lo, with_ci.macro_f1_ci_hi, with_ci.auroc_ci_hi) == (0.55, 0.65, 0.82)
    assert np.isnan(without.acc_ci_lo) and np.isnan(with_ci.gmb_subgroup_ci_lo)
    bias = df.loc["birnn_attn_2c_lam0_s42"]
    assert (bias.gmb_subgroup_ci_lo, bias.gmb_subgroup_ci_hi, bias.gmb_subgroup_n_valid) == (0.6, 0.75, 852)
    assert np.isnan(bias.gmb_bpsn_ci_lo) and (bias.gmb_bpsn_n_valid, bias.gmb_n_boot) == (0, 1000)


def test_runs_table_lists_every_run_with_its_cis(tmp_path):
    _runs_with_cis(tmp_path)
    three, two = _tables(report.runs_table(report.collect(tmp_path)))  # the 3-class runs, then the 2-class runs
    by_id = {row["run id"]: row for row in three}
    assert list(by_id) == ["birnn_attn_3c_lam0_s42", "birnn_attn_3c_lam0_s43"]
    row = by_id["birnn_attn_3c_lam0_s42"]
    assert [row[name] for name in ("biến thể", "λ", "lớp", "seed", "epoch chọn")] == ["birnn_attn", "0", "3", "42", "3"]
    assert (row["Acc [CI 95%]"], row["Macro F1 [CI 95%]"], row["AUROC [CI 95%]"]) == (
        "0.610 [0.600, 0.700]", "0.600 [0.550, 0.650]", "0.800 [0.750, 0.820]")
    assert [row[name] for name in ("IOU F1", "Token F1", "AUPRC", "Comp.", "Suff.")] == [
        "0.200", "0.500", "0.800", "0.280", "0.040"]
    assert by_id["birnn_attn_3c_lam0_s43"]["Macro F1 [CI 95%]"] == "0.600"  # no CI stored with the run
    (row,) = two
    assert (row["run id"], row["lớp"]) == ("birnn_attn_2c_lam0_s42", "2")
    assert row["Macro F1 [CI 95%]"] == "0.600 [0.550, 0.650]"
    assert [row[f"{name} [CI 95%] (hợp lệ/tổng)"] for name in ("GMB-Sub", "GMB-BPSN", "GMB-BNSP")] == [
        "0.700 [0.600, 0.750] (852/1000)", "0.600 [–] (0/1000)", "0.650 [0.620, 0.710] (1000/1000)"]


def _csv_rows(path):
    """The rows of a CSV file as written, every cell a string (an empty cell is ``""``), by run id."""
    return {row["run_id"]: row for row in csv.DictReader(path.read_text(encoding="utf8").splitlines())}


def test_runs_table_hides_lambda_and_seed_of_released_checkpoint(tmp_path):
    _released_run(tmp_path / "runs" / "r0")
    _fake_run(tmp_path / "runs", "birnn_attn", 3, 0, 43)
    df = report.collect(tmp_path / "runs")
    text = report.runs_table(df)
    three, two = _tables(text)
    rows = {row["run id"]: row for row in three}
    # the checkpoint publishes neither: its config only holds the TrainConfig defaults (lambda 0, seed 42)
    assert (rows[RELEASED_RUN_ID]["λ"], rows[RELEASED_RUN_ID]["seed"]) == ("–", "–")
    assert (rows["birnn_attn_3c_lam0_s43"]["λ"], rows["birnn_attn_3c_lam0_s43"]["seed"]) == ("0", "43")
    assert "checkpoint phát hành không công bố λ và seed" in text and two == []
    report.write(df, tmp_path / "out")
    written = _csv_rows(tmp_path / "out" / "runs.csv")
    assert (written[RELEASED_RUN_ID]["att_lambda"], written[RELEASED_RUN_ID]["seed"]) == ("", "")
    assert (written["birnn_attn_3c_lam0_s43"]["att_lambda"], written["birnn_attn_3c_lam0_s43"]["seed"]) == ("0.0", "43")
    assert "bert_hatexplain_released" in pd.read_csv(tmp_path / "out" / "table5_reproduction.csv").variant.values


def test_runs_csv_integer_columns_and_lf(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    _fake_run(runs, "birnn_attn", 2, 0, 42, best_epoch=5, test_ci=TEST_CI,
              gmb={"subgroup": 0.7, "bpsn": 0.6, "bnsp": 0.65}, bias_ci=BIAS_CI)
    _fake_run(runs, "birnn_attn", 3, 0, 42, best_epoch=4, eraser=ERASER)
    _released_run(runs / "r0")  # no best epoch
    written = report.write(report.collect(runs), out)
    for path in written:  # LF on every platform
        assert b"\r" not in path.read_bytes(), path.name
    rows = _csv_rows(out / "runs.csv")
    two, three = rows["birnn_attn_2c_lam0_s42"], rows["birnn_attn_3c_lam0_s42"]
    assert [two[column] for column in ("best_epoch", "gmb_subgroup_n_valid", "gmb_bpsn_n_valid", "gmb_bnsp_n_valid",
                                       "gmb_n_boot")] == ["5", "852", "0", "1000", "1000"]  # not 5.0, 852.0
    assert (three["best_epoch"], three["gmb_subgroup_n_valid"], three["gmb_n_boot"]) == ("4", "", "")
    assert rows[RELEASED_RUN_ID]["best_epoch"] == ""


def test_write_creates_markdown_and_csv(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "results"
    _fake_run(runs, "bert", 3, 0, 42, eraser=ERASER, test_ci=TEST_CI)
    written = report.write(report.collect(runs), out)
    assert [path.name for path in written] == ["table5_reproduction.md", "table5_reproduction.csv",
                                               "runs.md", "runs.csv"]
    assert all(path.parent == out for path in written)
    assert (out / "table5_reproduction.md").read_text(encoding="utf8").startswith("#")
    summary = pd.read_csv(out / "table5_reproduction.csv")
    assert "bert" in set(summary["variant"])
    assert (out / "runs.md").read_text(encoding="utf8").startswith("#")
    runs_csv = pd.read_csv(out / "runs.csv")
    assert list(runs_csv.run_id) == ["bert_3c_lam0_s42"] and runs_csv.loc[0, "macro_f1_ci_hi"] == 0.65


def test_cli_help():
    """``hx --help`` and the ``--help`` of every subcommand that it lists run."""
    done = subprocess.run([sys.executable, "-m", "hxrepro.cli", "--help"], capture_output=True, text=True)
    assert done.returncode == 0
    listed = re.search(r"\{([\w,]+)\}", done.stdout)[1].split(",")
    assert listed == ["data", "train", "explain", "bias", "r0", "crosseval", "table"]
    for sub in listed:
        done = subprocess.run([sys.executable, "-m", "hxrepro.cli", sub, "--help"], capture_output=True)
        assert done.returncode == 0, sub


def test_cli_train_arguments_become_config_overrides(monkeypatch, tmp_path):
    from hxrepro import cli

    seen = {}
    monkeypatch.setattr(cli, "train_run", lambda cfg, out: seen.update(cfg=cfg, out=out))
    monkeypatch.setattr(paths, "runs_dir", lambda: tmp_path / "runs")
    code = cli.main(["train", "--config", str(REPO / "configs" / "bert_hatexplain.yaml"), "--seed", "43",
                     "--num-classes", "2", "--lambda", "0.001", "--epochs", "1", "--limit", "8",
                     "--out", str(tmp_path / "r")])
    assert code == 0
    cfg = seen["cfg"]
    assert (cfg.seed, cfg.num_classes, cfg.att_lambda, cfg.epochs, cfg.limit) == (43, 2, 0.001, 1, 8)
    assert seen["out"] == tmp_path / "r"
    cli.main(["train", "--config", str(REPO / "configs" / "birnn_attn.yaml")])
    assert seen["out"] == paths.runs_dir() / seen["cfg"].run_id


def test_cli_train_mode_class_weights_and_tau_reach_the_config_and_the_run_id(monkeypatch, tmp_path):
    from hxrepro import cli

    seen = {}
    monkeypatch.setattr(cli, "train_run", lambda cfg, out: seen.update(cfg=cfg, out=out))
    monkeypatch.setattr(paths, "runs_dir", lambda: tmp_path / "runs")
    yaml = str(REPO / "configs" / "birnn_hatexplain.yaml")
    assert cli.main(["train", "--config", yaml, "--mode", "paper", "--tau", "0.5", "--class-weights", "test"]) == 0
    assert (seen["cfg"].mode, seen["cfg"].tau, seen["cfg"].class_weights) == ("paper", 0.5, "test")
    assert seen["out"] == tmp_path / "runs" / "birnn_hatexplain_3c_lam100_s42_paper_tau0.5_cwtest"
    cli.main(["train", "--config", yaml, "--mode", "faithful", "--class-weights", "none"])
    assert (seen["cfg"].mode, seen["cfg"].class_weights) == ("faithful", "none")
    assert seen["out"] == tmp_path / "runs" / "birnn_hatexplain_3c_lam100_s42_cwnone"


def test_cli_train_refuses_to_overwrite_a_finished_run_without_force(monkeypatch, tmp_path):
    from hxrepro import cli

    trained = []
    monkeypatch.setattr(cli, "train_run", lambda cfg, out: trained.append(out))
    yaml, out = REPO / "configs" / "birnn_attn.yaml", tmp_path / "run"
    _finished(out, load_config(yaml))
    with pytest.raises(SystemExit, match="--force") as refusal:
        cli.main(["train", "--config", str(yaml), "--out", str(out)])
    assert str(out) in str(refusal.value) and trained == []
    assert cli.main(["train", "--config", str(yaml), "--out", str(out), "--force"]) == 0
    assert trained == [out]
    (out / RESULT_FILE).unlink()  # a directory without a finished run is trained into as before
    assert cli.main(["train", "--config", str(yaml), "--out", str(out)]) == 0
    assert trained == [out, out]


def test_cli_r0_refuses_to_overwrite_a_finished_result_without_force(monkeypatch, tmp_path):
    from hxrepro import cli

    evaluated = []
    monkeypatch.setattr("hxrepro.r0_checkpoint.run",
                        lambda out: evaluated.append(out) or {"test": {"acc": 0.67}, "eraser": {}})
    monkeypatch.setattr(paths, "runs_dir", lambda: tmp_path / "runs")
    out = tmp_path / "runs" / "r0"  # the default --out
    out.mkdir(parents=True)
    (out / RESULT_FILE).write_text(json.dumps({"run_id": "r0", "test": {"acc": 0.67}}), encoding="utf8")
    for argv in (["r0"], ["r0", "--out", str(out)]):
        with pytest.raises(SystemExit, match="--force") as refusal:
            cli.main(argv)
        assert str(out) in str(refusal.value) and evaluated == []
    assert cli.main(["r0", "--force"]) == 0 and evaluated == [out]
    other = tmp_path / "half_done"  # explanations without a finished result: evaluated into as before
    other.mkdir()
    (other / "explanations_top5.jsonl").write_text("", encoding="utf8")
    assert cli.main(["r0", "--out", str(other)]) == 0 and evaluated == [out, other]


def test_shortened_runs_default_to_the_smoke_directory(monkeypatch, tmp_path):
    from hxrepro import cli

    runs = tmp_path / "runs"
    monkeypatch.setattr(paths, "runs_dir", lambda: runs)
    seen = {}
    monkeypatch.setattr(cli, "train_run", lambda cfg, out: seen.update(out=out))
    yaml = str(REPO / "configs" / "birnn_hatexplain.yaml")
    cli.main(["train", "--config", yaml, "--limit", "200", "--epochs", "1"])
    assert seen["out"] == runs / "smoke" / "birnn_hatexplain_3c_lam100_s42_lim200_ep1"
    cli.main(["train", "--config", yaml, "--epochs", "1"])
    assert seen["out"] == runs / "smoke" / "birnn_hatexplain_3c_lam100_s42_ep1"
    cli.main(["train", "--config", yaml, "--epochs", "5"])  # the planned length: a planned run
    assert seen["out"] == runs / "birnn_hatexplain_3c_lam100_s42"

    used = []
    monkeypatch.setattr(matrix, "execute", lambda configs, runs_dir, runner, **hooks: used.append(runs_dir) or [])
    matrix.main(["--preset", "r1", "--limit", "32", "--epochs", "1"])
    matrix.main(["--preset", "r1", "--epochs", "1"])
    matrix.main(["--preset", "r1"])
    matrix.main(["--preset", "r1", "--limit", "32", "--runs-dir", str(tmp_path / "elsewhere")])
    assert used == [runs / "smoke", runs / "smoke", runs, tmp_path / "elsewhere"]


def test_cli_att_loss_and_tau_reach_config(monkeypatch, tmp_path, capsys):
    from hxrepro import cli

    seen = {}
    monkeypatch.setattr(cli, "train_run", lambda cfg, out: seen.update(cfg=cfg, out=out))
    monkeypatch.setattr(paths, "runs_dir", lambda: tmp_path / "runs")
    monkeypatch.delenv("HX_TRACEBACK", raising=False)
    yaml = str(REPO / "configs" / "birnn_hatexplain.yaml")
    cases = [  # flags, (mode, att_loss, tau), run directory
        (["--att-loss", "ce", "--tau", "0.2"], ("faithful", "ce", 0.2), "birnn_hatexplain_3c_lam100_s42_ce_tau0.2"),
        (["--tau", "0.2"], ("faithful", "auto", 0.2), "birnn_hatexplain_3c_lam100_s42_tau0.2"),  # faithful-mode tau
        (["--att-loss", "faithful"], ("faithful", "faithful", 1.0), "birnn_hatexplain_3c_lam100_s42"),
        (["--mode", "paper", "--att-loss", "faithful"], ("paper", "faithful", 1.0),
         "birnn_hatexplain_3c_lam100_s42_paper_attfaithful"),
    ]
    for flags, settings, run_id in cases:
        assert cli.main(["train", "--config", yaml, *flags]) == 0
        assert (seen["cfg"].mode, seen["cfg"].att_loss, seen["cfg"].tau) == settings
        assert seen["out"] == tmp_path / "runs" / run_id
    seen.clear()  # without attention supervision both are refused in one line, and no run starts
    for flags in (["--att-loss", "ce"], ["--tau", "0.2"]):
        assert cli.main(["train", "--config", str(REPO / "configs" / "birnn_attn.yaml"), *flags]) == 1
        err = capsys.readouterr().err
        assert err.startswith("hx train: error: ") and "train_att" in err and seen == {}
    with pytest.raises(SystemExit):  # argparse knows the three losses only
        cli.main(["train", "--config", yaml, "--att-loss", "kl"])


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


@pytest.mark.data("word_cache")
def test_explain_run_scores_the_run_model_on_its_toxic_test_posts(tmp_path, monkeypatch, word_posts, fake_vectors):
    from hxrepro import cli, train
    from hxrepro.data import glove

    # explain_run builds the vocabulary again through glove.cached_subset: the vectors the run was trained with
    monkeypatch.setattr(glove, "cached_subset", lambda words: fake_vectors)
    cfg = load_config(REPO / "configs" / "birnn_hatexplain.yaml", epochs=1, limit=48, device="cpu")
    run = tmp_path / cfg.run_id
    train.run(cfg, run, vectors=fake_vectors)
    scores = cli.explain_run(run)

    test_ids = [pid for pid, p in word_posts.items() if p.split == "test"][:48]  # the run's limit, from result.json
    toxic = [pid for pid in test_ids if word_posts[pid].label3 != "normal"]
    records = _jsonl(run / "explanations_top5.jsonl")
    assert [r["annotation_id"] for r in records] == toxic  # its toxic test posts, against their ground truth only
    assert scores["explanation_stats"]["n_posts"] == len(toxic) > 0
    assert set(scores["summary"]) == set(ERASER) and all(math.isfinite(v) for v in scores["summary"].values())
    assert json.loads((run / "eraser_scores.json").read_text(encoding="utf8"))["summary"] == scores["summary"]
    # the model was rebuilt from result.json's config and loaded from model.pt: it gives the run's test scores
    probs = {r["post_id"]: r["probs"] for r in _jsonl(run / "test_predictions.jsonl")}
    for record in records:
        assert list(record["classification_scores"].values()) == pytest.approx(probs[record["annotation_id"]],
                                                                               abs=1e-6)


@pytest.mark.data("word_cache")
def test_bias_run_scores_the_run_predictions(tmp_path, posts, fake_vectors):
    from hxrepro import cli, train
    from hxrepro.data.dataset import top_communities

    cfg = load_config(REPO / "configs" / "birnn_attn.yaml", num_classes=2, epochs=1, limit=64, device="cpu")
    run = tmp_path / cfg.run_id
    train.run(cfg, run, vectors=fake_vectors)
    scores = cli.bias_run(run)
    assert scores["n_test_posts"] == 64  # the posts of the run's test_predictions.jsonl
    assert scores["communities"] == top_communities(posts)  # chosen on the whole dataset, as the notebook does
    assert set(scores["gmb"]) == set(scores["per_community"]) == {"subgroup", "bpsn", "bnsp"}
    assert scores["ci"]["n_boot"] == 1000
    saved = json.loads((run / "bias_scores.json").read_text(encoding="utf8"))
    assert saved["n_test_posts"] == 64 and saved["communities"] == scores["communities"]


def test_explain_and_bias_refuse_a_run_of_the_other_class_count(tmp_path):
    from hxrepro import cli

    for n in (2, 3):
        _finished(tmp_path / f"{n}c", load_config(REPO / "configs" / "birnn_attn.yaml", num_classes=n))
    with pytest.raises(ValueError, match="3-class"):
        cli.explain_run(tmp_path / "2c")
    with pytest.raises(ValueError, match="2-class"):
        cli.bias_run(tmp_path / "3c")


def test_the_hatexplain_only_steps_refuse_a_davidson_run_and_r0_before_reading_any_data(tmp_path, monkeypatch):
    """Explanations, the normal posts' attention and bias scores are scored against HateXplain's rationales and target
    communities: a run trained on Davidson (``hx crosseval`` scores it) and R0's folder (the released checkpoint, which
    has no model.pt: ``hx r0`` evaluates and explains it) are refused before any data is read or file written."""
    from hxrepro import cli, train
    from hxrepro.config import TrainConfig
    from hxrepro.data import dataset
    from hxrepro.evaluate import crossdata

    def read(*args, **kwargs):
        raise AssertionError("data read")

    for module, name in ((train, "prepare"), (dataset, "load_posts"), (dataset, "load_divisions")):
        monkeypatch.setattr(module, name, read)
    runs = {"davidson_3c": load_config(REPO / "configs" / "birnn_attn.yaml", dataset="davidson"),
            "davidson_2c": load_config(REPO / "configs" / "bert.yaml", dataset="davidson", num_classes=2),
            "r0": TrainConfig(variant=crossdata.R0_VARIANT, model="bert", learning_rate=0.0, batch_size=32)}
    for name, cfg in runs.items():
        _finished(tmp_path / name, cfg)
    for step in (cli.explain_run, cli.normal_attention_run):
        with pytest.raises(ValueError, match=r"trained on HateXplain.*trained on davidson.*`hx crosseval"):
            step(tmp_path / "davidson_3c")
        with pytest.raises(ValueError, match=r"holds R0.*`hx r0`"):
            step(tmp_path / "r0")
    with pytest.raises(ValueError, match=r"trained on HateXplain.*trained on davidson.*`hx crosseval"):
        cli.bias_run(tmp_path / "davidson_2c")
    assert {path.name for path in tmp_path.rglob("*") if path.is_file()} == {RESULT_FILE}  # not a file written


def test_bias_report_refuses_predictions_of_which_no_post_is_a_test_post(tmp_path):
    """No AUC can be computed on zero posts: a predictions file without any test post of the split (another dataset's)
    is refused, by counts, instead of being scored as NaN."""
    from hxrepro.evaluate.bias import BIAS_FILE, bias_report

    predictions = tmp_path / "test_predictions.jsonl"
    predictions.write_text("".join(json.dumps({"post_id": f"davidson_{i}", "label": i % 2, "probs": [0.5, 0.5]}) + "\n"
                                   for i in range(4)), encoding="utf8")
    with pytest.raises(ValueError, match="none of its 4 predictions is a test post"):
        bias_report(predictions, {}, {"train": ["davidson_0"], "test": ["post_1", "post_2"]})
    assert not (tmp_path / BIAS_FILE).exists()


# Made-up posts of plain words, each split with words of its own.
SYNTHETIC_WORDS = {"train": ("they", "are", "very", "rude"), "val": ("people", "here"), "test": ("always", "again")}


def _synthetic_hatexplain(folder):
    """HateXplain-shaped files of made-up posts in ``folder``: two posts of each class in every split
    (toxic ones with 2 or 3 rationales) and one undecided post; returns their paths by name."""
    data, divisions = {}, {"train": [], "val": [], "test": []}
    for split, ids in divisions.items():
        words = SYNTHETIC_WORDS[split]
        for label in ("hatespeech", "normal", "offensive"):
            for j in range(2):
                pid = f"{split}_{label}_{j}"
                tokens = [words[(j + i) % len(words)] for i in range(4 + j)]
                rationales = [] if label == "normal" else [[int(i < 2) for i in range(len(tokens))]] * (2 + j)
                annotators = [{"label": label, "annotator_id": a, "target": ["Women"]} for a in range(3)]
                data[pid] = {"post_id": pid, "annotators": annotators, "rationales": rationales,
                             "post_tokens": tokens}
                ids.append(pid)
    data["undecided"] = {"post_id": "undecided", "rationales": [], "post_tokens": list(SYNTHETIC_WORDS["train"][:3]),
                         "annotators": [{"label": label, "annotator_id": a, "target": ["None"]}
                                        for a, label in enumerate(("hatespeech", "normal", "offensive"))]}
    divisions["train"].append("undecided")
    folder.mkdir(parents=True)
    files = {"dataset.json": data, "post_id_divisions.json": divisions}
    for name, content in files.items():
        (folder / name).write_text(json.dumps(content), encoding="utf8")
    return {name: folder / name for name in files}


class _WordIdTokenizer:
    """Stands in for the BERT tokenizer of the HF cache: one id per word."""

    cls_token_id, sep_token_id = 101, 102

    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=True):
        return [self.vocab.setdefault(word, 1000 + len(self.vocab)) for word in text.split()]


def test_hx_data_builds_both_caches_from_the_pinned_files(tmp_path, monkeypatch, capsys):
    from hxrepro import cli
    from hxrepro.data import download, glove, preprocess
    from hxrepro.data.align import load_cache

    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    files = _synthetic_hatexplain(tmp_path / "hatexplain")
    for name, path in files.items():  # pinned like the real files, so that fetch_hatexplain keeps them
        monkeypatch.setitem(download.SHA256, name, hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(download.urllib.request, "urlretrieve", lambda *args: pytest.fail("a download started"))
    monkeypatch.setattr(preprocess, "load_bert_tokenizer", _WordIdTokenizer)
    monkeypatch.setattr(preprocess, "_text_processor", lambda: types.SimpleNamespace(pre_process_doc=str.split))
    assert cli.main(["data"]) == 0
    out = capsys.readouterr().out
    assert "cache word: 18 posts," in out and "cache bert: 18 posts," in out  # the undecided post is left out
    divisions = json.loads(files["post_id_divisions.json"].read_text(encoding="utf8"))
    split_of = {pid: split for split, ids in divisions.items() for pid in ids if pid != "undecided"}
    for mode in ("word", "bert"):  # both caches, in the data directory
        assert {pid: post.split for pid, post in load_cache(mode).items()} == split_of
    assert json.loads((tmp_path / "hatexplain" / "SOURCE.json").read_text(encoding="utf8"))["commit"] == download.COMMIT

    requested = []
    monkeypatch.setattr(glove, "download_glove", lambda: requested.append("download"))
    monkeypatch.setattr(glove, "cached_subset", lambda words: requested.append(set(words)) or {"they": None})
    assert cli.main(["data", "--glove"]) == 0
    train_words = {w for post in load_cache("word").values() if post.split == "train" for w in post.tokens}
    assert requested == ["download", train_words]  # GloVe is looked up for the training words of the word cache
    assert f"GloVe subset: 1 of {len(train_words)} training words" in capsys.readouterr().out


@pytest.fixture
def shipped_cache(tmp_path, monkeypatch):
    """A BERT cache of made-up HateXplain-shaped files, built in one data directory and shipped in a folder (as the
    Kaggle bundle ships it), and a fresh data directory holding the same pinned files: ``(folder, fresh data dir)``.
    Building or downloading anything afterwards fails the test."""
    from hxrepro import cli
    from hxrepro.data import download, preprocess

    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path / "built"))
    files = _synthetic_hatexplain(tmp_path / "built" / "hatexplain")
    for name, path in files.items():  # pinned like the real files, so that fetch_hatexplain keeps them
        monkeypatch.setitem(download.SHA256, name, hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(download.urllib.request, "urlretrieve", lambda *args: pytest.fail("a download started"))
    monkeypatch.setattr(preprocess, "load_bert_tokenizer", _WordIdTokenizer)
    monkeypatch.setattr(preprocess, "_text_processor", lambda: types.SimpleNamespace(pre_process_doc=str.split))
    assert cli.main(["data"]) == 0
    folder = tmp_path / "bundle" / "data" / "cache"
    folder.mkdir(parents=True)
    for name in ("aligned_bert.jsonl.gz", "aligned_bert.report.json"):  # R2 needs the BERT cache only
        (folder / name).write_bytes((tmp_path / "built" / "cache" / name).read_bytes())
    fresh = tmp_path / "fresh"
    (fresh / "hatexplain").mkdir(parents=True)
    for name, path in files.items():
        (fresh / "hatexplain" / name).write_bytes(path.read_bytes())
    monkeypatch.setenv("HX_DATA_DIR", str(fresh))
    monkeypatch.setattr(preprocess, "load_bert_tokenizer", lambda *args, **kwargs: pytest.fail("a cache was built"))
    monkeypatch.setattr(preprocess, "_text_processor", lambda: pytest.fail("ekphrasis was loaded"))
    return folder, fresh


def test_hx_data_installs_a_shipped_cache_instead_of_building_it(shipped_cache, capsys):
    from hxrepro import cli
    from hxrepro.data.align import load_cache

    folder, fresh = shipped_cache
    capsys.readouterr()
    assert cli.main(["data", "--cache-from", str(folder)]) == 0
    report = json.loads((folder / "aligned_bert.report.json").read_text(encoding="utf8"))
    printed = capsys.readouterr().out
    assert f"cache bert: installed from {folder}, 18 posts, cache_sha256 {report['cache_sha256']}" in printed
    for name in ("aligned_bert.jsonl.gz", "aligned_bert.report.json"):  # the shipped bytes, as they are
        assert (fresh / "cache" / name).read_bytes() == (folder / name).read_bytes()
    assert len(load_cache("bert")) == 18 and not (fresh / "cache" / "aligned_word.jsonl.gz").exists()


def _decompress(folder):
    """``aligned_bert.jsonl.gz`` replaced by its content, ``aligned_bert.jsonl``, as Kaggle may unpack the nested
    .gz of a Dataset; returns that content."""
    content = gzip.decompress((folder / "aligned_bert.jsonl.gz").read_bytes())
    (folder / "aligned_bert.jsonl").write_bytes(content)
    (folder / "aligned_bert.jsonl.gz").unlink()
    return content


def test_hx_data_installs_a_shipped_cache_that_kaggle_decompressed(shipped_cache, capsys):
    from hxrepro import cli
    from hxrepro.data.align import load_cache

    folder, fresh = shipped_cache
    shipped = (folder / "aligned_bert.jsonl.gz").read_bytes()
    content = _decompress(folder)
    capsys.readouterr()
    assert cli.main(["data", "--cache-from", str(folder)]) == 0
    report = json.loads((folder / "aligned_bert.report.json").read_text(encoding="utf8"))
    printed = capsys.readouterr().out
    assert f"cache bert: installed from {folder}, 18 posts, cache_sha256 {report['cache_sha256']}" in printed
    installed = {path.name: path.read_bytes() for path in (fresh / "cache").iterdir()}
    assert installed == {"aligned_bert.jsonl.gz": gzip.compress(content, mtime=0),  # as build_cache compresses it
                         "aligned_bert.report.json": (folder / "aligned_bert.report.json").read_bytes()}
    assert installed["aligned_bert.jsonl.gz"] == shipped and len(load_cache("bert")) == 18


@pytest.mark.parametrize("shape", ["jsonl.gz", "jsonl"])  # as shipped, or decompressed by Kaggle
@pytest.mark.parametrize("damage, reason", [("content", "cache_sha256"), ("data", "other HateXplain files"),
                                            ("mode", "aligned_word")])
def test_hx_data_refuses_a_shipped_cache_that_is_not_what_its_report_says(shipped_cache, damage, reason, shape):
    from hxrepro import cli

    folder, fresh = shipped_cache
    report_path = folder / "aligned_bert.report.json"
    report = json.loads(report_path.read_text(encoding="utf8"))
    if damage == "content":  # a post less: the content no longer hashes to the report's cache_sha256
        cache = folder / "aligned_bert.jsonl.gz"
        cache.write_bytes(gzip.compress(b"".join(gzip.decompress(cache.read_bytes()).splitlines(True)[1:]), mtime=0))
    elif damage == "data":  # a cache built from other dataset files than the pinned ones
        report["data_sha256"]["dataset.json"] = "0" * 64
    else:  # a report of the other token mode
        report["mode"] = "word"
    report_path.write_text(json.dumps(report), encoding="utf8")
    if shape == "jsonl":
        _decompress(folder)
    with pytest.raises(SystemExit, match=reason):
        cli.main(["data", "--cache-from", str(folder)])
    assert not (fresh / "cache").exists() or not any((fresh / "cache").iterdir())  # nothing installed


def test_hx_data_needs_the_cache_beside_its_report(shipped_cache, capsys):
    from hxrepro import cli

    folder, fresh = shipped_cache
    (folder / "aligned_bert.jsonl.gz").unlink()
    assert cli.main(["data", "--cache-from", str(folder)]) == 1  # a user error: one line, no traceback
    err = capsys.readouterr().err
    assert err.startswith("hx data: error: ") and "neither aligned_bert.jsonl.gz nor aligned_bert.jsonl" in err
    assert not (fresh / "cache").exists() or not any((fresh / "cache").iterdir())


def test_hx_data_needs_a_cache_in_the_folder_it_installs_from(shipped_cache):
    from hxrepro import cli

    folder, _ = shipped_cache
    with pytest.raises(SystemExit, match="no aligned cache"):
        cli.main(["data", "--cache-from", str(folder.parent)])


def test_cli_table_writes_files(tmp_path, capsys, monkeypatch):
    from hxrepro import cli

    results = tmp_path / "results"  # the committed layout: R0's run directory, then a directory of runs
    _released_run(results / "r0")
    _fake_run(results / "r1", "bert", 3, 0, 42, eraser=ERASER)
    assert cli.main(["table", "--runs", str(results / "r0"), str(results / "r1"), "--out", str(tmp_path / "out")]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("2 runs -> ")
    for name in ("table5_reproduction.md", "table5_reproduction.csv", "runs.md", "runs.csv"):
        assert (tmp_path / "out" / name).exists() and str(tmp_path / "out" / name) in printed, name
    monkeypatch.setattr(paths, "runs_dir", lambda: results / "r1")  # the defaults: runs/ into results/
    monkeypatch.setattr(paths, "results_dir", lambda: tmp_path / "default")
    assert cli.main(["table"]) == 0
    assert list(pd.read_csv(tmp_path / "default" / "runs.csv").run_id) == ["bert_3c_lam0_s42"]


def test_table_refuses_empty_or_shrinking_without_force(tmp_path):
    from hxrepro import cli

    runs, out, empty = tmp_path / "runs", tmp_path / "out", tmp_path / "empty"
    empty.mkdir()  # a folder that holds no run: a --runs path that is no directory is refused as mistyped
    for seed in (42, 43):
        _fake_run(runs, "birnn_attn", 3, 0, seed)
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    (runs / "birnn_attn_3c_lam0_s43" / RESULT_FILE).unlink()  # e.g. a machine that lacks a run of runs.csv
    for root, reason in ((runs, "birnn_attn_3c_lam0_s43"), (empty, "no finished")):
        with pytest.raises(SystemExit, match="^hx table: error: ") as refusal:
            cli.main(["table", "--runs", str(root), "--out", str(out)])
        assert reason in str(refusal.value) and "--force" in str(refusal.value)
        assert {path.name: path.read_bytes() for path in out.iterdir()} == before  # not a byte written
    done = subprocess.run([sys.executable, "-m", "hxrepro.cli", "table", "--runs", str(empty), "--out", str(out)],
                          capture_output=True, text=True, encoding="utf8", errors="replace")
    # the refusal is its own stderr line: a library warning printed before it (e.g. numpy's notice that the smallest
    # subnormal is zero, on a machine that flushes denormals) must not fail the Colab preflight, which runs this file
    assert done.returncode == 1 and done.stdout == ""
    assert any(line.startswith("hx table: error: ") for line in done.stderr.splitlines()), done.stderr
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
    assert cli.main(["table", "--runs", str(runs), "--out", str(out), "--force"]) == 0
    assert list(pd.read_csv(out / "runs.csv").run_id) == ["birnn_attn_3c_lam0_s42"]
    assert cli.main(["table", "--runs", str(empty), "--out", str(tmp_path / "fresh"), "--force"]) == 0
    assert pd.read_csv(tmp_path / "fresh" / "runs.csv").empty  # forced: the tables of no run


def test_table_refuses_a_runs_root_that_is_no_directory(tmp_path, capsys):
    """A mistyped path of a long ``--runs`` list would drop its runs silently, past the guards of the tables in --out
    (a fresh --out, or --force): every root that is not an existing directory is refused (``report.check_roots``),
    each named, in one line with exit code 1, before anything is read or written, whatever --force is."""
    from hxrepro import cli

    runs, out = tmp_path / "runs", tmp_path / "out"
    _fake_run(runs, "birnn_attn", 3, 0, 42)
    (tmp_path / "notes.txt").write_text("a file, not a folder of runs\n", encoding="utf8")
    wrong = [tmp_path / "results" / "r1", tmp_path / "notes.txt"]
    for force in ([], ["--force"]):
        assert cli.main(["table", "--runs", str(runs), *map(str, wrong), "--out", str(out), *force]) == 1
        err = capsys.readouterr().err
        assert err.startswith("hx table: error: --runs names ") and err.count("\n") == 1, err
        assert all(str(path) in err for path in wrong) and str(runs) + "," not in err, err
        assert not out.exists()  # not a byte written
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0  # the roots that exist: written


def test_table_refuses_runs_that_lack_a_recorded_id_whatever_their_number(tmp_path):
    """The guard compares run ids, not counts (code:C2): a machine with only the 18 R2 runs must not replace the
    13 committed R0/R1 ids. Naming every directory that holds the recorded runs lets the tables grow."""
    from hxrepro import cli

    runs, aside, out = tmp_path / "runs", tmp_path / "aside", tmp_path / "out"
    for seed in (42, 43):
        _fake_run(runs, "birnn_attn", 3, 0, seed)
    assert cli.main(["table", "--runs", str(runs), "--out", str(out)]) == 0
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    (runs / "birnn_attn_3c_lam0_s43").rename(aside)  # s43 is no longer in runs/
    for seed in (44, 45):  # runs/ holds as many runs as runs.csv lists (s42, s44), then more (s42, s44, s45)
        _fake_run(runs, "birnn_attn", 3, 0, seed)
        with pytest.raises(SystemExit, match="^hx table: error: ") as refusal:
            cli.main(["table", "--runs", str(runs), "--out", str(out)])
        assert "missing: birnn_attn_3c_lam0_s43" in str(refusal.value) and "--force" in str(refusal.value)
        assert {path.name: path.read_bytes() for path in out.iterdir()} == before  # not a byte written
    assert cli.main(["table", "--runs", str(runs), str(aside), "--out", str(out)]) == 0  # every recorded id: written
    assert list(pd.read_csv(out / "runs.csv").run_id) == [f"birnn_attn_3c_lam0_s{seed}" for seed in (42, 43, 44, 45)]


@pytest.mark.parametrize("content", ["", "variant,seed\nbert,42\n", 'run_id\n"bert_3c_lam0_s42\n'])
def test_table_refuses_a_runs_csv_it_cannot_read(tmp_path, content):
    """An empty, edited or broken runs.csv in --out tells no recorded run id: refused, never taken for none."""
    from hxrepro import cli

    runs, out = tmp_path / "runs", tmp_path / "out"
    _fake_run(runs, "bert", 3, 0, 42)
    out.mkdir()
    (out / "runs.csv").write_text(content, encoding="utf8")
    with pytest.raises(SystemExit, match="^hx table: error: ") as refusal:
        cli.main(["table", "--runs", str(runs), "--out", str(out)])
    assert str(out / "runs.csv") in str(refusal.value) and "--force" in str(refusal.value)
    assert [path.name for path in out.iterdir()] == ["runs.csv"]  # nothing written
    assert (out / "runs.csv").read_text(encoding="utf8") == content
    assert cli.main(["table", "--runs", str(runs), "--out", str(out), "--force"]) == 0
    assert list(pd.read_csv(out / "runs.csv").run_id) == ["bert_3c_lam0_s42"]


def test_cli_user_error_prints_one_line(monkeypatch, capsys):
    from hxrepro import cli

    argv = ["train", "--config", str(REPO / "configs" / "bert.yaml"), "--lambda", "100"]
    monkeypatch.delenv("HX_TRACEBACK", raising=False)
    assert cli.main(argv) == 1
    err = capsys.readouterr().err
    assert err.startswith("hx train: error: ") and len(err.splitlines()) == 1 and "Traceback" not in err
    monkeypatch.setenv("HX_TRACEBACK", "1")
    with pytest.raises(ValueError, match="att_lambda"):
        cli.main(argv)


@pytest.mark.parametrize("flags", [["--lambda", "-1"], ["--lambda", "0"], ["--lambda", "inf"], ["--epochs", "0"],
                                   ["--limit", "-3"], ["--seed", "-1"]])
def test_hx_train_refuses_a_setting_out_of_bounds_in_one_line_before_any_run(monkeypatch, tmp_path, capsys, flags):
    """The parser takes any number; the configuration refuses one out of its bounds, and lambda 0 with the attention
    supervision of birnn_hatexplain.yaml (the ablation's run id), before a run starts."""
    from hxrepro import cli

    started = []
    monkeypatch.setattr(cli, "train_run", lambda cfg, out: started.append(out))
    monkeypatch.delenv("HX_TRACEBACK", raising=False)
    yaml = str(REPO / "configs" / "birnn_hatexplain.yaml")
    assert cli.main(["train", "--config", yaml, *flags, "--out", str(tmp_path / "run")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("hx train: error: ") and len(err.splitlines()) == 1 and started == []
    assert not (tmp_path / "run").exists()


def test_cli_missing_file_prints_one_line(monkeypatch, capsys):
    from hxrepro import cli

    monkeypatch.delenv("HX_TRACEBACK", raising=False)
    assert cli.main(["explain", "--run", "no/such/run"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("hx explain: error: ") and len(err.splitlines()) == 1


@pytest.mark.parametrize("argv, broken, error", [
    (["data"], "fetch_hatexplain", "offline"),  # the first download of hx data, on a machine without network
    (["data", "--glove"], "download_glove", "incomplete"),  # 2.2 GB, the step most likely to break
    (["data", "--glove"], "download_glove", "offline"),
])
def test_a_download_that_breaks_ends_hx_data_in_one_line(monkeypatch, capsys, argv, broken, error):
    """An interrupted download (``glove.IncompleteDownloadError``) and one without network (``URLError``) are
    ``OSError``s: one line with exit code 1, as every other user error, and HX_TRACEBACK=1 keeps the traceback."""
    from urllib.error import URLError

    from hxrepro import cli
    from hxrepro.data import align, download, glove

    raised = {"incomplete": glove.IncompleteDownloadError("incomplete download of glove.840B.300d.zip: size 5 of 9 "
                                                          "bytes; call again to resume"),
              "offline": URLError("made-up: no network")}[error]

    def fail(*args, **kwargs):
        raise raised

    monkeypatch.setattr(download, "fetch_hatexplain", lambda: None)  # the HateXplain files and the caches are there
    monkeypatch.setattr(align, "build_cache", lambda mode: {"n_posts": 0, "n_mask_adjusted": 0})
    monkeypatch.setattr(download if broken == "fetch_hatexplain" else glove, broken, fail)
    monkeypatch.delenv("HX_TRACEBACK", raising=False)
    assert cli.main(argv) == 1
    assert capsys.readouterr().err == f"hx data: error: {raised}\n"
    monkeypatch.setenv("HX_TRACEBACK", "1")
    with pytest.raises(type(raised)):
        cli.main(argv)


def test_missing_cache_message_names_command(tmp_path, monkeypatch):
    from hxrepro.data import align, glove

    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="not found; run `hx data`"):
        align.load_cache("word")
    with pytest.raises(FileNotFoundError, match="not found; run `hx data --glove`"):
        glove.cached_subset({"a"})
