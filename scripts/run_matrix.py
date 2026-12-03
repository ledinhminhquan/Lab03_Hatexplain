"""Run matrix of the reproduction (spec section 6) and of its phase 2, idempotent and resumable.

Presets (``PRESETS``; 3 seeds by default, ``--seeds``):

- ``r1``, on CPU: BiRNN-Attn and BiRNN-HateXplain, 3 and 2 classes (12 runs);
- ``r2``, on GPU: BERT, BERT-HateXplain with lambda 100 and with 0.001, 3 and 2 classes (18 runs);
- Option 2 (phase 2 spec section 4.3; arms ``hxrepro.selection.ARMS``, faithful mode, lambda 100):
  ``opt2_birnn`` (BiRNN-HateXplain: ``proposed`` with 3 and 2 classes, ``b1_only`` and ``b2_only`` with 3, and the
  lambda sensitivity, lambda 1 and 10 of ``as_run`` and ``proposed`` with 3 classes and seed 42: 16 runs),
  ``opt2_bert`` (BERT-HateXplain ``proposed``, 3 and 2 classes: 6), ``opt2_bert_2x2`` (``b1_only`` and ``b2_only``,
  3 classes: 6), ``ablation_birnn`` and ``ablation_bert`` (the HateXplain variant without attention supervision,
  lambda 0, 3 and 2 classes: 6 each), ``opt2_bert_lambda`` (BERT-HateXplain's lambda sensitivity, as that of
  ``opt2_birnn``: 4 runs);
- trained on Davidson et al. (2017): ``davidson_birnn`` (BiRNN-Attn) and ``davidson_bert`` (BERT), 3 classes (3 each);
- ``opt2_birnn_best`` and ``opt2_bert_best`` (``BEST_LAMBDA_PRESETS``), planned from the runs directory when the
  matrix starts: the conditional block of BiRNN-HateXplain and of BERT-HateXplain that
  ``hxrepro.selection.conditional_configs`` derives from the lambda chosen on val (0 to 12 runs each). Only a matrix
  that runs them records that choice in the runs directory (``selection.SELECTION_FILES``), once it holds the
  directory; a dry run, or a plan that another script lists, writes nothing.

After training, each run gets its post-processing (``post_processing``): a 3-class HateXplain run ``explain`` (its
[Attn] explanations scored), a 2-class one ``bias`` (its community bias), and every run, one trained on Davidson
included, ``crosseval`` (``hx crosseval``: Davidson's test split) once Davidson's cache of its token mode is there
(``hx data --davidson``); a run trained on Davidson gets ``crosseval`` only. Before its plan, the matrix names each
missing Davidson cache in a warning, with the command that builds it (``davidson.build_command``), and
``--require-crosseval`` refuses the plan instead. ``--only RUN_ID ...`` keeps the runs of the preset that have these
run ids. A run whose ``result.json`` is valid (a JSON object with a ``test``
key) and holds the planned configuration is not trained again, a directory without one is redone, and a directory
holding a finished run of another configuration is a conflict (``RunConflict``), never taken for the planned run; a
field that an older ``result.json`` lacks takes its default (``hxrepro.config.config_differences``), so the runs
trained before the phase-2 fields existed are planned runs, which the matrix only post-processes. A post-processing
step runs only if its output file is missing, so a crash between training and ``explain`` loses nothing; the dry run
marks each step of a finished run done or to do by that same test (a run to train has all its steps to do: training
removes the outputs of an earlier model). A step that fails is recorded and the matrix goes on with the next step and
run; the exit code is 1 when any step failed, 2 when the plan is refused (an ``--only`` run id outside the preset, a
conditional preset before its lambda grid is trained, a missing Davidson cache with ``--require-crosseval``) or
another matrix holds the runs directory. Only one matrix at a time works in a runs directory (lock file
``.matrix.lock``).

Usage: ``python scripts/run_matrix.py --preset r1 [--seeds 42 43 44] [--only RUN_ID ...] [--dry-run]
[--require-crosseval]``.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, NamedTuple, Protocol, Sequence

from hxrepro import cli, paths, selection
from hxrepro.config import TrainConfig, config_differences, load_config
from hxrepro.data import davidson

REPO = Path(__file__).resolve().parents[1]
ERASER_FILE = "eraser_scores.json"
BIAS_FILE = "bias_scores.json"
CROSS_FILE = "davidson_eval.json"  # hxrepro.evaluate.crossdata.CROSS_FILE, which imports torch
LOCK_FILE = ".matrix.lock"
DEFAULT_SEEDS = (42, 43, 44)
BOTH_CLASS_COUNTS = (3, 2)
THREE_CLASSES = (3,)


class PresetEntry(NamedTuple):
    """Runs of one variant in a preset: its YAML (``configs/<variant>.yaml``) with ``overrides``, for each number of
    classes of ``class_counts`` and each seed of ``seeds`` (``None``: the seeds of the command line)."""

    variant: str
    overrides: dict
    class_counts: tuple[int, ...]
    seeds: tuple[int, ...] | None


ARMS = selection.ARMS
ABLATION = {"train_att": False, "att_lambda": 0.0}
DAVIDSON = {"dataset": "davidson"}


def _lambda_sensitivity(variant: str) -> tuple[PresetEntry, ...]:
    """The lambda sensitivity of ``variant`` (spec section 4.3): the lambdas of the grid that the main runs (lambda
    100) leave out, for the arms whose lambda is chosen on val, with 3 classes and the selection's seed."""
    return tuple(PresetEntry(variant, {**ARMS[arm], "att_lambda": lam}, THREE_CLASSES, (selection.SELECTION_SEED,))
                 for lam in selection.GRID if lam != selection.MAIN_LAMBDA for arm in selection.LAMBDA_ARMS)


# preset -> its entries, in plan order (module docstring)
PRESETS: dict[str, tuple[PresetEntry, ...]] = {
    "r1": (PresetEntry("birnn_attn", {}, BOTH_CLASS_COUNTS, None),
           PresetEntry("birnn_hatexplain", {}, BOTH_CLASS_COUNTS, None)),
    "r2": (PresetEntry("bert", {}, BOTH_CLASS_COUNTS, None),
           PresetEntry("bert_hatexplain", {"att_lambda": 100.0}, BOTH_CLASS_COUNTS, None),
           PresetEntry("bert_hatexplain", {"att_lambda": 0.001}, BOTH_CLASS_COUNTS, None)),
    "opt2_birnn": (PresetEntry("birnn_hatexplain", ARMS["proposed"], BOTH_CLASS_COUNTS, None),
                   PresetEntry("birnn_hatexplain", ARMS["b1_only"], THREE_CLASSES, None),
                   PresetEntry("birnn_hatexplain", ARMS["b2_only"], THREE_CLASSES, None),
                   *_lambda_sensitivity("birnn_hatexplain")),
    "ablation_birnn": (PresetEntry("birnn_hatexplain", ABLATION, BOTH_CLASS_COUNTS, None),),
    "opt2_bert": (PresetEntry("bert_hatexplain", ARMS["proposed"], BOTH_CLASS_COUNTS, None),),
    "opt2_bert_2x2": (PresetEntry("bert_hatexplain", ARMS["b1_only"], THREE_CLASSES, None),
                      PresetEntry("bert_hatexplain", ARMS["b2_only"], THREE_CLASSES, None)),
    "ablation_bert": (PresetEntry("bert_hatexplain", ABLATION, BOTH_CLASS_COUNTS, None),),
    "opt2_bert_lambda": _lambda_sensitivity("bert_hatexplain"),
    "davidson_birnn": (PresetEntry("birnn_attn", DAVIDSON, THREE_CLASSES, None),),
    "davidson_bert": (PresetEntry("bert", DAVIDSON, THREE_CLASSES, None),),
}
# The presets planned from the runs directory (selection.conditional_configs), each with the variant whose lambda it
# chooses, and every preset name.
BEST_LAMBDA_PRESETS = {"opt2_birnn_best": "birnn_hatexplain", "opt2_bert_best": "bert_hatexplain"}
PRESET_NAMES = (*PRESETS, *BEST_LAMBDA_PRESETS)


class Runner(Protocol):
    """The steps of a run, injectable so that tests can record the calls."""

    def train(self, cfg: TrainConfig, out_dir: Path) -> object: ...

    def explain(self, out_dir: Path) -> object: ...

    def bias(self, out_dir: Path) -> object: ...

    def crosseval(self, out_dir: Path) -> object: ...


class CliRunner:
    """Runs the steps in this process through ``hxrepro.cli``."""

    def train(self, cfg: TrainConfig, out_dir: Path) -> object:
        return cli.train_run(cfg, out_dir)

    def explain(self, out_dir: Path) -> object:
        return cli.explain_run(out_dir)

    def bias(self, out_dir: Path) -> object:
        return cli.bias_run(out_dir)

    def crosseval(self, out_dir: Path) -> object:
        return cli.crosseval_run(out_dir)


class RunConflict(RuntimeError):
    """A run directory holds a finished run of another configuration than the planned one."""


class MatrixLocked(RuntimeError):
    """Another run matrix works in the runs directory."""


class Failure(NamedTuple):
    """A step of a run that raised: the run, the step (``train``, ``explain``, ``bias`` or ``crosseval``) and the
    exception."""

    run_id: str
    step: str
    error_type: str
    message: str


def plan(
    preset: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    config_dir: Path = REPO / "configs",
    *,
    epochs: int | None = None,
    limit: int | None = None,
    runs_dir: Path | None = None,
    only: Sequence[str] | None = None,
    record: bool = False,
) -> list[TrainConfig]:
    """Configurations of ``preset``: entry by entry of ``PRESETS``, then by number of classes, then by seed (the
    entry's, or ``seeds``); ``epochs`` and ``limit``, when given, override every one of them.

    A preset of ``BEST_LAMBDA_PRESETS`` is planned from the lambda grid of its variant trained in ``runs_dir``, which
    it needs (``selection.conditional_configs``); its choice is recorded there only with ``record``, which only a
    matrix that runs the plan sets (``main``), so that listing a plan writes nothing. With ``only``, the
    configurations with these run ids, in plan order. Raises ``ValueError`` for an unknown preset, for ``only`` naming
    a run id the preset does not plan (every such id named) and for a preset of ``BEST_LAMBDA_PRESETS`` without
    ``runs_dir``, and ``selection.GridIncomplete`` (a ``ValueError``) for one whose grid lacks runs.
    """
    if preset not in PRESET_NAMES:
        raise ValueError(f"preset must be one of {sorted(PRESET_NAMES)}, got {preset!r}")
    extra = {k: v for k, v in (("epochs", epochs), ("limit", limit)) if v is not None}
    if preset in BEST_LAMBDA_PRESETS:
        if runs_dir is None:
            raise ValueError(f"preset {preset} is planned from the lambda grid in a runs directory: give runs_dir")
        configs = selection.conditional_configs(runs_dir, tuple(seeds), variant=BEST_LAMBDA_PRESETS[preset],
                                                record=record, config_dir=config_dir, **extra)
    else:
        configs = [load_config(Path(config_dir) / f"{entry.variant}.yaml", **entry.overrides, num_classes=num_classes,
                               seed=seed, **extra)
                   for entry in PRESETS[preset] for num_classes in entry.class_counts
                   for seed in (entry.seeds if entry.seeds is not None else seeds)]
    if only is not None:
        planned, wanted = {cfg.run_id for cfg in configs}, set(only)
        unknown = [run_id for run_id in dict.fromkeys(only) if run_id not in planned]
        if unknown:
            raise ValueError(f"preset {preset!r} plans no run {', '.join(unknown)} (seeds {' '.join(map(str, seeds))})")
        configs = [cfg for cfg in configs if cfg.run_id in wanted]
    return configs


def is_complete(run_dir: Path, cfg: TrainConfig) -> bool:
    """True if ``run_dir`` holds the finished run of ``cfg``, False if it holds no finished run
    (``cli.finished_result``).

    Raises ``RunConflict``, naming the directory and every field that differs, when the finished run there
    has another configuration (``hxrepro.config.config_differences``: ``device`` aside; fields missing from an
    older ``result.json`` take their defaults) or none.
    """
    result = cli.finished_result(run_dir)
    if result is None:
        return False
    differences = config_differences(result.get("config"), cfg)
    if differences:
        raise RunConflict(f"{run_dir} holds a finished run of another configuration ({'; '.join(differences)}); "
                          "move or delete it, or choose another --runs-dir")
    return True


def davidson_cache(cfg: TrainConfig) -> Path:
    """The Davidson cache that the cross-dataset evaluation of a run of ``cfg`` reads (``davidson.cache_path``): the
    WordPiece one for BERT, the word one for every other model."""
    return davidson.cache_path("bert" if cfg.model == "bert" else "word")


def post_processing(cfg: TrainConfig) -> list[tuple[str, str]]:
    """The steps after training of a run of ``cfg``, each with the file whose presence marks it done, in order:
    ``explain`` (``ERASER_FILE``) for a 3-class HateXplain run or ``bias`` (``BIAS_FILE``) for a 2-class one, then
    ``crosseval`` (``CROSS_FILE``) when ``davidson_cache(cfg)`` is there. A run trained on Davidson has neither
    rationales nor target communities to be scored on: ``crosseval`` (its own test split) only."""
    steps = []
    if cfg.dataset == "hatexplain":
        steps.append(("explain", ERASER_FILE) if cfg.num_classes == 3 else ("bias", BIAS_FILE))
    if davidson_cache(cfg).exists():
        steps.append(("crosseval", CROSS_FILE))
    return steps


def execute(configs: Sequence[TrainConfig], runs_dir: Path, runner: Runner, *,
            on_locked: Callable[[], object] | None = None) -> list[Failure]:
    """Train every configuration that is not complete, then run each step of its ``post_processing`` whose output is
    missing.

    A step that raises (an ``Exception``; an interrupt stops the matrix) is recorded and its traceback
    printed, and the matrix goes on with the next step: a run whose training failed, or whose directory is in
    conflict (``RunConflict``), gets no post-processing. Prints a summary at the end and returns the failures, in
    order. Holds ``runs_dir/.matrix.lock`` meanwhile; raises ``MatrixLocked`` when another matrix holds it.
    ``on_locked``, when given, is called once the lock is held, before the first run (``main`` records a conditional
    preset's choice of lambda there).
    """
    runs_dir = Path(runs_dir)
    failures: list[Failure] = []
    with _locked(runs_dir):
        if on_locked is not None:
            on_locked()
        for i, cfg in enumerate(configs, 1):
            out = runs_dir / cfg.run_id
            print(f"[{i}/{len(configs)}] {cfg.run_id}", flush=True)
            try:
                if is_complete(out, cfg):
                    print("  training: done, skipped", flush=True)
                else:
                    runner.train(cfg, out)
            except Exception as err:  # one broken run must not cost the rest of an unattended matrix
                failures.append(_failure(cfg, "train", err))
                continue
            for step, output in post_processing(cfg):
                if not (out / output).exists():
                    try:
                        getattr(runner, step)(out)
                    except Exception as err:
                        failures.append(_failure(cfg, step, err))
    print(f"{len(configs)} runs, {len(failures)} failed steps", flush=True)
    for failure in failures:
        print(f"  {failure.run_id}  {failure.step}  {failure.error_type}: {failure.message}", flush=True)
    return failures


def _failure(cfg: TrainConfig, step: str, err: Exception) -> Failure:
    if not isinstance(err, RunConflict):  # a conflict's message says all; any other error gets its traceback
        traceback.print_exc()
    print(f"  {step} failed: {type(err).__name__}: {err}", flush=True)
    return Failure(cfg.run_id, step, type(err).__name__, str(err))


@contextmanager
def _locked(runs_dir: Path) -> Iterator[None]:
    """Hold ``runs_dir/.matrix.lock`` (created exclusively, holding the process id and start time) and
    remove it on exit; raise ``MatrixLocked`` when the file exists."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    lock = runs_dir / LOCK_FILE
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise MatrixLocked(f"another run matrix is working in {runs_dir}: {lock} exists and names its process; "
                           "if no matrix is running there, delete that file") from None
    try:
        with os.fdopen(fd, "w", encoding="utf8") as fh:
            fh.write(f"pid {os.getpid()}, started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        yield
    finally:
        lock.unlink(missing_ok=True)


def _describe(configs: Sequence[TrainConfig], runs_dir: Path) -> None:
    """Print each run of ``configs`` as ``done``, ``todo`` or ``conflict`` (``is_complete``) with its post-processing
    steps, then the number of runs, of runs to train, of runs in conflict and of steps still to do.

    A step of a finished run is marked ``done`` when its output file is there, the test ``execute`` makes. A run to
    train has every step to do: training removes the outputs of an earlier model (``train.remove_run_results``)
    before ``execute`` makes that test. A conflict's steps are listed unmarked and never counted: ``execute`` skips
    them."""
    todo = conflicts = pending = 0
    for cfg in configs:
        out = runs_dir / cfg.run_id
        try:
            state, conflict = ("done" if is_complete(out, cfg) else "todo"), None
        except RunConflict as err:
            state, conflict = "conflict", err
        steps = [(step, state == "done" and (out / output).exists()) for step, output in post_processing(cfg)]
        then = f"  (+ {', '.join(f'{step} done' if done else step for step, done in steps)})" if steps else ""
        if conflict is not None:
            conflicts += 1
            print(f"conflict  {cfg.run_id}{then}\n  {conflict}")
            continue
        todo += state == "todo"
        pending += sum(not done for _, done in steps)
        print(f"{state}  {cfg.run_id}{then}")
    print(f"{len(configs)} runs, {todo} to train, {conflicts} in conflict, {pending} post-processing steps to do")


def _missing_davidson_caches(configs: Sequence[TrainConfig]) -> list[Path]:
    """The Davidson caches that runs of ``configs`` read (``davidson_cache``) and that are not there, each once, in
    plan order: those runs get no ``crosseval``."""
    return [cache for cache in dict.fromkeys(davidson_cache(cfg) for cfg in configs) if not cache.exists()]


def _shortened(epochs: int | None, limit: int | None) -> bool:
    """Whether runs planned with these overrides are shortened, as ``TrainConfig.is_smoke`` says: ``limit`` set or
    ``epochs`` other than the planned 5 (no YAML of ``configs/`` sets either)."""
    return limit is not None or epochs not in (None, 5)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--preset", required=True, choices=sorted(PRESET_NAMES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--only", nargs="+", metavar="RUN_ID",
                        help="run only the runs of the preset with these run ids (an id it does not plan is an error)")
    parser.add_argument("--dry-run", action="store_true",
                        help="list the runs and their post-processing steps, each marked done or to do; write nothing")
    parser.add_argument("--require-crosseval", action="store_true",
                        help="refuse the plan (exit code 2, before any training, --dry-run included) when a Davidson "
                             "cache that its runs read is missing, instead of planning them without crosseval")
    parser.add_argument("--runs-dir", help="where the run directories live (default: runs/, or runs/smoke/ for "
                                           "runs shortened by --limit or --epochs)")
    parser.add_argument("--epochs", type=int, help="override the epochs (smoke test)")
    parser.add_argument("--limit", type=int, help="keep only the first N posts of every split (smoke test)")
    args = parser.parse_args(argv)
    # as hx does: the per-epoch progress of train.run is logged at INFO
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    if args.runs_dir:
        runs_dir = Path(args.runs_dir)
    else:
        runs_dir = paths.smoke_runs_dir() if _shortened(args.epochs, args.limit) else paths.runs_dir()
    print(f"runs directory: {runs_dir}", flush=True)
    print(f"data directory: {paths.data_dir()}", flush=True)
    try:
        configs = plan(args.preset, args.seeds, epochs=args.epochs, limit=args.limit, runs_dir=runs_dir,
                       only=args.only)
    except ValueError as err:  # an --only run id outside the preset, or a conditional preset before its lambda grid
        print(f"run_matrix: error: {err}", file=sys.stderr)
        return 2
    missing = _missing_davidson_caches(configs)
    if missing and args.require_crosseval:
        print(f"run_matrix: error: --require-crosseval: {', '.join(map(str, missing))} not found (data directory "
              f"{paths.data_dir()}): build it with `{davidson.build_command()}`, or point HX_DATA_DIR at the data "
              "directory that holds it", file=sys.stderr)
        return 2
    # on stdout, before the plan and the runs: kaggle_r2 takes every line after the summary for a failed step
    for cache in missing:  # the safe rebuild: the HateXplain caches already there are installed again, not rebuilt
        print(f"run_matrix: warning: {cache} not found: the runs that read it get no crosseval (build it with "
              f"`{davidson.build_command()}`, or point HX_DATA_DIR at the data directory that holds it)", flush=True)
    if args.dry_run:
        _describe(configs, runs_dir)
        return 0

    def record_choice() -> None:  # the choice of lambda of a conditional preset, once this matrix holds runs_dir
        plan(args.preset, args.seeds, epochs=args.epochs, limit=args.limit, runs_dir=runs_dir, record=True)

    try:
        failures = execute(configs, runs_dir, CliRunner(),
                           on_locked=record_choice if args.preset in BEST_LAMBDA_PRESETS else None)
    except MatrixLocked as err:
        print(f"run_matrix: {err}", file=sys.stderr)
        return 2
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
