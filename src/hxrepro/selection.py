"""Option 2's arms and the choice of the attention-loss weight lambda on val only (spec section 4.3).

``ARMS`` names the four arms of the 2x2 design by the settings that make them: the attention loss of each supervised
head (``att_loss``) and the temperature of the ground truth (``tau``). Every arm runs ``faithful`` mode and lambda 100
(the value of the supervised variants' YAML), except in the lambda sensitivity and the conditional block of
BiRNN-HateXplain and of BERT-HateXplain.

The conditional block of a variant of ``SELECTION_FILES`` (``VARIANT``, BiRNN-HateXplain, unless another is given): for
each arm of ``LAMBDA_ARMS``, ``select_lambda`` chooses lambda* among ``GRID`` by the val macro-F1 of the variant's
3-class seed-42 runs of the grid (``val_macro_f1``: the epoch each run kept; a test score is never read); when lambda*
is not ``MAIN_LAMBDA``, ``conditional_configs`` plans lambda* with 3 and 2 classes and every seed. The runs of the
grid (``scripts/run_matrix.py``, ``GRID_PRESETS``): for BiRNN-HateXplain, R1's lambda-100 run and those of preset
``opt2_birnn``; for BERT-HateXplain, R2's lambda-100 run, the ``proposed`` run of preset ``opt2_bert`` and those of
preset ``opt2_bert_lambda``.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from hxrepro import paths
from hxrepro.config import TrainConfig, config_differences, load_config

RESULT_FILE = "result.json"
# The YAML of each variant (configs/<variant>.yaml): the configuration a planned run of that variant holds.
CONFIG_DIR = paths.REPO_ROOT / "configs"
#: The arms of Option 2 (plan, Global Constraints), by the settings each adds to its variant's YAML.
ARMS: dict[str, dict[str, object]] = {
    "as_run": {"att_loss": "auto", "tau": 1.0},
    "b1_only": {"att_loss": "ce", "tau": 1.0},
    "b2_only": {"att_loss": "auto", "tau": 0.2},
    "proposed": {"att_loss": "ce", "tau": 0.2},
}
#: The variants whose lambda is chosen, each with the file that records its choice in the runs directory
#: (``conditional_configs``); ``VARIANT`` is the default, and ``SELECTION_FILE`` its record.
SELECTION_FILES = {"birnn_hatexplain": "lambda_selection.json",
                   "bert_hatexplain": "lambda_selection_bert_hatexplain.json"}
VARIANT = "birnn_hatexplain"
SELECTION_FILE = SELECTION_FILES[VARIANT]
#: The presets of ``scripts/run_matrix.py`` that train the grid of each variant, as ``GridIncomplete`` names them.
GRID_PRESETS = {"birnn_hatexplain": "--preset opt2_birnn; lambda 100 of as_run: --preset r1",
                "bert_hatexplain": "--preset opt2_bert_lambda; lambda 100 of as_run: --preset r2; "
                                   "lambda 100 of proposed: --preset opt2_bert"}
#: The arms whose lambda is chosen.
LAMBDA_ARMS = ("as_run", "proposed")
#: The lambdas a choice is made among; ``MAIN_LAMBDA``, the paper's, is the main comparison's and wins a tie.
GRID = (1.0, 10.0, 100.0)
MAIN_LAMBDA = 100.0
#: The runs of the grid that a choice reads: 3 classes, seed 42.
SELECTION_CLASSES = 3
SELECTION_SEED = 42
CRITERION = ("val macro-F1 of the epoch each run kept (result.json: the entry of epochs numbered best_epoch); a tie "
             "goes to lambda 100, then to the larger lambda; test scores are never read")


class GridIncomplete(ValueError):
    """The lambda grid of ``variant`` lacks runs, so that lambda cannot be chosen yet: ``missing`` holds their run
    ids, in grid order (arm by arm), which the message names with the presets that train them (``GRID_PRESETS``)."""

    def __init__(self, variant: str, missing: Sequence[str], runs_dir: Path):
        self.variant = variant
        self.missing = tuple(missing)
        super().__init__(f"the lambda grid of {variant} lacks the runs {', '.join(self.missing)} in {runs_dir}: train "
                         f"them first (scripts/run_matrix.py {GRID_PRESETS[variant]})")


def _arm_config(arm: str, att_lambda: float, num_classes: int, seed: int, *, variant: str = VARIANT,
                config_dir: Path = CONFIG_DIR, **overrides) -> TrainConfig:
    """The configuration of ``variant`` (``SELECTION_FILES``) for ``arm`` (``ARMS``) with ``att_lambda``,
    ``num_classes`` and ``seed``, then ``overrides`` (e.g. the ``epochs`` and ``limit`` of a smoke matrix). Raises
    ``ValueError`` for an unknown arm or variant."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {sorted(ARMS)}, got {arm!r}")
    if variant not in SELECTION_FILES:
        raise ValueError(f"variant must be one of {sorted(SELECTION_FILES)}, got {variant!r}")
    return load_config(Path(config_dir) / f"{variant}.yaml", **ARMS[arm], att_lambda=att_lambda,
                       num_classes=num_classes, seed=seed, **overrides)


def val_macro_f1(run_dir: Path) -> float:
    """The val macro-F1 of the epoch that the run in ``run_dir`` kept: the entry of ``result.json["epochs"]`` numbered
    ``best_epoch``. Nothing else of the run is read, its test scores least of all. Raises ``ValueError`` when no epoch
    has that number, or its score is not finite."""
    path = Path(run_dir) / RESULT_FILE
    result = json.loads(path.read_text(encoding="utf8"))
    best_epoch = result.get("best_epoch")
    kept = [epoch for epoch in result.get("epochs", []) if epoch.get("epoch") == best_epoch]
    if len(kept) != 1:
        raise ValueError(f"{path}: no single epoch numbered best_epoch {best_epoch!r} in its epochs")
    score = float(kept[0]["val"]["macro_f1"])
    if not math.isfinite(score):
        raise ValueError(f"{path}: the val macro-F1 of epoch {best_epoch} is not finite ({score})")
    return score


def _grid_runs(runs_dir: Path, arm: str, grid: Sequence[float], seed: int, variant: str, config_dir: Path,
               overrides: Mapping[str, object]) -> tuple[list[dict], list[str]]:
    """``att_lambda``, ``run_id`` and ``val_macro_f1`` of the run of each lambda of ``grid`` (``_arm_config`` of
    ``variant`` with ``SELECTION_CLASSES`` classes and ``seed``) that ``runs_dir`` holds, in grid order, and the run
    ids of those it lacks (no ``result.json``), in grid order. Raises ``ValueError`` naming the directory and the
    differences when one holds another configuration (``config_differences``: a field missing from an older
    ``result.json`` takes its default)."""
    if not grid:
        raise ValueError("the lambda grid is empty")
    runs, missing = [], []
    for att_lambda in grid:
        cfg = _arm_config(arm, att_lambda, SELECTION_CLASSES, seed, variant=variant, config_dir=config_dir,
                          **overrides)
        run_dir = Path(runs_dir) / cfg.run_id
        try:
            result = json.loads((run_dir / RESULT_FILE).read_text(encoding="utf8"))
        except (OSError, ValueError):
            missing.append(cfg.run_id)
            continue
        differences = config_differences(result.get("config") if isinstance(result, dict) else None, cfg)
        if differences:
            raise ValueError(f"{run_dir} holds another run than {cfg.run_id} ({'; '.join(differences)})")
        runs.append({"att_lambda": float(att_lambda), "run_id": cfg.run_id, "val_macro_f1": val_macro_f1(run_dir)})
    return runs, missing


def _chosen(runs: Sequence[dict]) -> float:
    """The lambda of the highest val macro-F1 among ``runs`` (``_grid_runs``); a tie goes to ``MAIN_LAMBDA``, then to
    the larger lambda."""
    best = max(runs, key=lambda run: (run["val_macro_f1"], run["att_lambda"] == MAIN_LAMBDA, run["att_lambda"]))
    return best["att_lambda"]


def select_lambda(runs_dir: Path, arm: str, grid: Sequence[float] = GRID, seed: int = SELECTION_SEED, *,
                  variant: str = VARIANT, config_dir: Path = CONFIG_DIR, **overrides) -> float:
    """lambda* of ``arm`` of ``variant``: the lambda of ``grid`` whose run (``_arm_config`` with 3 classes and
    ``seed``, then ``overrides``) in ``runs_dir`` has the highest val macro-F1 (``val_macro_f1``); a tie goes to
    lambda 100, then to the larger lambda. Raises ``GridIncomplete`` when runs of the grid are missing, and
    ``ValueError`` when one holds another configuration."""
    runs, missing = _grid_runs(runs_dir, arm, grid, seed, variant, config_dir, overrides)
    if missing:
        raise GridIncomplete(variant, missing, runs_dir)
    return _chosen(runs)


def conditional_configs(runs_dir: Path, seeds: Sequence[int] = (42, 43, 44), *, variant: str = VARIANT,
                        record: bool = True, config_dir: Path = CONFIG_DIR, **overrides) -> list[TrainConfig]:
    """The conditional block of ``variant``: for each arm of ``LAMBDA_ARMS`` whose lambda* (``select_lambda`` over
    ``GRID``, seed ``SELECTION_SEED``) is not ``MAIN_LAMBDA``, lambda* with 3 then 2 classes and every seed of
    ``seeds``, arm by arm; empty when both arms keep lambda 100. ``overrides`` (a smoke matrix's ``epochs`` and
    ``limit``) apply to the runs of the grid read and to the configurations planned.

    With ``record``, writes ``runs_dir/SELECTION_FILES[variant]`` (LF line ends), once both choices are made:
    ``variant``, ``criterion``, ``num_classes`` and ``seed`` of the runs read, ``lambda_grid``, per arm its
    ``selected_lambda`` and its ``grid`` (``att_lambda``, ``run_id`` and ``val_macro_f1`` of each run), and the
    ``seeds`` and ``conditional_runs`` planned. Raises ``GridIncomplete`` naming every run that the grids of both arms
    lack, ``ValueError`` as ``select_lambda`` does otherwise, and then writes nothing.
    """
    arms: dict[str, dict] = {}
    configs: list[TrainConfig] = []
    missing: list[str] = []
    for arm in LAMBDA_ARMS:
        runs, lacking = _grid_runs(runs_dir, arm, GRID, SELECTION_SEED, variant, config_dir, overrides)
        missing += lacking
        if lacking:
            continue
        arms[arm] = {"selected_lambda": _chosen(runs), "grid": runs}
        if arms[arm]["selected_lambda"] != MAIN_LAMBDA:
            configs += [_arm_config(arm, arms[arm]["selected_lambda"], num_classes, seed, variant=variant,
                                    config_dir=config_dir, **overrides) for num_classes in (3, 2) for seed in seeds]
    if missing:
        raise GridIncomplete(variant, missing, runs_dir)
    if record:
        chosen = {"variant": variant, "criterion": CRITERION, "num_classes": SELECTION_CLASSES,
                  "seed": SELECTION_SEED, "lambda_grid": list(GRID), "arms": arms, "seeds": list(seeds),
                  "conditional_runs": [cfg.run_id for cfg in configs]}
        paths.write_atomic(Path(runs_dir) / SELECTION_FILES[variant],
                           (json.dumps(chosen, indent=2) + "\n").encode("utf8"))
    return configs
