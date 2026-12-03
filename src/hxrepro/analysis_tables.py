"""The tables of phase 2 (spec sections 3.3, 4.3, 4.4 and 12.1), which ``hx table`` writes beside Table 5:
``option2.md``, ``ablation.md`` and ``davidson.md``, each with a ``.csv`` of its numbers.

``collect`` reads every finished run under the roots, as ``report.collect`` does: a directory with a ``result.json`` (a
``test`` and a ``config``), the root itself or a directory in it; the same run id in two directories is an error. Each
run is filed under its ``Group``: the planned configuration it belongs to, apart from the seed. For the HateXplain
variants that is an arm of Option 2 (``selection.ARMS``) or the lambda-0 ablation (``UNSUPERVISED``). For the
models of Table 5's pairs, R0 and the models trained on Davidson, the arm is empty. A run whose stored configuration
is not the planned one of its group (``config_differences``) is left out and named. A run of no group is passed
over silently: a shortened run, paper mode, other class weights; ``report.collect`` names those already.

``build`` makes the three tables, ``write`` writes them. Every number comes from the files a run holds: ``result.json``,
``eraser_scores.json``, ``bias_scores.json``, ``davidson_eval.json``, and the per-post files ``test_predictions.jsonl``,
``explanations_top5.jsonl``, ``attention_normal.jsonl`` and ``test_predictions_davidson.jsonl`` (or their ``.gz``
copies, as ``results/`` archives them). Before a per-post file is used, its aggregate must give the run's own
summary (within ``TOLERANCE``): predictions against the ``test`` block of ``result.json``, explanations against
``eraser_scores.json``, Davidson predictions against ``davidson_eval.json``. Otherwise ``ValueError``.

- ``option2``, per family (``FAMILIES``):
  - the main comparison, proposed against as_run at lambda 100, with the decision of spec section 4.4: its label
    (``paired.verdict``; only ``paired.IMPROVED`` is registered, the others are descriptive) and the registered
    outcome in words (``paired.reason``);
  - the 2x2 design, with the effects of B1, B2 and their interaction (``EFFECTS``);
  - the lambda sensitivity (seed 42);
  - lambda*, recomputed from the runs of the grid in every root with ``selection``'s criterion and tie rule. A
    ``lambda_selection*.json`` record found in a root, or one level down, must agree, else ``ValueError``;
  - the conditional block, each arm at its lambda* (a secondary analysis);
  - the attention statistics (``attention_stats``);
  - the attention loss of training, with KL = ``train_loss_att`` - its floor for BiRNN's ce arms
    (``attention_stats.loss_floor``).
- ``ablation``, per family: supervision (as_run, lambda 100) against none (lambda 0), in the same configuration.
- ``davidson``: per group trained on HateXplain or on Davidson, the HateXplain-test and Davidson-test scores, the
  registered subsets (``registered_subsets``), faithfulness and OOV. The ids of the subset without RT/URL are also
  committed (``NO_RT_URL_FILE``, written by ``no_rt_url_text``), so that ``scripts/report_tables.py`` scores a run on
  it without the Davidson word cache (``subset_macro_f1``).

A group without runs reads ``NOT_RUN``, and so does a contrast with a side that has none; a number a run lacks, ``–``.
Paired intervals come from ``paired.paired_bootstrap`` (``paired.N_RESAMPLES`` resamples of the test posts, seed
``paired.SEED``). A metric that cannot be scored post by post (AUROC, IOU F1, GMB) gets Welch's interval over the seeds
instead (``report.welch_interval``).

The CSV files are in long format, one number per row, with the columns ``CSV_COLUMNS``:

- ``section``: ``main``, ``2x2``, ``lambda_sensitivity``, ``lambda_selection``, ``conditional``, ``attention``,
  ``loss`` (option2), ``ablation``, ``davidson``;
- ``variant``, ``arm``, ``att_lambda``, ``num_classes``, ``trained_on``: the group of the row. A contrast row has
  ``arm`` and ``att_lambda`` empty;
- ``subset``: ``all``, ``no_rt_url`` or ``no_near_duplicates`` (davidson only);
- ``contrast``: the comparison of a contrast row: ``proposed-as_run``, the ``EFFECTS`` keys, ``as_run-unsupervised``,
  ``conditional``;
- ``metric``. Option2's attention rows are named ``<statistic>``, ``head<h>.<statistic>``,
  ``heads_mean.<statistic>``, ``normal.<statistic>``, ``normal.head<h>.<statistic>`` and
  ``normal.heads_mean.<statistic>``; its loss rows ``epoch<e>.train_loss_att``, ``epoch<e>.floor`` and
  ``epoch<e>.kl``. Its selection rows give ``val_macro_f1`` per lambda and ``lambda_star``; a decision row has
  ``verdict``;
- ``value``: the mean over seeds (group rows), or the difference of the means (contrast rows); ``std`` (sample, ddof=1)
  and ``n``, the runs it rests on;
- ``lo``, ``hi`` and ``ci`` (``paired_bootstrap`` or ``welch``): a contrast's 95% interval;
- ``verdict``: the label of a decision (``paired.VERDICTS``); ``reason``: its registered outcome in words,
  ``paired.MET`` or ``paired.NOT_MET`` with the conditions that fail (``paired.reason``); ``note``: ``NOT_RUN`` and
  other remarks, such as why a decision row has no label.

``hx table`` keeps the tables it wrote, row by row: ``kept_tables`` reads the CSV files in its ``--out``
(``read_kept``), and ``table_losses`` names each row of them that holds something (``HELD``: a value, an interval, a
label) and that the new tables would lose something of (``lost_rows``: the row itself, its value, its interval, its
label, or runs). A row is matched by its key, every column before ``value`` (``KEY_COLUMNS``); rows that only the new
tables have always pass. ``cli`` refuses such a rebuild unless ``--force``, naming the rows (``describe_losses``), as
``scripts/error_analysis.py`` does for its ``per_class.csv``. A table holds one row per key. A kept CSV that holds a
key in more than one row is refused where it is read (``read_kept``), before any table is built, as an unreadable CSV
is; ``--force`` reads none. A new table that holds one is a fault of the code that builds it, not of a file in
``--out``: ``build`` refuses it (``check_one_row_per_key``), whatever ``--out`` holds and ``--force`` is, with a message
of its own that advises no ``--force``, and nothing is written.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Collection, Iterable, Mapping, NamedTuple, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from hxrepro import paths, report, selection
from hxrepro.config import DEFAULT_ATTENTION_LOSS, TrainConfig, config_differences, load_config
from hxrepro.data import align, davidson
from hxrepro.data.batching import LABELS
from hxrepro.evaluate import attention_stats, crossdata, eraser, paired
from hxrepro.evaluate.bias import BIAS_FILE
from hxrepro.evaluate.performance import performance
from hxrepro.train import PREDICTIONS_FILE

TABLE_NAMES = ("option2", "ablation", "davidson")  # each written as <name>.md and <name>.csv
NOT_RUN = "chưa chạy"
DASH = "–"
#: The families of Option 2: the HateXplain variants, each with its name in the tables.
FAMILIES = {"birnn_hatexplain": "BiRNN-HateXplain", "bert_hatexplain": "BERT-HateXplain"}
#: The model each family is paired with in Table 5, which differs from it in more than the supervision.
TABLE5_PAIRS = {"birnn_hatexplain": "birnn_attn", "bert_hatexplain": "bert"}
#: The models trained on Davidson (presets davidson_birnn and davidson_bert), the in-domain reference of each family.
IN_DOMAIN = ("birnn_attn", "bert")
UNSUPERVISED = "unsupervised"  # a HateXplain variant without attention supervision: the lambda-0 ablation
ABLATION = {"train_att": False, "att_lambda": 0.0}  # as scripts/run_matrix.py's ablation presets
MAIN_LAMBDA = selection.MAIN_LAMBDA
DECISION_SEEDS = 3  # spec section 4.4: 3 seeds a side
#: A per-post aggregate gives its run's summary within this.
TOLERANCE = 1e-9
#: The registered Davidson subsets (spec section 12.1): the test tweets whose word-cache tokens hold neither "rt" nor
#: "<url>", and the test tweets with a near-duplicate in train, pinned before any run.
NEAR_DUPLICATES_FILE = paths.REPO_ROOT / "docs" / "specs" / "2026-11-21-davidson-near-duplicates.json"
N_DAVIDSON_TEST, N_NO_RT_URL, N_NEAR_DUPLICATES = 2475, 1592, 27
#: The ids of the tweets of the first subset, committed (``no_rt_url_text`` writes them from the Davidson word cache,
#: and a data test checks them there), so that a run can be scored on the subset from its per-tweet Davidson file
#: without the cache (``subset_macro_f1``; ``scripts/report_tables.py``'s seed-paired intervals).
NO_RT_URL_FILE = paths.REPO_ROOT / "docs" / "specs" / "2026-11-21-davidson-no-rt-url-test-ids.json"
SUBSETS = ("all", "no_rt_url", "no_near_duplicates")

CSV_COLUMNS = ("section", "variant", "arm", "att_lambda", "num_classes", "trained_on", "subset", "contrast", "metric",
               "value", "std", "n", "lo", "hi", "ci", "verdict", "reason", "note")
#: The columns of a CSV row that name its group (``Group``: ``trained_on`` is its dataset).
GROUP_COLUMNS = ("variant", "arm", "att_lambda", "num_classes", "trained_on")
#: The columns that a CSV holds as numbers, with their types: the one source of them, which the writers type their
#: frames with (``_frame``, and ``scripts/error_analysis.py``'s for the columns of its ``per_class.csv``) and
#: ``read_kept`` reads a kept CSV back with.
NUMBER_COLUMNS = {"att_lambda": "float64", "num_classes": "Int64", "value": "float64", "std": "float64",
                  "n": "Int64", "lo": "float64", "hi": "float64"}


class Group(NamedTuple):
    """The runs of one planned configuration, apart from the seed."""

    variant: str
    arm: str  # an arm of selection.ARMS, UNSUPERVISED, or "" for a variant without arms
    att_lambda: float
    num_classes: int
    dataset: str = "hatexplain"  # the data it is trained on

    @property
    def token_mode(self) -> str:
        return "bert" if self.variant in ("bert", "bert_hatexplain", report.RELEASED) else "word"

    @property
    def label(self) -> str:
        if self.dataset == "davidson":
            return f"{self.variant}, trên Davidson (trong miền)"
        if self.variant == report.RELEASED:
            return f"{self.variant} (R0)"
        if self.arm:
            arm = "không giám sát" if self.arm == UNSUPERVISED else self.arm
            return f"{self.variant} {arm} (λ={self.att_lambda:g})"
        return self.variant


@dataclass(eq=False)
class Run:
    """A finished run: its directory, ``result.json``, configuration and group; ``memo`` keeps what was read of it."""

    path: Path
    result: dict
    cfg: TrainConfig
    group: Group
    memo: dict = field(default_factory=dict, repr=False)

    def json(self, name: str) -> dict | None:
        if name not in self.memo:
            self.memo[name] = report._read_json(self.path / name)
        return self.memo[name]


class Table(NamedTuple):
    """A table as ``write`` writes it: its Markdown text and its CSV rows (``CSV_COLUMNS``)."""

    markdown: str
    frame: pd.DataFrame


class Metric(NamedTuple):
    """A row of the comparisons: ``name`` (the CSV's metric), ``header`` (its label), the ``num_classes`` of the runs it
    is read from, and the per-post data of its paired interval (``per_post``) with the metric ``paired`` computes on
    them (``bootstrap``); without ``per_post`` its interval is Welch's over the seeds."""

    name: str
    header: str
    num_classes: int
    per_post: str | None = None
    bootstrap: str = ""


COMPARISON_METRICS = (
    Metric("acc", "Acc", 3, "predictions", "acc"),
    Metric("macro_f1", "Macro F1", 3, "predictions", "macro_f1"),
    Metric("auroc", "AUROC", 3),
    Metric("iou_f1", "IOU F1", 3),
    Metric("token_f1", "Token F1", 3, "plausibility", "token_f1"),
    Metric("auprc", "AUPRC", 3, "plausibility", "auprc"),
    Metric("comprehensiveness", "Comp.", 3, "faithfulness", "comprehensiveness"),
    Metric("sufficiency", "Suff. ↓", 3, "faithfulness", "sufficiency"),
    Metric("comprehensiveness_without_empty", "Comp. (bỏ bài rỗng)", 3, "faithfulness_without_empty",
           "comprehensiveness"),
    Metric("sufficiency_without_empty", "Suff. ↓ (bỏ bài rỗng)", 3, "faithfulness_without_empty", "sufficiency"),
    Metric("gmb_subgroup", "GMB-Sub", 2),
    Metric("gmb_bpsn", "GMB-BPSN", 2),
    Metric("gmb_bnsp", "GMB-BNSP", 2),
    Metric("davidson_macro_f1", "Macro F1 Davidson", 3, "davidson", "macro_f1"),
    Metric("davidson_macro_f1_no_rt_url", "Macro F1 Davidson (không rt/<url>)", 3, "davidson_no_rt_url", "macro_f1"),
    Metric("davidson_binary_macro_f1", "Macro F1 nhị phân Davidson", 2, "davidson", "macro_f1"),
)
METRIC = {metric.name: metric for metric in COMPARISON_METRICS}
ARM_METRICS = ("acc", "macro_f1", "auroc", "iou_f1", "token_f1", "auprc", "comprehensiveness", "sufficiency")
EFFECT_METRICS = ("macro_f1", "token_f1", "auprc", "comprehensiveness", "sufficiency")
#: The effects of the 2x2 design (spec section 4.4): name, formula, and the weight of each arm, with their CSV key.
EFFECTS = (
    ("B1 (chính)", "½(b1_only + proposed) − ½(as_run + b2_only)",
     {"b1_only": 0.5, "proposed": 0.5, "as_run": -0.5, "b2_only": -0.5}),
    ("B2 (chính)", "½(b2_only + proposed) − ½(as_run + b1_only)",
     {"b2_only": 0.5, "proposed": 0.5, "as_run": -0.5, "b1_only": -0.5}),
    ("Tương tác B1×B2", "proposed − b1_only − b2_only + as_run",
     {"proposed": 1.0, "b1_only": -1.0, "b2_only": -1.0, "as_run": 1.0}),
    ("B1 khi τ = 1", "b1_only − as_run", {"b1_only": 1.0, "as_run": -1.0}),
    ("B1 khi τ = 0,2", "proposed − b2_only", {"proposed": 1.0, "b2_only": -1.0}),
    ("B2 với loss gốc", "b2_only − as_run", {"b2_only": 1.0, "as_run": -1.0}),
    ("B2 với CE", "proposed − b1_only", {"proposed": 1.0, "b1_only": -1.0}),
)
EFFECT_KEYS = ("b1_main", "b2_main", "interaction", "b1_at_tau1", "b1_at_tau0.2", "b2_with_faithful", "b2_with_ce")
STATISTIC_HEADERS = {"entropy_attention": "H(a)", "entropy_gt": "H(g)", "kl_gt_attention": "KL(g‖a)",
                     "mass_on_rationale": "Khối lượng trên rationale", "max_gt": "max g", "entropy_uniform": "ln n",
                     "kl_uniform_attention": "KL(u‖a)"}
DAVIDSON_METRICS = ("davidson_macro_f1", "acc", "auroc", "f1_hatespeech", "f1_offensive", "f1_normal",
                    "binary_macro_f1", "binary_auroc", "comprehensiveness", "sufficiency",
                    "comprehensiveness_without_empty", "sufficiency_without_empty", "oov_rate", "n_tweets")


# --- runs ------------------------------------------------------------------------------------------

def _arm_kind(settings: Mapping[str, object]) -> tuple[str, float]:
    """The attention loss and tau that an arm of ``selection.ARMS`` trains with (every arm runs faithful mode)."""
    loss = settings["att_loss"]
    return (DEFAULT_ATTENTION_LOSS["faithful"] if loss == "auto" else str(loss)), float(settings["tau"])


ARM_OF = {_arm_kind(settings): arm for arm, settings in selection.ARMS.items()}


def group_of(cfg: TrainConfig) -> Group | None:
    """The group of a run of ``cfg``, or None for a run that no table of phase 2 reads."""
    if cfg.variant == report.RELEASED:
        return Group(cfg.variant, "", 0.0, cfg.num_classes)
    if set(cfg.nondefault_settings()) - {"att_loss", "tau", "dataset"}:
        return None  # shortened, paper mode, other class weights
    if cfg.dataset == "davidson":
        return Group(cfg.variant, "", cfg.att_lambda, cfg.num_classes, "davidson") if cfg.variant in IN_DOMAIN else None
    if cfg.variant in FAMILIES:
        if not cfg.train_att:
            return Group(cfg.variant, UNSUPERVISED, cfg.att_lambda, cfg.num_classes)
        arm = ARM_OF.get((cfg.attention_loss_kind, cfg.tau))
        return None if arm is None else Group(cfg.variant, arm, cfg.att_lambda, cfg.num_classes)
    if cfg.variant in TABLE5_PAIRS.values() and not cfg.nondefault_settings():
        return Group(cfg.variant, "", cfg.att_lambda, cfg.num_classes)
    return None


def planned_config(group: Group, seed: int) -> TrainConfig | None:
    """The configuration that the plan gives the run of ``group`` with ``seed``; None for R0, which no YAML of ours
    describes."""
    if group.variant == report.RELEASED:
        return None
    yaml = report.CONFIG_DIR / f"{group.variant}.yaml"
    if group.arm in selection.ARMS:
        return selection._arm_config(group.arm, group.att_lambda, group.num_classes, seed, variant=group.variant)
    if group.arm == UNSUPERVISED:
        return load_config(yaml, **ABLATION, num_classes=group.num_classes, seed=seed)
    extra = {"dataset": "davidson"} if group.dataset == "davidson" else {}
    return load_config(yaml, num_classes=group.num_classes, seed=seed, att_lambda=group.att_lambda, **extra)


def _roots(runs_dirs: Path | Sequence[Path]) -> list[Path]:
    return [Path(runs_dirs)] if isinstance(runs_dirs, (str, os.PathLike)) else [Path(root) for root in runs_dirs]


def collect(runs_dirs: Path | Sequence[Path]) -> dict[Group, list[Run]]:
    """The finished runs under ``runs_dirs``, one root or several, by group (module docstring), each group's runs
    ordered by seed. Prints each run left out for a configuration other than its group's. Raises ``ValueError`` naming
    both directories when two hold the same run id (a directory reached twice is one run)."""
    runs: dict[Group, list[Run]] = {}
    directory_of: dict[str, Path] = {}
    visited: set[Path] = set()
    for run_dir in report._run_dirs(_roots(runs_dirs)):
        key = run_dir.resolve()
        if key in visited:
            continue
        visited.add(key)
        result = report._read_json(run_dir / report.RESULT_FILE)
        if result is None or not isinstance(result.get("test"), dict) or not isinstance(result.get("config"), dict):
            continue
        try:
            cfg = TrainConfig(**result["config"])
        except (TypeError, ValueError):
            continue  # report.collect names it
        group = group_of(cfg)
        if group is None:
            continue
        planned = planned_config(group, cfg.seed)
        differences = [] if planned is None else config_differences(result["config"], planned)
        if differences:
            print(f"analysis tables: skipped {run_dir}: its config is not the planned one of {group.label} "
                  f"({'; '.join(differences)})")
            continue
        if cfg.run_id in directory_of:
            raise ValueError(f"two directories hold run {cfg.run_id}: {directory_of[cfg.run_id]} and {run_dir}; "
                             "keep one of them")
        directory_of[cfg.run_id] = run_dir
        runs.setdefault(group, []).append(Run(run_dir, result, cfg, group))
    for group_runs in runs.values():
        group_runs.sort(key=lambda run: run.cfg.seed)
    return runs


def registered_subsets() -> dict[str, frozenset[str]]:
    """The registered Davidson subsets of spec section 12.1, from the Davidson word cache: ``no_rt_url``, the test
    tweets whose tokens hold neither ``rt`` nor ``<url>`` (``N_NO_RT_URL`` of ``N_DAVIDSON_TEST``), and
    ``no_near_duplicates``, the test tweets but the ``N_NEAR_DUPLICATES`` of ``NEAR_DUPLICATES_FILE``. Raises
    ``FileNotFoundError`` without the cache and ``ValueError`` when a count is not the registered one."""
    test = [post for post in davidson.load_cache("word").values() if post.split == "test"]
    if len(test) != N_DAVIDSON_TEST:
        raise ValueError(f"the Davidson word cache holds {len(test)} test tweets, not the registered {N_DAVIDSON_TEST}")
    no_rt_url = frozenset(post.post_id for post in test if "rt" not in post.tokens and "<url>" not in post.tokens)
    if len(no_rt_url) != N_NO_RT_URL:
        raise ValueError(f"{len(no_rt_url)} Davidson test tweets hold neither rt nor <url>, not the registered "
                         f"{N_NO_RT_URL}")
    near = set(json.loads(NEAR_DUPLICATES_FILE.read_text(encoding="utf8"))["ids"])
    ids = {post.post_id for post in test}
    if len(near) != N_NEAR_DUPLICATES or not near <= ids:
        raise ValueError(f"{NEAR_DUPLICATES_FILE} lists {len(near)} ids ({len(near - ids)} outside Davidson's test "
                         f"split), not the registered {N_NEAR_DUPLICATES} test tweets")
    return {"no_rt_url": no_rt_url, "no_near_duplicates": frozenset(ids - near)}


def no_rt_url_text() -> str:
    """The text of ``NO_RT_URL_FILE``, from the Davidson word cache (``registered_subsets``, which checks the registered
    counts): JSON with what the subset is, its rule, its count, the ids of its tweets in the order of their row in the
    released file, and how the file was made, with LF line ends. Raises as ``registered_subsets`` does."""
    ids = sorted(registered_subsets()["no_rt_url"], key=lambda post_id: int(post_id.rpartition("_")[2]))
    record = {"what": "Davidson test tweets without retweet markers and links (spec 12.1, registered before any "
                      "phase-2 run): the subset 'no RT/URL' of the Davidson tables and of Table A2",
              "rule": "the tweet's tokens in the Davidson word cache hold neither rt nor <url>",
              "n": len(ids), "ids": ids,
              "source": "hxrepro.analysis_tables.no_rt_url_text(), from the Davidson word cache (hx data --davidson); "
                        "a data test of tests/test_analysis_tables.py checks the file against the cache"}
    return json.dumps(record, indent=2) + "\n"


def no_rt_url_ids(path: Path | None = None) -> frozenset[str]:
    """The ids that ``path`` (by default ``NO_RT_URL_FILE``) lists for the registered subset without RT/URL;
    ``ValueError`` unless they are ``N_NO_RT_URL`` ids, each once, as many as its ``n`` says."""
    path = Path(path or NO_RT_URL_FILE)
    record = json.loads(path.read_text(encoding="utf8"))
    ids = record.get("ids") if isinstance(record, dict) else None
    if not isinstance(ids, list) or len(set(ids)) != len(ids) or record.get("n") != len(ids) or \
            len(ids) != N_NO_RT_URL:
        raise ValueError(f"{path} does not list the {N_NO_RT_URL} test tweets of the registered subset without RT/URL, "
                         "each once, with their number n")
    return frozenset(ids)


# --- what the tables read of the runs --------------------------------------------------------------

class _Context:
    """The runs of a ``build``, and what is shared between them: the ERASER ground truth of each token mode, each
    configuration's ground-truth attention, the Davidson subsets, and the notes of the table being made. A part that
    cannot be made for a missing data file is None, and each table that wants it gets a note."""

    def __init__(self, roots: Sequence[Path], runs: Mapping[Group, list[Run]], workdir: Path):
        self.roots, self.runs, self.workdir = list(roots), runs, workdir
        self.notes: list[str] = []
        self._made: dict[tuple, object] = {}
        self._missing: dict[tuple, str] = {}

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def group(self, variant: str, arm: str, att_lambda: float, num_classes: int, dataset: str = "hatexplain"):
        return self.runs.get(Group(variant, arm, float(att_lambda), num_classes, dataset), [])

    def _shared(self, key: tuple, make, what: str):
        """``make()``, made once per ``key``; None, and a note in the current table, when a file it reads is missing."""
        if key not in self._made and key not in self._missing:
            try:
                self._made[key] = make()
            except FileNotFoundError as err:
                self._missing[key] = f"{what}: {err}"
        if key in self._missing:
            self.note(self._missing[key])
            return None
        return self._made[key]

    def gt_dir(self, token_mode: str) -> Path | None:
        """The ERASER ground truth of the test posts of ``token_mode``'s cache, or None without the cache."""
        def make():
            folder = self.workdir / f"ground_truth_{token_mode}"
            eraser.write_ground_truth([post for post in align.load_cache(token_mode).values() if post.split == "test"],
                                      folder)
            return folder

        return self._shared(("gt", token_mode), make, f"Không có CI ghép cặp của Token F1 và AUPRC ({token_mode})")

    def truth(self, cfg: TrainConfig) -> attention_stats.RunTruth | None:
        """The ground-truth attention of ``cfg`` (``attention_stats.run_truth``), or None without the cache."""
        return self._shared(("truth", *attention_stats.truth_key(cfg)), lambda: attention_stats.run_truth(cfg),
                            "Không có thống kê attention và sàn của loss")

    def subsets(self) -> dict[str, frozenset[str]] | None:
        """``registered_subsets``, or None without the Davidson word cache."""
        return self._shared(("subsets",), registered_subsets, "Không có các tập con Davidson đã đăng ký")


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=TOLERANCE)


def _check(run: Run, file: str, pairs: Iterable[tuple[str, float, object]]) -> None:
    """Raise ``ValueError`` unless each ``(name, per-post aggregate, recorded value)`` agrees within ``TOLERANCE``."""
    differ = [f"{name} {recorded!r} recorded, {ours!r} from the per-post file" for name, ours, recorded in pairs
              if not (isinstance(recorded, (int, float)) and _close(ours, float(recorded)))]
    if differ:
        raise ValueError(f"{run.path / file} does not give what the per-post file beside it gives "
                         f"({'; '.join(differ)}): the files of the run do not belong together; evaluate the run again")


def _per_post(ctx: _Context, run: Run, kind: str) -> dict | None:
    """The per-post data of ``kind`` of ``run`` (``Metric.per_post``), checked against its summary; None when a file it
    needs is not there."""
    key = ("per_post", kind)
    if key not in run.memo:
        run.memo[key] = _read_per_post(ctx, run, kind)
    return run.memo[key]


def _read_per_post(ctx: _Context, run: Run, kind: str) -> dict | None:
    if kind == "predictions":
        path = attention_stats.run_file(run.path, PREDICTIONS_FILE)
        if path is None:
            return None
        per_post = paired.per_post_predictions(path)
        labels = [p["label"] for p in per_post.values()]
        scores = performance(labels, np.array([p["probs"] for p in per_post.values()]), run.cfg.num_classes)
        _check(run, report.RESULT_FILE, [(name, scores[name], run.result["test"].get(name))
                                         for name in ("acc", "macro_f1", "auroc")])
        return per_post
    if kind in ("davidson", "davidson_no_rt_url"):
        subset = "all" if kind == "davidson" else "no_rt_url"
        # _davidson_metrics checks the file against davidson_eval.json, and that it covers the subset
        if _davidson_metrics(ctx, run, "all") is None or _davidson_metrics(ctx, run, subset) is None:
            return None
        ids = None if subset == "all" else ctx.subsets()[subset]
        return {line["post_id"]: {"label": int(line["label"]), "probs": line["probs"]} for line in _davidson_lines(run)
                if ids is None or line["post_id"] in ids}
    explanations = attention_stats.run_file(run.path, eraser.EXPLANATIONS_FILE)
    summary = (run.json(eraser.SCORES_FILE) or {}).get("summary")
    if explanations is None or not isinstance(summary, dict):
        return None
    if kind == "plausibility":
        gt_dir = ctx.gt_dir(run.group.token_mode)
        if gt_dir is None:
            return None
        per_post = paired.per_post_plausibility(explanations, gt_dir)
        _check(run, eraser.SCORES_FILE, [(name, paired.mean_score(per_post, name), summary.get(name))
                                         for name in ("token_f1", "auprc")])
        return per_post
    if kind == "faithfulness":
        per_post = paired.per_post_faithfulness(explanations)
        _check(run, eraser.SCORES_FILE, [(name, paired.mean_score(per_post, name), summary.get(name))
                                         for name in crossdata.FAITHFULNESS])
        return per_post
    if kind == "faithfulness_without_empty":  # the checked faithfulness, without the posts of an empty input
        checked = _per_post(ctx, run, "faithfulness")
        empty = paired.empty_post_ids(explanations)
        return {post: drops for post, drops in checked.items() if post not in empty} or None
    raise ValueError(f"unknown per-post data {kind!r}")


def _davidson_lines(run: Run) -> list[dict] | None:
    if "davidson_lines" not in run.memo:
        path = attention_stats.run_file(run.path, crossdata.CROSS_PREDICTIONS)
        run.memo["davidson_lines"] = None if path is None or run.json(crossdata.CROSS_FILE) is None \
            else paired.read_jsonl(path)
    return run.memo["davidson_lines"]


def _subset_lines(run: Run, lines: list[dict], ids: Collection[str], what: str) -> list[dict]:
    """The lines of ``lines`` (``run``'s per-tweet Davidson file) whose tweet is in ``ids``; ``ValueError`` when the file
    lacks one of them (``what`` names the subset)."""
    kept = [line for line in lines if line["post_id"] in ids]
    if len(kept) != len(ids):
        raise ValueError(f"{run.path / crossdata.CROSS_PREDICTIONS} lacks {len(ids) - len(kept)} of the {len(ids)} "
                         f"tweets of {what}")
    return kept


def _davidson_metrics(ctx: _Context, run: Run, subset: str) -> dict | None:
    """``DAVIDSON_METRICS`` of ``run`` on the Davidson test tweets of ``subset`` (``SUBSETS``), recomputed from its
    ``test_predictions_davidson.jsonl`` as ``crossdata.cross_evaluate`` computes them; on ``all`` they must give its
    ``davidson_eval.json``, which adds the OOV rate. None without the files, or without the subset."""
    key = ("davidson", subset)
    if key in run.memo:
        return run.memo[key]
    lines = _davidson_lines(run)
    run.memo[key] = metrics = None
    if lines is None:
        return None
    if subset != "all":
        subsets = ctx.subsets()
        if subsets is None:
            return None
        lines = _subset_lines(run, lines, subsets[subset], f"the registered subset {subset}")
    labels = [int(line["label"]) for line in lines]
    probs = np.array([line["probs"] for line in lines], dtype=np.float64)
    if run.cfg.num_classes == 3:
        three = performance(labels, probs, 3)
        per_class = crossdata._per_class(labels, probs)
        binary = performance(*crossdata._merged_binary(labels, probs), 2)
        metrics = {"davidson_macro_f1": three["macro_f1"], "acc": three["acc"], "auroc": three["auroc"],
                   **{f"f1_{name}": per_class[name]["f1"] for name in LABELS[3]}}
        toxic = [line for line in lines if "comprehensiveness_drop" in line]
        kept = [line for line in toxic if not line.get("empty_contrast")]
        for name in crossdata.FAITHFULNESS:
            metrics[name] = float(np.average([line[f"{name}_drop"] for line in toxic])) if toxic else None
            metrics[f"{name}_without_empty"] = (float(np.average([line[f"{name}_drop"] for line in kept]))
                                                if kept else None)
    else:
        binary = performance(labels, probs, 2)
        metrics = {"davidson_macro_f1": binary["macro_f1"], "acc": binary["acc"], "auroc": binary["auroc"]}
    metrics.update(binary_macro_f1=binary["macro_f1"], binary_auroc=binary["auroc"], n_tweets=len(lines))
    if subset == "all":
        scores = run.json(crossdata.CROSS_FILE)
        _check(run, crossdata.CROSS_FILE, _davidson_recorded(scores, metrics, run.cfg.num_classes))
        metrics["oov_rate"] = scores.get("oov_rate")
    run.memo[key] = metrics
    return metrics


def subset_macro_f1(run: Run, ids: frozenset[str]) -> float | None:
    """The three-class macro-F1 of the three-class ``run`` on the Davidson test tweets ``ids`` (a registered subset),
    from its per-tweet Davidson file as ``_davidson_metrics`` computes it on a subset (``performance``'s macro-F1 of the
    argmax predictions, without the other metrics); None without the file (or its ``davidson_eval.json``).
    ``ValueError`` when the file lacks a tweet of ``ids``, or when ``run`` is not a three-class run."""
    if run.cfg.num_classes != 3:
        raise ValueError(f"{run.path.name}: a macro-F1 over the three Davidson classes needs a three-class run, not "
                         f"{run.cfg.num_classes}-class")
    lines = _davidson_lines(run)
    if lines is None:
        return None
    kept = _subset_lines(run, lines, ids, "a registered subset")
    predicted = np.array([line["probs"] for line in kept], dtype=np.float64).argmax(axis=1)
    return float(f1_score([int(line["label"]) for line in kept], predicted, average="macro", labels=[0, 1, 2],
                          zero_division=0))


def _davidson_recorded(scores: dict, metrics: dict, num_classes: int) -> list[tuple[str, float, object]]:
    """``(name, recomputed, recorded)`` of every number ``davidson_eval.json`` (``scores``) holds of ``metrics``."""
    def get(*keys):
        value = scores
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        return value

    pairs = [("binary macro_f1", metrics["binary_macro_f1"], get("binary", "performance", "macro_f1")),
             ("binary auroc", metrics["binary_auroc"], get("binary", "performance", "auroc"))]
    if num_classes == 3:
        pairs += [(f"three_class {name}", metrics[key], get("three_class", "performance", name))
                  for name, key in (("acc", "acc"), ("macro_f1", "davidson_macro_f1"), ("auroc", "auroc"))]
        pairs += [(f"{name} f1", metrics[f"f1_{name}"], get("three_class", "per_class", name, "f1"))
                  for name in LABELS[3]]
        if metrics["comprehensiveness"] is not None:  # a run evaluated before the per-tweet drops were written has none
            pairs += [(name, metrics[name], get("faithfulness", name)) for name in crossdata.FAITHFULNESS]
            if metrics["comprehensiveness_without_empty"] is not None:
                pairs += [(f"{name} without_empty", metrics[f"{name}_without_empty"],
                           get("faithfulness", "without_empty", name)) for name in crossdata.FAITHFULNESS]
    return pairs


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _value(ctx: _Context, run: Run, name: str) -> float | None:
    """The value of the comparison metric ``name`` (``COMPARISON_METRICS``) in ``run``, None when it lacks it."""
    if name in report.TEST_CI_METRICS:
        return _number(run.result["test"].get(name))
    if name in report.ERASER_METRICS:
        summary = (run.json(eraser.SCORES_FILE) or {}).get("summary")
        return _number(summary.get(name)) if isinstance(summary, dict) else None
    if name.endswith("_without_empty"):
        per_post = _per_post(ctx, run, "faithfulness_without_empty")
        return None if per_post is None else paired.mean_score(per_post, name.removesuffix("_without_empty"))
    if name in report.GMB_KEYS:
        gmb = (run.json(BIAS_FILE) or {}).get("gmb")
        return _number(gmb.get(report.GMB_KEYS[name])) if isinstance(gmb, dict) else None
    subset, key = {"davidson_macro_f1": ("all", "davidson_macro_f1"),
                   "davidson_macro_f1_no_rt_url": ("no_rt_url", "davidson_macro_f1"),
                   "davidson_binary_macro_f1": ("all", "binary_macro_f1")}[name]
    metrics = _davidson_metrics(ctx, run, subset)
    return None if metrics is None else _number(metrics[key])


# --- cells ---------------------------------------------------------------------------------------

def _stats(values: Sequence[float]) -> tuple[float, float, int]:
    """Mean, sample std (NaN for one value) and count of ``values`` (NaN mean for none)."""
    values = [v for v in values if v is not None]
    if not values:
        return math.nan, math.nan, 0
    return float(np.mean(values)), (float(np.std(values, ddof=1)) if len(values) > 1 else math.nan), len(values)


def _cell(values: Sequence[float | None], runs: int) -> str:
    """``mean ± std`` of ``values`` over the ``runs`` of a group (``report._cell``), ``NOT_RUN`` for no run."""
    if runs == 0:
        return NOT_RUN
    mean, std, n = _stats(values)
    return report._cell(mean, std, n, runs)


def _fixed(value: float | None, digits: int = 3) -> str:
    return DASH if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def _signed(value: float | None) -> str:
    return DASH if value is None or not math.isfinite(value) else f"{value:+.3f}"


def _interval(lo: float, hi: float) -> str:
    return DASH if not (math.isfinite(lo) and math.isfinite(hi)) else f"[{lo:+.3f}, {hi:+.3f}]"


def _row(cells: Sequence[str]) -> str:
    return report._row(list(cells))


def _header(cells: Sequence[str]) -> list[str]:
    return [_row(cells), "|" + "|".join(["---"] * len(cells)) + "|"]


def _csv(section: str, **values) -> dict:
    """A CSV row of ``section`` (``CSV_COLUMNS``; a column not given is empty)."""
    values = {"section": section, **values}
    unknown = set(values) - set(CSV_COLUMNS)
    if unknown:
        raise ValueError(f"unknown CSV columns {sorted(unknown)}")
    return {column: values.get(column) for column in CSV_COLUMNS}


def _group_csv(section: str, group: Group, metric: str, values: Sequence[float | None], **extra) -> dict:
    mean, std, n = _stats(values)
    return _csv(section, variant=group.variant, arm=group.arm or None, att_lambda=group.att_lambda,
                num_classes=group.num_classes, trained_on=group.dataset, metric=metric, value=mean, std=std, n=n,
                **extra)


def _frame(rows: Sequence[dict]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=list(CSV_COLUMNS)).astype(NUMBER_COLUMNS)


# --- comparisons ---------------------------------------------------------------------------------

class Side(NamedTuple):
    """One side of a comparison: the groups of ``variant`` with ``arm`` and ``att_lambda``, and its column label."""

    variant: str
    arm: str
    att_lambda: float
    label: str


@dataclass
class _Contrast:
    metric: Metric
    runs_a: list[Run]
    runs_b: list[Run]
    values_a: list[float | None]
    values_b: list[float | None]
    diff: float = math.nan
    lo: float = math.nan
    hi: float = math.nan
    ci: str = ""


def _contrast(ctx: _Context, a: Side, b: Side, metric: Metric) -> _Contrast:
    """b - a of ``metric``: the difference of the seed means and its interval (paired, or Welch's over the seeds)."""
    runs_a = ctx.group(a.variant, a.arm, a.att_lambda, metric.num_classes)
    runs_b = ctx.group(b.variant, b.arm, b.att_lambda, metric.num_classes)
    result = _Contrast(metric, runs_a, runs_b, [_value(ctx, r, metric.name) for r in runs_a],
                       [_value(ctx, r, metric.name) for r in runs_b])
    mean_a, _, n_a = _stats(result.values_a)
    mean_b, _, n_b = _stats(result.values_b)
    if n_a and n_b:
        result.diff = mean_b - mean_a
    if metric.per_post is not None:
        data_a = [_per_post(ctx, run, metric.per_post) for run in runs_a]
        data_b = [_per_post(ctx, run, metric.per_post) for run in runs_b]
        if runs_a and runs_b and all(data is not None for data in data_a + data_b):
            interval = paired.paired_bootstrap(data_a, data_b, metric.bootstrap)
            result.lo, result.hi, result.ci = interval["lo"], interval["hi"], "paired_bootstrap"
    elif n_a >= 2 and n_b >= 2:
        lo, hi = report.welch_interval(np.array([v for v in result.values_b if v is not None]),
                                       np.array([v for v in result.values_a if v is not None]))
        if math.isfinite(lo) and math.isfinite(hi):
            result.lo, result.hi, result.ci = lo, hi, "welch"
    return result


CI_NAMES = {"paired_bootstrap": "ghép cặp", "welch": "Welch qua seed", "": DASH}


def _decision(ctx: _Context, contrasts: Mapping[str, _Contrast]) -> tuple[str, str, str]:
    """The decision of spec section 4.4 on ``contrasts`` (by metric): ``(label, reason, the text of the table)``, the
    label and reason empty when no decision can be made (the text then says why). The text gives the label, its
    registered outcome in words next to it (``paired.reason``) and the three intervals."""
    rows = [contrasts[name] for name in paired.DECISION_METRICS]
    sides = (len(rows[0].runs_a), len(rows[0].runs_b))
    if 0 in sides:
        return "", "", f"– ({NOT_RUN})"
    if sides != (DECISION_SEEDS, DECISION_SEEDS):
        return "", "", f"– (cần {DECISION_SEEDS} seed mỗi bên, có {sides[0]}/{sides[1]})"
    lacking = [row for row in rows if row.ci != "paired_bootstrap"]
    if lacking:
        return "", "", f"– ({_without_paired_intervals(ctx, lacking)})"
    intervals = {row.metric.name: {"diff": row.diff, "lo": row.lo, "hi": row.hi} for row in rows}
    label, why = paired.verdict(intervals), paired.reason(intervals)
    details = ", ".join(f"{row.metric.header} {_signed(row.diff)} {_interval(row.lo, row.hi)}" for row in rows)
    return label, why, f"**{label}**, {why} ({details})"


def _without_paired_intervals(ctx: _Context, lacking: Sequence[_Contrast]) -> str:
    """Why the decision rows ``lacking`` have no paired interval, in the words of the decision line: a run lacks the
    per-post files of a metric; or, for token F1 and AUPRC, a run has its explanation files but the cache that their
    ERASER ground truth is made from is missing, as the attention section says for its statistics."""
    runs = [*lacking[0].runs_a, *lacking[0].runs_b]
    kinds = {row.metric.per_post for row in lacking}
    # plausibility reads the files that faithfulness reads (the explanations and their ERASER scores), and the cache
    files = {"faithfulness" if kind == "plausibility" else kind for kind in kinds}
    missing_files = any(_per_post(ctx, run, kind) is None for kind in files for run in runs)
    no_cache = "plausibility" in kinds and any(_per_post(ctx, run, "faithfulness") is not None
                                               and _per_post(ctx, run, "plausibility") is None for run in runs)
    reasons = []
    if missing_files or not no_cache:  # without the cache's reason, what is missing is a per-post file
        reasons.append("thiếu tệp theo bài cho CI ghép cặp")
    if no_cache:
        reasons.append(f"không có cache `{runs[0].group.token_mode}` (`hx data`) để dựng ground truth ERASER của "
                       "Token F1 và AUPRC; tệp thiếu ở phần Ghi chú")
    return "; ".join(reasons)


def _comparison(ctx: _Context, section: str, a: Side, b: Side, contrast: str, *,
                decision: str | None = "Kết luận §4.4") -> tuple[list[str], list[dict]]:
    """The Markdown lines and CSV rows of the comparison b - a over ``COMPARISON_METRICS``, with the decision of
    spec section 4.4 under the table when ``decision`` names it. A side without runs reads ``NOT_RUN`` (its rows
    hold no number), and so does each contrast row of a metric that one side has no run of; a comparison without
    runs on either side is one row ``NOT_RUN``."""
    contrasts = {metric.name: _contrast(ctx, a, b, metric) for metric in COMPARISON_METRICS}
    if not any(c.runs_a or c.runs_b for c in contrasts.values()):
        return [f"{NOT_RUN} ({a.label}: 0 lượt, {b.label}: 0 lượt)."], [
            _csv(section, variant=b.variant, contrast=contrast, note=NOT_RUN)]
    lines = _header(["Độ đo", "Lớp", a.label, b.label, "Δ", "CI 95% của Δ", "Loại CI"])
    rows = []
    for name, c in contrasts.items():
        lines.append(_row([c.metric.header, str(c.metric.num_classes), _cell(c.values_a, len(c.runs_a)),
                           _cell(c.values_b, len(c.runs_b)), _signed(c.diff), _interval(c.lo, c.hi),
                           CI_NAMES[c.ci]]))
        for side, runs, values in ((a, c.runs_a, c.values_a), (b, c.runs_b, c.values_b)):
            group = Group(side.variant, side.arm, float(side.att_lambda), c.metric.num_classes)
            rows.append(_group_csv(section, group, name, values, note=None if runs else NOT_RUN))
        rows.append(_csv(section, variant=b.variant, num_classes=c.metric.num_classes, contrast=contrast, metric=name,
                         value=c.diff, lo=c.lo, hi=c.hi, ci=c.ci or None,
                         note=None if c.runs_a and c.runs_b else NOT_RUN))
    if decision is not None:
        verdict, why, text = _decision(ctx, contrasts)
        lines += ["", f"{decision}: {text}"]
        rows.append(_csv(section, variant=b.variant, num_classes=3, contrast=contrast, metric="verdict",
                         verdict=verdict or None, reason=why or None, note=None if verdict else text))
    return lines, rows


# --- option2 -------------------------------------------------------------------------------------

def _arm_side(family: str, arm: str, att_lambda: float = MAIN_LAMBDA, label: str | None = None) -> Side:
    return Side(family, arm, att_lambda, label or arm)


def _two_by_two(ctx: _Context, family: str) -> tuple[list[str], list[dict]]:
    """The four arms at lambda 100 (3 classes) and the effects of ``EFFECTS`` with their paired intervals."""
    lines = _header(["Arm", "att_loss", "τ", "seed", *(METRIC[m].header for m in ARM_METRICS)])
    rows: list[dict] = []
    for arm, settings in selection.ARMS.items():
        runs = ctx.group(family, arm, MAIN_LAMBDA, 3)
        loss, tau = _arm_kind(settings)
        cells = []
        for name in ARM_METRICS:
            values = [_value(ctx, run, name) for run in runs]
            cells.append(_cell(values, len(runs)) if runs else DASH)
            rows.append(_group_csv("2x2", Group(family, arm, MAIN_LAMBDA, 3), name, values,
                                   note=None if runs else NOT_RUN))
        lines.append(_row([arm, loss, f"{tau:g}", str(len(runs)) if runs else NOT_RUN, *cells]))
    lines += ["", *_header(["Tác dụng", "Công thức", *(METRIC[m].header for m in EFFECT_METRICS)])]
    for (name, formula, weights), key in zip(EFFECTS, EFFECT_KEYS):
        cells = []
        for metric_name in EFFECT_METRICS:
            metric = METRIC[metric_name]
            arm_runs = {arm: ctx.group(family, arm, MAIN_LAMBDA, 3) for arm in weights}
            if not all(arm_runs.values()):
                cells.append(NOT_RUN)
                rows.append(_csv("2x2", variant=family, num_classes=3, contrast=key, metric=metric_name, note=NOT_RUN))
                continue
            data = {arm: [_per_post(ctx, run, metric.per_post) for run in runs] for arm, runs in arm_runs.items()}
            if any(d is None for by_seed in data.values() for d in by_seed):
                cells.append(DASH)
                rows.append(_csv("2x2", variant=family, num_classes=3, contrast=key, metric=metric_name,
                                 note="thiếu tệp theo bài"))
                continue
            effect = paired.bootstrap_contrast([(weight, data[arm]) for arm, weight in weights.items()],
                                               metric.bootstrap)
            cells.append(f"{_signed(effect['diff'])} {_interval(effect['lo'], effect['hi'])}")
            rows.append(_csv("2x2", variant=family, num_classes=3, contrast=key, metric=metric_name,
                             value=effect["diff"], lo=effect["lo"], hi=effect["hi"], ci="paired_bootstrap"))
        lines.append(_row([name, formula, *cells]))
    return lines, rows


def _seed_run(ctx: _Context, family: str, arm: str, att_lambda: float) -> Run | None:
    """The seed-42 3-class run of ``arm`` with ``att_lambda`` (the lambda grid's), or None."""
    return next((run for run in ctx.group(family, arm, att_lambda, 3)
                 if run.cfg.seed == selection.SELECTION_SEED), None)


SENSITIVITY_METRICS = ("acc", "macro_f1", "auroc", "iou_f1", "token_f1", "auprc", "comprehensiveness", "sufficiency",
                       "davidson_macro_f1")


def _sensitivity(ctx: _Context, family: str) -> tuple[list[str], list[dict]]:
    lines = _header(["Arm", "λ", "Val macro F1", *(METRIC[m].header for m in SENSITIVITY_METRICS)])
    rows = []
    for arm in selection.LAMBDA_ARMS:
        for lam in selection.GRID:
            run = _seed_run(ctx, family, arm, lam)
            group = Group(family, arm, lam, 3)
            if run is None:
                lines.append(_row([arm, f"{lam:g}", NOT_RUN, *(DASH for _ in SENSITIVITY_METRICS)]))
                rows.append(_csv("lambda_sensitivity", variant=family, arm=arm, att_lambda=lam, num_classes=3,
                                 trained_on="hatexplain", note=NOT_RUN))
                continue
            values = {"val_macro_f1": selection.val_macro_f1(run.path),
                      **{name: _value(ctx, run, name) for name in SENSITIVITY_METRICS}}
            lines.append(_row([arm, f"{lam:g}", *(_fixed(values[name]) for name in values)]))
            rows += [_group_csv("lambda_sensitivity", group, name, [value]) for name, value in values.items()]
    return lines, rows


def _selection_records(ctx: _Context, family: str) -> list[tuple[Path, dict]]:
    """The records of the choice of lambda of ``family`` (``selection.SELECTION_FILES``) in the roots or one level
    down, each read; ``ValueError`` for one that is no such record."""
    records = []
    seen: set[Path] = set()
    for directory in report._run_dirs(ctx.roots):
        path = directory / selection.SELECTION_FILES[family]
        if path.is_file() and path.resolve() not in seen:
            seen.add(path.resolve())
            record = report._read_json(path)
            if record is None or record.get("variant", family) != family or not isinstance(record.get("arms"), dict):
                raise ValueError(f"{path} is no record of the choice of lambda of {family}")
            records.append((path, record))
    return records


def _lambda_choice(ctx: _Context, family: str) -> tuple[dict, list[str]]:
    """Per arm of ``selection.LAMBDA_ARMS`` the val macro-F1 of each lambda of the grid found in the roots, and lambda*
    by ``selection``'s rule (None until the grid is complete); and the run ids of the grid that are missing. Raises
    ``ValueError`` when a record found (``_selection_records``) gives another lambda*."""
    choice, missing = {}, []
    for arm in selection.LAMBDA_ARMS:
        grid = []
        for lam in selection.GRID:
            run = _seed_run(ctx, family, arm, lam)
            if run is None:
                missing.append(selection._arm_config(arm, lam, selection.SELECTION_CLASSES, selection.SELECTION_SEED,
                                                     variant=family).run_id)
            else:
                grid.append({"att_lambda": lam, "run_id": run.cfg.run_id,
                             "val_macro_f1": selection.val_macro_f1(run.path)})
        complete = len(grid) == len(selection.GRID)
        choice[arm] = {"grid": grid, "lambda_star": selection._chosen(grid) if complete else None}
    for path, record in _selection_records(ctx, family):
        for arm, chosen in choice.items():
            recorded = (record["arms"].get(arm) or {}).get("selected_lambda")
            if not isinstance(recorded, (int, float)):
                raise ValueError(f"{path} records no selected_lambda for arm {arm} of {family}")
            if chosen["lambda_star"] is not None and float(recorded) != chosen["lambda_star"]:
                scores = ", ".join(f"λ {run['att_lambda']:g}: {run['val_macro_f1']:.4f}" for run in chosen["grid"])
                raise ValueError(f"{path} records lambda* {float(recorded):g} for arm {arm} of {family}, but the runs "
                                 f"of its grid in {', '.join(map(str, ctx.roots))} give {chosen['lambda_star']:g} "
                                 f"(val macro-F1 {scores}): the record no longer describes these runs")
            chosen.setdefault("records", []).append(path)
    return choice, missing


def _display(path: Path) -> str:
    """``path`` relative to the repository when it is in it (as the tables are committed), else as it is."""
    try:
        return Path(path).resolve().relative_to(paths.REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def _selection_table(ctx: _Context, family: str, choice: dict) -> tuple[list[str], list[dict]]:
    lines = _header(["Arm", *(f"λ = {lam:g}" for lam in selection.GRID), "λ*", "Bản ghi"])
    rows = []
    for arm, chosen in choice.items():
        scores = {run["att_lambda"]: run["val_macro_f1"] for run in chosen["grid"]}
        star = chosen["lambda_star"]
        records = chosen.get("records", [])
        if records:
            what = "; ".join(("khớp" if star is not None else "chưa kiểm được: lưới chưa đủ") + f" `{_display(path)}`"
                             for path in records)
        else:
            what = "không có bản ghi"
        lines.append(_row([arm, *(_fixed(scores.get(lam)) if lam in scores else NOT_RUN for lam in selection.GRID),
                           NOT_RUN if star is None else f"{star:g}", what]))
        rows += [_csv("lambda_selection", variant=family, arm=arm, att_lambda=lam, num_classes=3,
                      trained_on="hatexplain", metric="val_macro_f1", value=scores.get(lam),
                      n=1 if lam in scores else 0, note=None if lam in scores else NOT_RUN) for lam in selection.GRID]
        rows.append(_csv("lambda_selection", variant=family, arm=arm, num_classes=3, trained_on="hatexplain",
                         metric="lambda_star", value=star, note=what if star is not None else NOT_RUN))
    return lines, rows


def _conditional(ctx: _Context, family: str, choice: dict, missing: Sequence[str]) -> tuple[list[str], list[dict]]:
    stars = {arm: chosen["lambda_star"] for arm, chosen in choice.items()}
    if None in stars.values():
        return [f"{NOT_RUN}: lưới λ chưa đủ (thiếu {', '.join(missing)})."], [
            _csv("conditional", variant=family, contrast="conditional", note=NOT_RUN)]
    if all(star == MAIN_LAMBDA for star in stars.values()):
        return [f"λ* = {MAIN_LAMBDA:g} cho cả hai arm: khối có điều kiện không có lượt nào, và so sánh ở λ* chính là "
                "so sánh chính."], [_csv("conditional", variant=family, contrast="conditional",
                                        note="lambda* = 100 for both arms")]
    a = _arm_side(family, "as_run", stars["as_run"], f"as_run (λ = {stars['as_run']:g})")
    b = _arm_side(family, "proposed", stars["proposed"], f"proposed (λ = {stars['proposed']:g})")
    lines, rows = _comparison(ctx, "conditional", a, b, "conditional", decision="Kết luận §4.4 (phân tích phụ)")
    intro = [f"Phân tích phụ: mỗi arm ở λ* của nó, {b.label} − {a.label}. Quy tắc §4.4 vẫn áp dụng ở λ = 100 (so sánh "
             "chính); dòng dưới chỉ là phân tích phụ, đăng ký trước như khối có điều kiện.", ""]
    return intro + lines, rows


def _attention_rows(ctx: _Context, group: Group) -> tuple[list[dict], int]:
    """``attention_stats`` of the runs of ``group`` that have explanations and a cache to read their ground truth,
    and the number of runs with explanations whose ground truth cannot be read for a missing cache."""
    stats, without_cache = [], 0
    for run in ctx.runs.get(group, []):
        if attention_stats.run_file(run.path, eraser.EXPLANATIONS_FILE) is None:
            continue
        truth = ctx.truth(run.cfg)
        if truth is None:
            without_cache += 1
        else:
            stats.append(attention_stats.attention_stats(run.path, truth=truth))
    return stats, without_cache


def _add_heads(out: dict, prefix: str, block: Mapping, names: Sequence[str]) -> None:
    for h, head in enumerate(block["supervised_heads"] or [], 1):
        out.update({f"{prefix}head{h}.{name}": head[name] for name in names})
    if block["supervised_heads_mean"]:
        out.update({f"{prefix}heads_mean.{name}": block["supervised_heads_mean"][name] for name in names})


def _flatten(stats: Mapping) -> dict[str, float]:
    """The numbers of an ``attention_stats`` result, by CSV metric name (module docstring)."""
    out = {name: stats[name] for name in attention_stats.STATISTICS}
    _add_heads(out, "", stats, attention_stats.HEAD_STATISTICS)
    normal = stats.get("normal")
    if normal is not None:
        out.update({f"normal.{name}": normal[name] for name in attention_stats.NORMAL_STATISTICS})
        _add_heads(out, "normal.", normal, attention_stats.NORMAL_HEAD_STATISTICS)
    return out


def _cells(found: Sequence[Mapping[str, float]], names: Sequence[str], prefix: str = "") -> list[str]:
    """``mean ± std`` of each statistic of ``names`` over the flattened results ``found``; ``–`` where none has it."""
    cells = []
    for name in names:
        values = [f[prefix + name] for f in found if prefix + name in f]
        cells.append(_cell(values, len(found)) if values else DASH)
    return cells


def _attention(ctx: _Context, family: str) -> tuple[list[str], list[dict]]:
    """The attention statistics of the four arms at lambda 100 and of the ablation (``attention_stats``): the toxic
    posts' explanation, BERT's supervised heads, and the normal posts."""
    groups = [Group(family, arm, MAIN_LAMBDA, 3) for arm in selection.ARMS] + [Group(family, UNSUPERVISED, 0.0, 3)]
    toxic = _header(["Arm", "λ", "seed", *(STATISTIC_HEADERS[name] for name in attention_stats.STATISTICS)])
    heads = _header(["Arm", "Phạm vi", *(STATISTIC_HEADERS[name] for name in attention_stats.HEAD_STATISTICS)])
    normal = _header(["Arm", "λ", "seed", "Phạm vi",
                      *(STATISTIC_HEADERS[name] for name in attention_stats.NORMAL_STATISTICS)])
    rows: list[dict] = []
    any_stats, without_cache = False, 0
    for group in groups:
        runs, (results, missing) = ctx.runs.get(group, []), _attention_rows(ctx, group)
        without_cache += missing
        found = [_flatten(stats) for stats in results]
        any_stats = any_stats or bool(found)
        lam = f"{group.att_lambda:g}"
        toxic.append(_row([group.arm, lam, str(len(found)) if runs else NOT_RUN,
                           *(_cells(found, attention_stats.STATISTICS) if found else
                             [DASH] * len(attention_stats.STATISTICS))]))
        rows += [_group_csv("attention", group, name, [f.get(name) for f in found])
                 for name in sorted({name for f in found for name in f})]
        if not runs:
            rows.append(_csv("attention", variant=family, arm=group.arm, att_lambda=group.att_lambda, num_classes=3,
                             trained_on="hatexplain", note=NOT_RUN))
        n_heads = max((len(stats["supervised_heads"] or []) for stats in results), default=0)
        for h in range(1, n_heads + 1):
            heads.append(_row([group.arm, f"head {h}", *_cells(found, attention_stats.HEAD_STATISTICS, f"head{h}.")]))
        if n_heads:
            heads.append(_row([group.arm, f"TB {n_heads} head",
                               *_cells(found, attention_stats.HEAD_STATISTICS, "heads_mean.")]))
        with_normal = [f for f in found if "normal.entropy_attention" in f]
        if with_normal:
            normal.append(_row([group.arm, lam, str(len(with_normal)), "giải thích",
                                *_cells(with_normal, attention_stats.NORMAL_STATISTICS, "normal.")]))
            if n_heads:
                normal.append(_row([group.arm, lam, str(len(with_normal)), f"TB {n_heads} head",
                                    *_cells(with_normal, attention_stats.NORMAL_STATISTICS, "normal.heads_mean.")]))
        elif found:
            normal.append(_row([group.arm, lam, NOT_RUN, "giải thích",
                                *[DASH] * len(attention_stats.NORMAL_STATISTICS)]))
    if not any_stats and without_cache:  # the runs are there: what is missing is the cache of their ground truth
        return [f"Không tính được: không có cache `{groups[0].token_mode}` (`hx data`) để dựng GT attention của "
                f"{without_cache} lượt có giải thích (`{eraser.EXPLANATIONS_FILE}`) ở λ = 100 hay λ = 0; tệp thiếu "
                "ở phần Ghi chú."], rows
    if not any_stats:
        return [f"{NOT_RUN}: không có lượt nào có giải thích (`{eraser.EXPLANATIONS_FILE}`) ở λ = 100 hay λ = 0."], rows
    lines = list(toxic)
    if len(heads) > 2:
        lines += ["", "Từng head được giám sát (hàng [CLS] ở lớp được giám sát; loss chỉ giám sát các head này) và "
                      "trung bình của chúng.", "", *heads]
    lines += ["", "#### Bài normal của test", "",
              "Từ `attention_normal.jsonl`: so với phân phối đều u trên các vị trí của bài, là GT của bài normal ở chế "
              f"độ faithful. `{NOT_RUN}` là lượt được giải thích trước khi có tệp này.", ""]
    lines += normal if len(normal) > 2 else [NOT_RUN]
    return lines, rows


LOSS_QUANTITIES = {"train_loss_att": "train_loss_att", "floor": "sàn H̄(g) (theo batch)", "kl": "KL = loss − sàn"}


def _loss(ctx: _Context, family: str) -> tuple[list[str], list[dict]]:
    """The attention loss of training per arm at lambda 100, and for BiRNN's ce arms its floor and their difference;
    a ce arm whose floor cannot be made for a missing cache keeps the floor's rows, without numbers, and a note."""
    bert = family == "bert_hatexplain"
    lines, rows, epochs = [], [], 0
    table: list[tuple[str, str, list[float | None] | None]] = []  # means None: the floor rows of a missing cache
    without_floor: list[str] = []
    no_cache = f"không có cache `{Group(family, '', 0.0, 3).token_mode}` (`hx data`) để dựng GT của lượt"
    for arm in selection.ARMS:
        group = Group(family, arm, MAIN_LAMBDA, 3)
        runs = ctx.group(family, arm, MAIN_LAMBDA, 3)
        if not runs:
            table.append((arm, "train_loss_att", []))
            rows.append(_csv("loss", variant=family, arm=arm, att_lambda=MAIN_LAMBDA, num_classes=3,
                             trained_on="hatexplain", note=NOT_RUN))
            continue
        curves = [[epoch.get("train_loss_att") for epoch in run.result.get("epochs", [])] for run in runs]
        epochs = max(epochs, *(len(curve) for curve in curves))
        quantities = {"train_loss_att": curves}
        if not bert and _arm_kind(selection.ARMS[arm])[0] == "ce":
            floors = []
            for run in runs:
                truth = ctx.truth(run.cfg)
                floors.append(None if truth is None else attention_stats.loss_floor(run.path, truth=truth))
            if all(floor is not None for floor in floors):
                quantities["floor"] = floors
                quantities["kl"] = [[None if loss is None else loss - floor for loss, floor in zip(curve, floor_curve)]
                                    for curve, floor_curve in zip(curves, floors)]
            else:  # the runs' ground truth needs the cache (ctx.truth notes the missing file)
                without_floor.append(arm)
        for quantity, per_run in quantities.items():
            means = []
            for e in range(max(len(curve) for curve in per_run)):
                values = [curve[e] for curve in per_run if e < len(curve) and curve[e] is not None]
                means.append(float(np.mean(values)) if values else None)
                rows.append(_group_csv("loss", group, f"epoch{e + 1}.{quantity}", values))
            table.append((arm, LOSS_QUANTITIES[quantity], means))
        if arm in without_floor:
            for quantity in ("floor", "kl"):
                rows += [_group_csv("loss", group, f"epoch{e + 1}.{quantity}", [], note=no_cache)
                         for e in range(max(len(curve) for curve in curves))]
                table.append((arm, LOSS_QUANTITIES[quantity], None))
    if not epochs:
        return [f"{NOT_RUN}: không có lượt nào ở λ = 100."], rows
    lines += _header(["Arm", "Đại lượng", *(f"epoch {e}" for e in range(1, epochs + 1))])
    for arm, quantity, means in table:
        if means is None:
            cells = [DASH] * epochs
        elif not means:
            cells = [NOT_RUN] * epochs
        else:
            cells = [_fixed(means[e] if e < len(means) else None, 4) for e in range(epochs)]
        lines.append(_row([arm, quantity, *cells]))
    if without_floor:
        lines += ["", f"Sàn và KL của {', '.join(without_floor)} không tính được: {no_cache}; tệp thiếu ở phần Ghi "
                      "chú."]
    return lines, rows


def _family(ctx: _Context, family: str) -> tuple[list[str], list[dict]]:
    name = FAMILIES[family]
    lines = [f"## {name} (`{family}`)", "", "### So sánh chính: proposed − as_run (λ = 100)", ""]
    main, rows = _comparison(ctx, "main", _arm_side(family, "as_run"), _arm_side(family, "proposed"),
                             "proposed-as_run")
    lines += main
    two, two_rows = _two_by_two(ctx, family)
    lines += ["", "### Thiết kế 2×2 (3 lớp, λ = 100)", "",
              "Bốn arm (mean ± std qua seed), rồi tác dụng của từng sửa: Δ và CI 95% ghép cặp. Tác dụng chính lấy "
              "trung bình qua hai mức của sửa kia; tương tác là tác dụng của B1 khi đã sửa B2 trừ tác dụng của B1 khi "
              "chưa sửa. Không tuyên bố gì ngoài những gì CI cho phép.", "", *two]
    sensitivity, sensitivity_rows = _sensitivity(ctx, family)
    lines += ["", "### Độ nhạy λ (seed 42, 3 lớp)", "",
              "Lượt seed 42 của lưới λ: val macro-F1 của epoch được giữ (cơ sở chọn λ*) và các độ đo test.", "",
              *sensitivity]
    choice, missing = _lambda_choice(ctx, family)
    selection_lines, selection_rows = _selection_table(ctx, family, choice)
    lines += ["", "### Chọn λ* trên val", "",
              f"λ* của mỗi arm là λ của lưới {{{', '.join(f'{lam:g}' for lam in selection.GRID)}}} có val macro-F1 cao "
              f"nhất trên lượt seed {selection.SELECTION_SEED}, 3 lớp; hoà thì ưu tiên λ = {MAIN_LAMBDA:g}, rồi λ lớn "
              "hơn (luật của `selection`). λ* được tính lại ở đây từ các lượt của lưới trong mọi thư mục `--runs`, "
              f"không đọc test; bản ghi `{selection.SELECTION_FILES[family]}` tìm thấy phải khớp, không thì `hx table` "
              "báo lỗi.", "", *selection_lines]
    conditional, conditional_rows = _conditional(ctx, family, choice, missing)
    lines += ["", "### Khối có điều kiện: so sánh ở λ* (phân tích phụ)", "", *conditional]
    attention, attention_rows = _attention(ctx, family)
    lines += ["", "### Thống kê attention (bài toxic của test, 3 lớp)", "",
              "Trung bình trên các bài toxic của test (nats), từ `explanations_top5.jsonl`: a là attention của giải "
              "thích (BERT: trung bình 12 head của hàng [CLS]), g là GT của chính lượt (τ trong cấu hình) trên các vị "
              "trí mô hình thấy, rationale là hợp các mask của người gán (ground truth ERASER). KL(g‖a) là phần của CE "
              "mà huấn luyện có thể bớt; max g là trọng số GT lớn nhất (spec §4.1).", "", *attention]
    loss, loss_rows = _loss(ctx, family)
    if family == "bert_hatexplain":
        note = ("Với BERT, attention được giám sát là attention sau dropout, như mã gốc, nên `train_loss_att` của arm "
                "ce xấp xỉ 0,9·CE + 16,0 (6 head) và không được đọc như CE thuần: không trừ sàn. KL(g‖a) của attention "
                "ở chế độ eval nằm ở phần thống kê attention.")
    else:
        note = ("Với arm ce (b1_only, proposed), loss của một bài là H(g) + KL(g‖a), nên KL = `train_loss_att` − sàn "
                "với sàn là H(g) trung bình (bài bị cắt ở max_length, khối lượng GT còn thấy s < 1: H(g) + s·ln s + "
                "s·KL(g/s‖a), sàn H(g) + s·ln s). Sàn tính theo batch của chính lượt: cùng seed và batch size, mỗi "
                "epoch rút sampler một lần như khi huấn luyện (torch của máy này). Arm loss gốc (as_run, b2_only) "
                "không có sàn H(g), nên không trừ.")
    lines += ["", "### Loss attention khi huấn luyện (3 lớp, λ = 100)", "",
              f"Trung bình qua seed của `train_loss_att` (trước λ) theo epoch. {note}", "", *loss]
    return lines, [*rows, *two_rows, *sensitivity_rows, *selection_rows, *conditional_rows, *attention_rows, *loss_rows]


def _count(n: int) -> str:
    """``n`` with the Vietnamese thousands separator (1.592)."""
    return f"{n:,}".replace(",", ".")


CI_TEXT = (f"`CI 95% của Δ`: `ghép cặp` là bootstrap ghép cặp theo bài test ({_count(paired.N_RESAMPLES)} lần lấy mẫu "
           f"lại, seed {paired.SEED}): cùng một mẫu bài cho mọi bên; mỗi mẫu tính độ đo cho từng seed, lấy trung bình "
           "qua seed rồi lấy hiệu. `Welch qua seed` là khoảng Welch t của hiệu hai trung bình qua seed, cho độ đo "
           "không tính được theo từng bài (AUROC, IOU F1, GMB). Suff. ↓: thấp hơn là tốt hơn.")


def _option2(ctx: _Context) -> Table:
    lines = [
        "# Option 2: sửa giám sát attention (spec §4)",
        "",
        "Các arm, cùng cấu hình của biến thể HateXplain ở chế độ `faithful`: `as_run` là mã gốc (loss gốc, τ = 1); "
        "`b1_only` chỉ sửa B1 (CE đúng, τ = 1); `b2_only` chỉ sửa B2 (loss gốc, τ = 0,2); `proposed` sửa cả hai (CE, "
        "τ = 0,2). λ = 100, trừ khối độ nhạy và khối có điều kiện. Ô `mean ± std` qua seed (std mẫu, ddof=1; `(n=k)` "
        f"khi chỉ k lượt có số này); `{NOT_RUN}` là nhóm chưa có lượt nào, `{DASH}` là số lượt không có.",
        "",
        f"Δ là hiệu hai trung bình seed. {CI_TEXT}",
        "",
        f"Quy tắc §4.4 (đăng ký trước; 3 lớp, {DECISION_SEEDS} seed mỗi bên) đọc CI ghép cặp của ba hiệu. Một hiệu "
        "*tăng* khi nó dương và CI nằm hẳn trên 0, *giảm* khi nó âm và CI nằm hẳn dưới 0; CI chạm 0 thì không tăng "
        "cũng không giảm. Macro F1 *không kém hơn* khi cận dưới CI > −0,01. "
        f"Chỉ nhãn `{paired.IMPROVED}` được đăng ký: Token F1 tăng, AUPRC tăng và Macro F1 không kém hơn, tức là "
        f"{paired.MET}. Ba nhãn còn lại chỉ để mô tả, đều {paired.NOT_MET}, và nói phần nào không đạt: "
        f"`{paired.TRADE_OFF}` khi Token F1 và AUPRC đều tăng nhưng cận dưới CI của Macro F1 ≤ −0,01 và cận trên < 0 "
        f"(Macro F1 thấp hơn có ý nghĩa); `{paired.WORSE}` khi Token F1 và AUPRC đều giảm, hoặc khi cận trên CI của "
        f"Macro F1 < −0,01 mà Token F1 và AUPRC không cùng tăng; `{paired.INCONCLUSIVE}` là mọi trường hợp còn lại, kể "
        "cả khi Token F1 và AUPRC đều tăng mà CI của Macro F1 có cận dưới ≤ −0,01 nhưng cận trên ≥ 0 (chưa chứng tỏ "
        "được Macro F1 không kém hơn, cũng chưa thấy nó thấp hơn). Dòng kết luận ghi nhãn, kết quả đăng ký ngay sau nó "
        f"({paired.MET}, hoặc {paired.NOT_MET} kèm các điều kiện không đạt) và CI của ba hiệu. Faithfulness và GMB chỉ "
        "báo cáo kèm CI.",
    ]
    rows = []
    for family in FAMILIES:
        family_lines, family_rows = _family(ctx, family)
        lines += ["", *family_lines]
        rows += family_rows
    return _finish(ctx, lines, rows)


# --- ablation ------------------------------------------------------------------------------------

def _pair_differences(family: str) -> list[str]:
    """The settings in which Table 5's pair of ``family`` differs, besides the supervision itself."""
    baseline = load_config(report.CONFIG_DIR / f"{TABLE5_PAIRS[family]}.yaml")
    unsupervised = load_config(report.CONFIG_DIR / f"{family}.yaml", **ABLATION)
    return [f"`{f.name}` {getattr(baseline, f.name)!r} so với {getattr(unsupervised, f.name)!r}"
            for f in fields(TrainConfig) if f.name not in ("variant", "device")
            and getattr(baseline, f.name) != getattr(unsupervised, f.name)]


def _ablation(ctx: _Context) -> Table:
    lines = [
        "# Ablation λ = 0: tác dụng của giám sát attention",
        "",
        "Giám sát (`as_run`, λ = 100) so với không giám sát (λ = 0, `train_att` tắt), cùng mọi cấu hình khác của biến "
        "thể HateXplain. Δ = giám sát − không giám sát. " + CI_TEXT,
        "",
        "Bảng này không có kết luận §4.4: quy tắc đăng ký trước chỉ so proposed với as_run (bảng option2), và ở đó "
        f"chỉ nhãn `{paired.IMPROVED}` được đăng ký, các nhãn khác chỉ để mô tả. Ở đây chỉ đọc Δ và CI của nó.",
    ]
    rows = []
    for family, name in FAMILIES.items():
        pair = TABLE5_PAIRS[family]
        comparison, comparison_rows = _comparison(
            ctx, "ablation", _arm_side(family, UNSUPERVISED, 0.0, "không giám sát (λ = 0)"),
            _arm_side(family, "as_run", MAIN_LAMBDA, "as_run (λ = 100)"), "as_run-unsupervised", decision=None)
        lines += ["", f"## {name} (`{family}`)", "", *comparison, "",
                  f"Cặp của Bảng 5 (`{pair}` so với `{family}`) khác nhau ở nhiều chỗ ngoài giám sát: "
                  + "; ".join(_pair_differences(family)) + ". Vì vậy chỉ ablation này tách được tác dụng của giám sát."]
        rows += comparison_rows
    return _finish(ctx, lines, rows)


# --- davidson ------------------------------------------------------------------------------------

def _davidson_groups(ctx: _Context) -> list[Group]:
    """The groups of the Davidson table, in its order: per family the model of Table 5's pair, the HateXplain variant
    of each arm, the ablation and the lambda sensitivity (R0 and R2's lambda 0.001 with BERT), then the in-domain
    models; any other group with runs (the conditional blocks) at the end."""
    planned: list[Group] = []
    for family, pair in TABLE5_PAIRS.items():
        if family == "bert_hatexplain":
            planned.append(Group(report.RELEASED, "", 0.0, 3))
        planned += [Group(pair, "", 0.0, nc) for nc in (3, 2)]
        planned += [Group(family, arm, MAIN_LAMBDA, nc) for arm in ("as_run", "proposed") for nc in (3, 2)]
        if family == "bert_hatexplain":
            planned += [Group(family, "as_run", 0.001, nc) for nc in (3, 2)]
        planned += [Group(family, arm, MAIN_LAMBDA, 3) for arm in ("b1_only", "b2_only")]
        planned += [Group(family, UNSUPERVISED, 0.0, nc) for nc in (3, 2)]
        planned += [Group(family, arm, lam, 3) for lam in selection.GRID if lam != MAIN_LAMBDA
                    for arm in selection.LAMBDA_ARMS]
    planned += [Group(model, "", 0.0, 3, "davidson") for model in IN_DOMAIN]
    return planned + sorted(group for group in ctx.runs if group not in planned)


def _in_domain(group: Group) -> Group:
    return Group("bert" if group.token_mode == "bert" else "birnn_attn", "", 0.0, 3, "davidson")


SUBSET_LABELS = {"all": "tất cả", "no_rt_url": "không rt/<url> ({n})",
                 "no_near_duplicates": "không gần trùng train ({n})"}
PERFORMANCE_COLUMNS = (("Macro F1 Davidson-test", "davidson_macro_f1"), ("Δ", "delta"),
                       ("Δ tới trong miền", "gap_in_domain"), ("F1 hatespeech", "f1_hatespeech"),
                       ("F1 offensive", "f1_offensive"), ("F1 normal", "f1_normal"),
                       ("Macro F1 nhị phân", "binary_macro_f1"), ("AUROC nhị phân", "binary_auroc"))
FAITHFULNESS_COLUMNS = (("Comp.", "comprehensiveness"), ("Suff. ↓", "sufficiency"),
                        ("Comp. (bỏ rỗng)", "comprehensiveness_without_empty"),
                        ("Suff. ↓ (bỏ rỗng)", "sufficiency_without_empty"), ("OOV", "oov_rate"))


def _subsets_of(group: Group, sizes: Mapping[str, int]) -> list[str]:
    """The subsets of the Davidson table's rows of ``group``: every tweet, those without rt/<url>, and for a model
    trained on Davidson those without a near-duplicate in train (when the subsets could be read)."""
    return [subset for subset in SUBSETS if subset == "all" or (
        subset in sizes and (subset == "no_rt_url" or group.dataset == "davidson"))]


def _davidson_cell(values: Sequence[float | None], evaluated: int, signed: bool = False) -> str:
    """A Davidson cell over the ``evaluated`` runs of a row (those with a cross-dataset evaluation): ``NOT_RUN`` when
    none has one, the signed mean of a difference, else ``mean ± std``."""
    if not evaluated:
        return NOT_RUN
    found = [value for value in values if value is not None]
    if not found:
        return DASH
    return _signed(float(np.mean(found))) if signed else _cell(found, evaluated)


def _davidson_values(ctx: _Context, groups: Sequence[Group], sizes: Mapping[str, int]) -> dict:
    """Per group and subset, per metric the value of each run of the group (None where it has none): the Davidson
    metrics of ``_davidson_metrics``, the HateXplain-test macro-F1, its difference to Davidson's (``delta``) and the
    difference of Davidson's to that of the in-domain model of the family (``gap_in_domain``)."""
    values: dict[tuple[Group, str], dict[str, list[float | None]]] = {}
    for group in groups:
        runs = ctx.runs.get(group, [])
        for subset in _subsets_of(group, sizes):
            metrics = [_davidson_metrics(ctx, run, subset) for run in runs]
            row = {name: [None if m is None else _number(m.get(name)) for m in metrics] for name in DAVIDSON_METRICS}
            row["hatexplain_macro_f1"] = [None if group.dataset == "davidson" else _number(run.result["test"].get(
                "macro_f1")) for run in runs]
            row["delta"] = [None if h is None or d is None else d - h
                            for h, d in zip(row["hatexplain_macro_f1"], row["davidson_macro_f1"])]
            values[group, subset] = row
    for (group, subset), row in values.items():
        key = "davidson_macro_f1" if group.num_classes == 3 else "binary_macro_f1"  # a 2-class model: the binary task
        reference = values.get((_in_domain(group), subset)) if group.dataset == "hatexplain" else None
        domain = _stats(reference[key])[0] if reference is not None else math.nan
        row["gap_in_domain"] = [None if v is None or not math.isfinite(domain) else v - domain for v in row[key]]
    return values


def _davidson(ctx: _Context) -> Table:
    groups = _davidson_groups(ctx)
    evaluated_runs = any(_davidson_lines(run) is not None for runs in ctx.runs.values() for run in runs)
    subsets = ctx.subsets() if evaluated_runs else None
    sizes = {name: len(ids) for name, ids in (subsets or {}).items()}
    values = _davidson_values(ctx, groups, sizes)
    first = _header(["Nhóm", "Lớp", "Tập con", "n", "Macro F1 HateXplain-test", *(h for h, _ in PERFORMANCE_COLUMNS)])
    second = _header(["Nhóm", "Lớp", "Tập con", "n", *(h for h, _ in FAITHFULNESS_COLUMNS)])
    rows = []
    for group in groups:
        runs = ctx.runs.get(group, [])
        if not runs:
            first.append(_row([group.label, str(group.num_classes), SUBSET_LABELS["all"], NOT_RUN,
                               *[DASH] * (1 + len(PERFORMANCE_COLUMNS))]))
            second.append(_row([group.label, str(group.num_classes), SUBSET_LABELS["all"], NOT_RUN,
                                *[DASH] * len(FAITHFULNESS_COLUMNS)]))
            rows.append(_csv("davidson", variant=group.variant, arm=group.arm or None, att_lambda=group.att_lambda,
                             num_classes=group.num_classes, trained_on=group.dataset, subset="all", note=NOT_RUN))
            continue
        for subset in _subsets_of(group, sizes):
            row = values[group, subset]
            evaluated = sum(v is not None for v in row["n_tweets"])
            label = SUBSET_LABELS[subset].format(n=_count(sizes[subset]) if subset in sizes else "")
            hatexplain = (_cell(row["hatexplain_macro_f1"], len(runs))
                          if subset == "all" and group.dataset == "hatexplain" else DASH)
            first.append(_row([group.label, str(group.num_classes), label, str(len(runs)), hatexplain,
                               *(_davidson_cell(row[name], evaluated, name in ("delta", "gap_in_domain"))
                                 for _, name in PERFORMANCE_COLUMNS)]))
            second.append(_row([group.label, str(group.num_classes), label, str(len(runs)),
                                *(_davidson_cell(row[name], evaluated) for _, name in FAITHFULNESS_COLUMNS)]))
            rows += [_group_csv("davidson", group, name, row[name], subset=subset)
                     for name in ("hatexplain_macro_f1", "delta", "gap_in_domain", *DAVIDSON_METRICS)
                     if any(v is not None for v in row[name])]
    n_no_rt_url = sizes.get("no_rt_url", N_NO_RT_URL)
    lines = [
        "# Davidson et al. (2017): HateXplain-test và Davidson-test",
        "",
        "Mỗi nhóm (cấu hình đã đăng ký, mọi seed của nó): macro-F1 trên test HateXplain (`result.json`) và trên test "
        "Davidson (`davidson_eval.json`, tính lại từ `test_predictions_davidson.jsonl`), mean ± std qua seed. Mô hình "
        "2 lớp được chấm nhị phân; cột nhị phân của mô hình 3 lớp gộp p_toxic = p_hatespeech + p_offensive. Δ = "
        "macro-F1 Davidson − macro-F1 HateXplain; Δ tới trong miền = macro-F1 Davidson − macro-F1 Davidson của mốc "
        "trong miền cùng họ (BiRNN: `birnn_attn` trên Davidson; BERT, kể cả R0: `bert` trên Davidson), cùng tập con; "
        "mô hình 2 lớp so cột nhị phân. Mốc trong miền không được chấm trên HateXplain (spec §2: không đánh giá "
        "ngược).",
        "",
        "**not directly equivalent**: hai dataset khác nhau về định nghĩa nhãn, nền tảng, thời gian và cách lấy mẫu "
        "(Davidson: 77% offensive). Davidson giữ dấu RT và URL (28,9% tweet có `rt`, 11,9% có `<url>`), còn HateXplain "
        "gần như không có vì khi lấy mẫu đã loại repost và bài có link. Dòng `không rt/<url>` tính lại mọi độ đo trên "
        f"{_count(n_no_rt_url)} tweet test không chứa hai token này (đăng ký trước, spec §12.1). OOV không thấy được "
        "dịch chuyển này, vì cả hai token đều có vector GloVe. Với mốc trong miền, dòng `không gần trùng train` bỏ "
        f"{N_NEAR_DUPLICATES} tweet test gần trùng train (`docs/specs/2026-11-21-davidson-near-duplicates.json`). "
        "Comp./Suff. tính trực tiếp theo công thức ERASER trên các tweet có nhãn khác normal; `bỏ rỗng` bỏ các tweet "
        "có đầu vào đối chứng rỗng.",
        "",
        "## Hiệu năng",
        "",
        *first,
        "",
        "## Faithfulness và OOV",
        "",
        *second,
    ]
    return _finish(ctx, lines, rows)


# --- build and write -----------------------------------------------------------------------------

def _finish(ctx: _Context, lines: list[str], rows: list[dict]) -> Table:
    if ctx.notes:
        lines += ["", "## Ghi chú", "", *(f"- {note}" for note in ctx.notes)]
    return Table("\n".join(lines) + "\n", _frame(rows))


def build(runs_dirs: Path | Sequence[Path]) -> dict[str, Table]:
    """The tables of ``TABLE_NAMES`` from the runs under ``runs_dirs`` (``collect``), by name. Raises ``ValueError``
    when two directories hold one run, when a run's per-post files do not give its summaries, when the two sides of a
    paired comparison hold other posts, when a record of the choice of lambda contradicts the runs of its grid, or
    when a table it makes holds a key in more than one row (``check_one_row_per_key``: a fault of this code)."""
    roots = _roots(runs_dirs)
    runs = collect(roots)
    with tempfile.TemporaryDirectory() as tmp:
        ctx = _Context(roots, runs, Path(tmp))
        tables = {"option2": _option2(ctx)}
        ctx.notes = []
        tables["ablation"] = _ablation(ctx)
        ctx.notes = []
        tables["davidson"] = _davidson(ctx)
    for name, table in tables.items():
        check_one_row_per_key(table.frame, CSV_COLUMNS, f"{name}.csv", "hxrepro.analysis_tables")
    return tables


def write(tables: Mapping[str, Table], out_dir: Path) -> tuple[Path, ...]:
    """Write each table of ``tables`` as ``<name>.md`` and ``<name>.csv`` into ``out_dir``, atomically and with LF line
    ends; returns the paths, in ``TABLE_NAMES`` order."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in TABLE_NAMES:
        md, csv = out_dir / f"{name}.md", out_dir / f"{name}.csv"
        paths.write_atomic(md, tables[name].markdown.encode("utf8"))
        frame = tables[name].frame
        paths.write_atomic_with(csv, lambda tmp, frame=frame: frame.to_csv(tmp, index=False, lineterminator="\n"))
        written += [md, csv]
    return tuple(written)


# --- the tables that hx table keeps --------------------------------------------------------------

#: The key of a row of a phase-2 CSV, the tables of ``hx table``: every column before ``value``. ``lost_rows`` derives
#: the key of any CSV the same way, from its ``columns`` argument (``per_class.csv``'s holds ``test_set`` and ``part``).
KEY_COLUMNS = CSV_COLUMNS[: CSV_COLUMNS.index("value")]
#: What a row can hold that a rebuild must not lose unasked: its number, the two ends of its interval, its label. A
#: row that holds none of them (a group or a comparison ``NOT_RUN``) has nothing to keep.
HELD = ("value", "lo", "hi", "verdict")
#: How many of the rows that would lose something a refusal names (``describe_losses``).
SHOWN_LOSSES = 10


class LostRow(NamedTuple):
    """A row of a table kept in ``--out`` that a rebuild would lose something of (``lost_rows``): its key, column by
    column (``None`` for an empty cell), and what it would lose, in words."""

    key: dict[str, object]
    lost: tuple[str, ...]


def read_kept(path: Path, columns: Sequence[str], writer: str) -> pd.DataFrame | None:
    """The table at ``path`` as ``writer`` wrote it with ``columns`` (``CSV_COLUMNS``, or those of
    ``scripts/error_analysis.py``'s ``per_class.csv``), each column of the type it was written from; None without the
    file (a first build). Raises ``ValueError`` naming the file when it is there but cannot be read so (empty,
    malformed, without one of ``columns``, or a number column that holds something else), or when it holds a key in
    more than one row (``_by_key``: a CSV edited by hand, say), so that its writer refuses it before building
    anything."""
    path = Path(path)
    if not path.is_file():
        return None
    types = {column: NUMBER_COLUMNS.get(column, str) for column in columns}
    try:
        frame = pd.read_csv(path, usecols=list(columns), dtype=types, keep_default_na=False, na_values=[""])
    except (ValueError, TypeError) as err:  # pandas' EmptyDataError and ParserError are ValueErrors too
        raise ValueError(f"{path} cannot be read as the {path.name} that {writer} writes "
                         f"({type(err).__name__}: {err})") from err
    _keyed(frame, columns, str(path))  # one row per key, as its writer wrote it
    return frame


def _compared(column: str, value: object) -> object:
    """A cell as the guard compares it: None when it is empty, a number column's number (``NUMBER_COLUMNS``), else its
    text."""
    if pd.isna(value):
        return None
    if column in NUMBER_COLUMNS:
        return int(value) if NUMBER_COLUMNS[column] == "Int64" else float(value)
    return str(value)


def _compared_rows(frame: pd.DataFrame, columns: Sequence[str]) -> list[dict[str, object]]:
    return [{column: _compared(column, row[column]) for column in columns} for row in frame.to_dict("records")]


def _held(row: Mapping[str, object]) -> list[str]:
    """What ``row`` holds that a rebuild must keep (``HELD``), in words."""
    held = ["value"] if row.get("value") is not None else []
    if row.get("lo") is not None or row.get("hi") is not None:
        held.append("CI")
    if row.get("verdict") is not None:
        held.append(f"verdict {row['verdict']}")
    return held


def _lost(old: Mapping[str, object], new: Mapping[str, object] | None) -> list[str]:
    """What the row ``new`` of a rebuild loses of the row ``old`` of the table kept (None: the rebuild has no row of its
    key), in words."""
    if new is None:
        held = _held(old) + ([f"n {old['n']}"] if old.get("n") else [])
        return [f"missing ({', '.join(held)})"]
    lost = []
    if old.get("value") is not None and new.get("value") is None:
        lost.append("value")
    if any(old.get(end) is not None and new.get(end) is None for end in ("lo", "hi")):
        lost.append("CI")
    if old.get("verdict") is not None and new.get("verdict") is None:
        lost.append(f"verdict {old['verdict']} → {new.get('note') or DASH}")
    if old.get("n") is not None and (new.get("n") or 0) < old["n"]:
        lost.append(f"n {old['n']} → {new.get('n') or 0}")
    return lost


def _by_key(rows: Sequence[dict[str, object]], key_columns: Sequence[str],
            table: str) -> dict[tuple, dict[str, object]]:
    """``rows`` (``_compared_rows``) by their key, the cells of ``key_columns``, in their order. Raises ``ValueError``
    when a key has more than one row, naming the table (``table``), the number of such keys and the first of them in
    the table's order (``row_name``): one of its rows would be compared and the others left unseen."""
    keys = [tuple(row[column] for column in key_columns) for row in rows]
    counts = Counter(keys)
    twice = [key for key in dict.fromkeys(keys) if counts[key] > 1]
    if twice:
        raise ValueError(f"{table} holds {len(twice)} key{'' if len(twice) == 1 else 's'} in more than one row, "
                         f"where a table has one row per key; the first: {row_name(dict(zip(key_columns, twice[0])))}")
    return dict(zip(keys, rows))


def _key_columns(columns: Sequence[str]) -> list[str]:
    """The key of a row of a table of ``columns``: every column before ``value``."""
    return list(columns[: list(columns).index("value")])


def _keyed(frame: pd.DataFrame, columns: Sequence[str], table: str) -> dict[tuple, dict[str, object]]:
    """The rows of ``frame``, a table of ``columns`` (``_compared_rows``), by their key (``_by_key``, which raises
    ``ValueError`` naming the table ``table`` when a key has more than one row)."""
    return _by_key(_compared_rows(frame, columns), _key_columns(columns), table)


def check_one_row_per_key(frame: pd.DataFrame, columns: Sequence[str], name: str, writer: str) -> None:
    """Refuse a new table that holds a key in more than one row: ``frame``, the table ``name`` (a CSV file name, such
    as ``option2.csv``) of ``columns`` that the code of ``writer`` has just built. Raises ``ValueError`` naming it as
    the new one, the number of such keys and the first of them (``_by_key``), and saying that nothing is written: such
    a table is a fault of the code that builds it, not of a file in ``--out``, so its writer checks every table it
    builds, before writing any, whatever ``--out`` holds and ``--force`` is."""
    try:
        _keyed(frame, columns, f"the new {name}")
    except ValueError as err:
        raise ValueError(f"{err}; nothing written. This is a fault of the code that builds {name} ({writer}), not of "
                         "a file in --out") from err


def lost_rows(kept: pd.DataFrame, built: pd.DataFrame, columns: Sequence[str], *,
              path: Path | None = None) -> list[LostRow]:
    """The rows of ``kept`` (a table of ``columns`` kept in ``--out``, as ``read_kept`` reads it from ``path``) that
    hold something (``HELD``) and that ``built`` (the new table of the same columns, as a build makes it) would lose
    something of, in ``kept``'s order. A row is matched by its key, every column of ``columns`` before ``value``. It
    loses something when the new table has no row of its key (``missing``), or one without its value, its interval
    (``CI``) or its label (``verdict``, with the note of the new row), or one that rests on fewer runs
    (``n old → new``). A row that only ``built`` has (new runs, a group run since) is never a loss, nor is another
    number in the same cell.

    A table holds one row per key, as ``read_kept`` reads it and a build makes it (``check_one_row_per_key``), which
    refuse any other first: raises ``ValueError`` when ``kept`` or ``built`` holds a key in more than one row (one row
    would be compared and the others left unseen), naming the table (``kept`` by ``path``, ``built`` as the new one),
    the number of such keys and the first of them (``row_name``)."""
    key_columns = _key_columns(columns)
    old = _keyed(kept, columns, "the table kept" if path is None else str(path))
    new = _keyed(built, columns, "the new table" if path is None else f"the new {Path(path).name}")
    lost = []
    for key, row in old.items():
        if any(row.get(column) is not None for column in HELD):
            what = _lost(row, new.get(key))
            if what:
                lost.append(LostRow(dict(zip(key_columns, key)), tuple(what)))
    return lost


def row_name(key: Mapping[str, object]) -> str:
    """A row named readably by its key (``LostRow.key``): its section in brackets, then its group (``Group.label``,
    or the variant and arm of a row with no lambda of its own, as a contrast row) with its number of classes, the
    other cells of its key (``subset``, ``test_set``, ``part``, ``contrast``) and its metric."""
    parts = []
    if key.get("variant") is not None:
        if key.get("att_lambda") is not None and key.get("trained_on") is not None:
            parts.append(Group(str(key["variant"]), str(key.get("arm") or ""), float(key["att_lambda"]),
                               int(key.get("num_classes") or 0), str(key["trained_on"])).label)
        else:
            parts.append(" ".join(str(key[column]) for column in ("variant", "arm") if key.get(column) is not None))
    if key.get("num_classes") is not None:
        parts.append(f"{key['num_classes']} classes")
    parts += [f"{column} {value}" for column, value in key.items()
              if column not in ("section", *GROUP_COLUMNS, "metric") and value is not None]
    if key.get("metric") is not None:
        parts.append(str(key["metric"]))
    return (f"[{key['section']}] " if key.get("section") is not None else "") + ", ".join(parts)


def describe_losses(losses: Mapping[str, Sequence[LostRow]], shown: int = SHOWN_LOSSES) -> str:
    """What a rebuild would lose of the tables kept (``losses``: the ``lost_rows`` of each, by file name), as a refusal
    gives it: how many rows would lose something (per file when there are several), then the first ``shown`` in file
    and row order, each named by its key (``row_name``) with what it would lose. When rows of the registered Davidson
    subsets would lose something while the Davidson word cache that counts their tweets (``registered_subsets``) is
    missing, it ends with that cache and the command that builds it (``davidson.build_command``)."""
    rows = [(name, row) for name, lost in losses.items() for row in lost]
    text = f"{len(rows)} row{'' if len(rows) == 1 else 's'} would lose something"
    if len(losses) > 1:
        text += " (" + ", ".join(f"{name} {len(lost)}" for name, lost in losses.items()) + ")"
    text += f"; the first {shown}: " if len(rows) > shown else ": "
    text += "; ".join(f"{name} {row_name(row.key)}: {', '.join(row.lost)}" for name, row in rows[:shown])
    cache = davidson.cache_path("word")
    if any(row.key.get("subset") in SUBSETS[1:] for _, row in rows) and not cache.is_file():
        text += (f"; the rows of the registered Davidson subsets need the Davidson word cache {cache}, which is "
                 f"missing: {davidson.build_command()}")
    return text


def kept_tables(out_dir: Path) -> dict[str, pd.DataFrame]:
    """The phase-2 tables that ``out_dir`` holds (``<name>.csv`` of ``TABLE_NAMES``, ``read_kept``), by name; a table
    without its CSV is left out, so that a first build keeps nothing. Raises ``ValueError`` naming the file of a CSV
    that cannot be read, or that holds a key in more than one row."""
    kept = {}
    for name in TABLE_NAMES:
        frame = read_kept(Path(out_dir) / f"{name}.csv", CSV_COLUMNS, "hx table")
        if frame is not None:
            kept[name] = frame
    return kept


def table_losses(kept: Mapping[str, pd.DataFrame], tables: Mapping[str, Table],
                 out_dir: Path) -> dict[str, list[LostRow]]:
    """What ``tables`` (``build``) would lose of the tables ``kept`` (``kept_tables(out_dir)``): the ``lost_rows`` of
    each, by CSV file name (``option2.csv``), only those of the tables that would lose something. Raises
    ``ValueError`` when a kept table, or its new one, holds a key in more than one row (``lost_rows``, which names the
    file in ``out_dir``); ``read_kept`` and ``build`` refuse such tables first."""
    losses = {}
    for name, frame in kept.items():
        lost = lost_rows(frame, tables[name].frame, CSV_COLUMNS, path=Path(out_dir) / f"{name}.csv")
        if lost:
            losses[f"{name}.csv"] = lost
    return losses
