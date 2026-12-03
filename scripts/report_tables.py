"""The tables and numbers of the IEEE report (plan Task 15), written from the committed results.

``build(results_dir, figures_dir)`` returns every file of ``report/generated/`` but ``examples.tex`` (which
``scripts/make_examples.py`` writes), as {file name: LaTeX text}; ``write(files, out_dir)`` writes them, each
atomically with LF line ends. ``build`` reads everything before ``write`` writes anything, so a refusal writes nothing.

Sources, read as their writers write them (ruling R-P8):

- ``hx table``'s ``table5_reproduction.csv`` and ``runs.csv`` (``hxrepro.report``), and ``option2.csv``,
  ``ablation.csv`` and ``davidson.csv`` (``hxrepro.analysis_tables.CSV_COLUMNS``, long format);
- ``scripts/error_analysis.py``'s ``per_class.csv``;
- the ``result.json`` of every archived run under the results folder (environment, run time), the CPU runs apart from
  the GPU runs: each block of the archive is one of ``BLOCKS``, whose runs ran on the device that ``DEVICES`` gives,
  and the CPU runs must agree on every field of their environment (the hardware without its trademark signs,
  ``TRADEMARKS``);
- the scores that the archived runs of each arm of the sensitivity analysis keep in their own ``result.json``,
  ``eraser_scores.json``, ``bias_scores.json`` and ``davidson_eval.json`` (``RUN_SCORES``), and their macro-F1 on the
  registered subset of Davidson-test without retweet markers and links, from their per-tweet Davidson files and the
  subset's ids that ``docs/specs/`` commits (``SUBSET_SCORE``), the runs grouped as ``hx table`` groups them
  (``analysis_tables.collect``): their seed-paired intervals;
- the ``davidson_eval.json`` of the archived word runs trained on HateXplain (the size of their vocabulary, which must
  be the same for all), and the authors' configuration files of BiRNN-Attn and BiRNN-HateXplain
  (``ORIGINAL_VOCAB_FILE``, ``ORIGINAL_HX_VOCAB_FILE``: theirs);
- the per-tweet Davidson files (``crossdata.CROSS_PREDICTIONS``) of the archived three-class BiRNN-Attn runs, trained
  on HateXplain and on Davidson: the comprehensiveness of their toxic tweets by predicted class;
- the paper's Table 5 (``hxrepro.report.PAPER``), the GMB of the authors' notebook (``hxrepro.report.NOTEBOOK``), the
  variants' YAML (``configs/``, the hyperparameters) and a few constants of the code (bootstrap resamples, the
  decision margin, the Davidson subsets) and of this script (the released Davidson file's counts, ``DAVIDSON_*``, and
  HateXplain's split and duplicate counts, ``HATEXPLAIN_*``, which data tests count again in the data).

A missing CSV, a header other than its writer's, a number that does not parse, a required row that is absent or
there twice, an empty value in a row that no note marks, an arm, lambda, effect, subset or test set that no macro name
has a word for, an interval with one end only (``interval``: ``read_csv`` refuses the row, wherever it would be read),
a decision whose label or registered outcome is not one of ``hxrepro.evaluate.paired``'s, a missing BiRNN figure, an
archived run in a block of no known kind or on another device than its block's, CPU runs that disagree on a field of
their environment, word runs that disagree on (or all lack) their vocabulary size, a BiRNN-Attn run without its
per-tweet Davidson file (or a toxic tweet there without its comprehensiveness), archived runs of a compared arm that
do not give the mean, standard deviation and number of runs of the arm's row (or a run of it without the score), two
compared arms whose archived runs hold other seeds (but for a BERT side whose seeds are some of the other side's: a
GPU stage not in yet, ``pending_seeds``), a group without runs of a variant that the GPU does not train
(``GPU_VARIANTS``), or a baseline row of Table 5 there twice, or absent (but while R2 is missing) while its family has
ablation runs: ``ValueError``. The decision of spec
section 4.4 is read only through those constants (``verdict == paired.IMPROVED``; ``reason == paired.MET`` or
``reason.startswith(paired.NOT_MET)``): the free text after ``NOT_MET`` is never parsed.

The sensitivity analysis (rulings R-P52 and R-P61; spec section 4.4 registers only the paired bootstrap of the main
comparison's decision metrics) takes each difference of ``SENSITIVITY`` (the two Option 2 comparisons, the lambda-0
ablation and the four simple effects of the 2x2 design) with the interval of the main tables, and adds two intervals
over the seeds: Welch's, from each side's mean, sample standard deviation and seed count (``welch_interval``), and the
seed-paired one, from the archived runs' scores matched by seed (``seed_paired_interval``; the arms of a seed share
their initial weights and order of training batches, which ``scripts/check_seed_pairing.py`` checks for every
comparison and records in ``results/seed_pairing.md``). For the two Option 2 comparisons the rule of spec section 4.4
is applied to each kind (``paired.verdict`` and ``paired.reason``, read as above). The difference of the Table 5 pair
is split at the lambda-0 model into a change of configuration and a change of supervision, with Welch's interval of the
configuration's step (``_decomposition_numbers``).

The files:

- ``numbers.tex``: one ``\\newcommand`` per number the prose may quote, named from its row (the main comparison of
  BiRNN's macro-F1 difference is ``\\birnnMainMacroFOneDiff``), each line ending with its source ``% <kind>:<...>``:
  ``csv:<file>|<key=value;...>|<column>|<format>`` for a cell of a CSV file, or the computation it comes from
  (``paper``, ``notebook``, ``delta``, ``direction``, ``share``, ``env``, ``runs``, ``minutes``, ``hours``, ``vocab``,
  ``const``, ``ratio``, ``valid``, ``welch``, ``welchrule``, ``seedpaired``, ``seedrule``, ``decomp``, ``decompwelch``,
  ``davpred``). ``tests/test_report_tables.py`` recomputes every macro from its source. No number is printed as a
  negative zero (``rounded_text``).
- ``tab_<name>.tex``: the body of a table, one or two ``tabular``, which a float of ``report/sections/`` inputs under
  its own caption. Each data row ends with ``\\\\ % <key>``.
- ``fig_<name>.tex``: the ``\\includegraphics`` of a figure that ``scripts/make_figures.py`` drew into the figures
  folder.

Pending items (task rule 4): a family whose rows all read ``chưa chạy`` (BERT, before the GPU runs) gets a
placeholder in place of each of its tables, a BERT figure that is not drawn yet one in place of its graphics, the
Table 5 figure one under its graphics while Table 5 lacks the BERT pair (``table5_has_bert``), each with
``\\pending{BERT results: <what>}``; no macro of such a family is written (the prose marks those numbers as pending).
A partial GPU outcome (a stage missing: a failed stage, a session cut short, the first batch alone) builds too, from
the shapes ``hx table`` writes for a group without runs: a BERT group of the Davidson or per-class table, or a BERT
row of Table 5, without runs is a marked row (``pending_row``, key ``pending:<key>``), and so are that model's runs in
the runs table; the gap of a BERT model to the in-domain one is a dash while BERT trained on Davidson is pending; a
BERT arm, grid point or side of a comparison without runs is a row or cells of dashes in the Option 2 tables
(``not_run``); a BERT comparison whose one side holds
only some of the other side's seeds (the conditional block while ``opt2_bert_best`` is missing beside an arm that keeps
lambda* = 100) has no seed-paired interval, a dash (``pending_seeds``); and a number of the BERT family is written
where its runs give it. The direction checks of spec section 8 (``_direction_numbers``) include BERT's bias
criterion, with its outcome in words. ``--list-pending`` prints every ``\\pending{...}`` of the report folder with its
file and line, then every team marker of the README, the report's README and the video materials (``team_markers``),
then their count by kind (``BERT results``, ``team``).

Usage: ``python scripts/report_tables.py [--results results] [--figures report/figures] [--out report/generated]``;
``python scripts/report_tables.py --list-pending [--report report]``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import stats

from hxrepro import analysis_tables, paths, report, selection
from hxrepro.cli import tolerant_console
from hxrepro.config import load_config
from hxrepro.data.batching import LABELS
from hxrepro.evaluate import attention_stats, crossdata, paired

REPORT_DIR = paths.REPO_ROOT / "report"
FIGURES_DIR = REPORT_DIR / "figures"
GENERATED_DIR = REPORT_DIR / "generated"
NUMBERS_FILE = "numbers.tex"
CONFIG_DIR = report.CONFIG_DIR
NOT_RUN, DASH = analysis_tables.NOT_RUN, analysis_tables.DASH
UNSUPERVISED, MAIN_LAMBDA = analysis_tables.UNSUPERVISED, selection.MAIN_LAMBDA
MINUS = "\u2212"

OPTION2, ABLATION, DAVIDSON = "option2.csv", "ablation.csv", "davidson.csv"
PER_CLASS, TABLE5, RUNS = "per_class.csv", report.CSV_FILE, report.RUNS_CSV_FILE
#: The columns of each CSV, as its writer writes them; per_class.csv: scripts/error_analysis.py's COLUMNS.
COLUMNS = {
    OPTION2: analysis_tables.CSV_COLUMNS,
    ABLATION: analysis_tables.CSV_COLUMNS,
    DAVIDSON: analysis_tables.CSV_COLUMNS,
    PER_CLASS: ("section", "variant", "arm", "att_lambda", "num_classes", "trained_on", "test_set", "part", "metric",
                "value", "std", "n"),
    TABLE5: ("variant", "att_lambda", "runs_3c", "runs_2c",
             *(f"{metric}_{part}" for metric in report.METRICS for part in ("mean", "std", "n"))),
    RUNS: ("run_id", "variant", "num_classes", "att_lambda", "seed", "best_epoch", *report.METRICS,
           *report.CI_COLUMNS),
}
WRITERS = {OPTION2: "hx table", ABLATION: "hx table", DAVIDSON: "hx table", TABLE5: "hx table", RUNS: "hx table",
           PER_CLASS: "scripts/error_analysis.py"}
#: The columns of each CSV that hold numbers: every cell of them must parse (or be an empty cell that may be empty).
NUMBER_COLUMNS = {
    OPTION2: ("value", "std", "n", "lo", "hi"), ABLATION: ("value", "std", "n", "lo", "hi"),
    DAVIDSON: ("value", "std", "n", "lo", "hi"), PER_CLASS: ("att_lambda", "num_classes", "value", "std", "n"),
    TABLE5: COLUMNS[TABLE5][1:], RUNS: COLUMNS[RUNS][2:],
}
#: The columns that name a row of each CSV (everything before its value).
KEYS = {OPTION2: analysis_tables.CSV_COLUMNS[:analysis_tables.CSV_COLUMNS.index("value")],
        ABLATION: analysis_tables.CSV_COLUMNS[:analysis_tables.CSV_COLUMNS.index("value")],
        DAVIDSON: analysis_tables.CSV_COLUMNS[:analysis_tables.CSV_COLUMNS.index("value")],
        PER_CLASS: COLUMNS[PER_CLASS][:COLUMNS[PER_CLASS].index("value")],
        TABLE5: ("variant", "att_lambda"), RUNS: ("run_id",)}
#: The intervals of each CSV, as the columns of their (lower, upper) ends: an interval holds both ends or none.
INTERVALS = {**{name: (("lo", "hi"),) for name in (OPTION2, ABLATION, DAVIDSON)}, PER_CLASS: (), TABLE5: (),
             RUNS: tuple((f"{metric}_ci_lo", f"{metric}_ci_hi")
                         for metric in (*report.TEST_CI_METRICS, *report.BIAS_METRICS))}
NUMERIC_KEYS = {"att_lambda", "num_classes"}

#: The families of Option 2 (``analysis_tables.FAMILIES``): the key that names their files and macros.
FAMILIES = {"birnn": "birnn_hatexplain", "bert": "bert_hatexplain"}
BASELINES = analysis_tables.TABLE5_PAIRS
ARMS = ("as_run", "b1_only", "b2_only", "proposed")
#: The metrics of the main comparison, the conditional block and the ablation, in table order, with their classes.
MAIN_METRICS = (("acc", 3), ("macro_f1", 3), ("auroc", 3), ("iou_f1", 3), ("token_f1", 3), ("auprc", 3),
                ("comprehensiveness", 3), ("sufficiency", 3), ("comprehensiveness_without_empty", 3),
                ("sufficiency_without_empty", 3), ("gmb_subgroup", 2), ("gmb_bpsn", 2), ("gmb_bnsp", 2),
                ("davidson_macro_f1", 3), ("davidson_macro_f1_no_rt_url", 3), ("davidson_binary_macro_f1", 2))
ARM_METRICS = ("acc", "macro_f1", "auroc", "iou_f1", "token_f1", "auprc", "comprehensiveness", "sufficiency")
EFFECT_METRICS = ("macro_f1", "token_f1", "auprc", "comprehensiveness", "sufficiency")
GRID_METRICS = ("val_macro_f1", "macro_f1", "token_f1", "auprc", "comprehensiveness", "sufficiency",
                "davidson_macro_f1")
ATTENTION_STATS = ("entropy_attention", "entropy_gt", "kl_gt_attention", "mass_on_rationale", "max_gt",
                   "normal.entropy_attention", "normal.kl_uniform_attention")
DIRECTION_METRICS = ("token_f1", "auprc", "iou_f1", "comprehensiveness", "sufficiency", *report.BIAS_METRICS)

# --- the parts of macro names ----------------------------------------------------------------------------------------

WORDS = ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve")
VARIANT_NAMES = {"cnn_gru": "CnnGru", "birnn": "Birnn", "birnn_attn": "BirnnAttn", "birnn_hatexplain": "BirnnHx",
                 "bert": "Bert", "bert_hatexplain": "BertHx", report.RELEASED: "Rzero"}
ARM_NAMES = {"as_run": "AsRun", "b1_only": "BOneOnly", "b2_only": "BTwoOnly", "proposed": "Proposed",
             UNSUPERVISED: "Unsup"}
LAMBDA_NAMES = {0.0: "Zero", 0.001: "Milli", 1.0: "One", 10.0: "Ten", 100.0: "Hundred"}
METRIC_NAMES = {
    "acc": "Acc", "macro_f1": "MacroFOne", "auroc": "Auroc", "iou_f1": "IouFOne", "token_f1": "TokenFOne",
    "auprc": "Auprc", "comprehensiveness": "Comp", "sufficiency": "Suff", "comprehensiveness_without_empty": "CompNE",
    "sufficiency_without_empty": "SuffNE", "gmb_subgroup": "GmbSub", "gmb_bpsn": "GmbBpsn", "gmb_bnsp": "GmbBnsp",
    "davidson_macro_f1": "DavMacroFOne", "davidson_macro_f1_no_rt_url": "DavNoRtMacroFOne",
    "davidson_binary_macro_f1": "DavBinMacroFOne", "val_macro_f1": "ValMacroFOne",
    "hatexplain_macro_f1": "HxMacroFOne", "delta": "Delta", "gap_in_domain": "Gap", "f1_hatespeech": "FOneHate",
    "f1_offensive": "FOneOffensive", "f1_normal": "FOneNormal", "binary_macro_f1": "BinMacroFOne",
    "binary_auroc": "BinAuroc", "oov_rate": "Oov", "n_tweets": "N", "n_posts": "NPosts", "n_toxic": "NToxic",
    "precision": "P", "recall": "R", "f1": "FOne", "support": "Support",
}
STAT_NAMES = {"entropy_attention": "HA", "entropy_gt": "HG", "kl_gt_attention": "Kl", "mass_on_rationale": "Mass",
              "max_gt": "MaxG", "entropy_uniform": "LogN", "kl_uniform_attention": "Kl"}
EFFECT_NAMES = dict(zip(analysis_tables.EFFECT_KEYS, ("BOneMain", "BTwoMain", "Interaction", "BOneAtTauOne",
                                                     "BOneAtTauLow", "BTwoWithFaithful", "BTwoWithCe")))
SUBSET_NAMES = {"all": "All", "no_rt_url": "NoRt", "no_near_duplicates": "NoNear"}
TEST_SET_NAMES = {"hatexplain": "Hx", "davidson": "Dav"}
PART_NAMES = {"hatespeech": "Hate", "normal": "Normal", "offensive": "Offensive", "toxic": "Toxic",
              "non-toxic": "NonToxic", "<=5": "Short", ">5": "Long"}
COUNT_METRICS = {"n_tweets", "n_posts", "n_toxic", "support", "n_non_toxic"}
SIGNED_METRICS = {"delta", "gap_in_domain"}

# --- display ---------------------------------------------------------------------------------------------------------

MODEL_LABELS = {"birnn_attn": "BiRNN-Attn", "birnn_hatexplain": "BiRNN-HateXplain", "bert": "BERT",
                "bert_hatexplain": "BERT-HateXplain", report.RELEASED: "R0: released BERT-HateXplain"}
#: The same models in crowded table cells ("HX" for HateXplain; each caption says so).
SHORT_LABELS = {"birnn_attn": "BiRNN-Attn", "birnn_hatexplain": "BiRNN-HX", "bert": "BERT",
                "bert_hatexplain": "BERT-HX", report.RELEASED: "R0 (released BERT-HX)"}
METRIC_LABELS = {
    "acc": "Acc", "macro_f1": "Macro F1", "auroc": "AUROC", "iou_f1": "IOU F1", "token_f1": "Token F1",
    "auprc": "AUPRC", "comprehensiveness": "Comp.", "sufficiency": r"Suff.$\downarrow$",
    "comprehensiveness_without_empty": "Comp., no empty", "sufficiency_without_empty": r"Suff.$\downarrow$, no empty",
    "gmb_subgroup": "GMB-Sub", "gmb_bpsn": "GMB-BPSN", "gmb_bnsp": "GMB-BNSP",
    # Dav.: Davidson-test, as each caption says; every one of the three is a macro F1
    "davidson_macro_f1": "Dav. macro F1", "davidson_macro_f1_no_rt_url": "Dav. macro F1, no RT/URL",
    "davidson_binary_macro_f1": "Dav. binary macro F1",
}
EFFECT_LABELS = dict(zip(analysis_tables.EFFECT_KEYS, (
    "B1, main effect", "B2, main effect", r"B1$\times$B2 interaction", r"B1 at $\tau = 1$", r"B1 at $\tau = 0.2$",
    "B2 with the original loss", "B2 with CE")))
LOSS_LABELS = {"auto": "original", "faithful": "original", "ce": "CE"}
VERDICT_WORDS = {paired.IMPROVED: "improvement", paired.TRADE_OFF: "trade-off", paired.WORSE: "worse",
                 paired.INCONCLUSIVE: "inconclusive"}
LATEX = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "%": r"\%",
         "_": r"\_", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}", "<": r"\textless{}",
         ">": r"\textgreater{}", "|": r"\textbar{}"}
#: The figures of the report (scripts/make_figures.py's names); for a BERT figure, what its placeholder says while
#: it is not drawn. Every other figure must be there.
FIGURES = {"table5_reproduction": None,
           **{f"{figure}_{family}": what if family == "bert" else None for family in FAMILIES
              for figure, what in (("community_auc", "AUC per target community of BERT and BERT-HateXplain"),
                                   ("option2_arms", "the four arms of Option 2 for BERT-HateXplain"),
                                   ("lambda_sensitivity", "the lambda grid of BERT-HateXplain"),
                                   ("davidson", "BERT models on Davidson-test"),
                                   ("attention_stats", "attention statistics of BERT-HateXplain"))}}


def latex_escape(text: str) -> str:
    """``text`` as LaTeX text: its special characters escaped (``LATEX``); other characters are kept."""
    return "".join(LATEX.get(char, char) for char in text)


def rounded_text(x: float, places: int, signed: bool) -> str:
    """``x`` with ``places`` decimals and the minus sign U+2212; ``signed``: a plus sign before a value that is not
    negative. Never a negative zero: a value other than zero whose sign would stand before a zero (a negative value, or
    any value in a signed format) gets one more decimal, which shows its sign (an interval end just below zero reads
    −0.0002, not −0.000), and is a zero without sign when it rounds to zero even then. An exact zero (0.0 or −0.0) is
    rounded from nothing: it keeps the plus sign of a signed format (+0.000)."""
    x, sign = float(x) + 0.0, "+" if signed else ""  # + 0.0: -0.0 is 0.0
    text = f"{x:{sign}.{places}f}"
    if x != 0 and float(text) == 0 and (signed or x < 0):
        text = f"{x:{sign}.{places + 1}f}"
        if float(text) == 0:
            text = f"{0.0:.{places}f}"
    return text.replace("-", MINUS)


def f3(x: float) -> str:
    return rounded_text(x, 3, False)


def s3(x: float) -> str:
    return rounded_text(x, 3, True)


def f4(x: float) -> str:
    return rounded_text(x, 4, False)


def s4(x: float) -> str:
    return rounded_text(x, 4, True)


def sd(x: float) -> str:
    """A standard deviation or an interval end in a crowded cell: 3 decimals without the leading zero, a negative
    value with the minus sign (U+2212), a value that rounds to zero without it."""
    text = f"{abs(x):.3f}"
    sign = MINUS if x < 0 and float(text) != 0 else ""
    return sign + (text[1:] if text.startswith("0.") else text)


def count(x: float) -> str:
    return f"{round(x):,}"


def lam(x: float) -> str:
    return f"{x:g}"


def sci(x: float) -> str:
    mantissa, exponent = f"{x:.0e}".split("e")
    power = f"10^{{{int(exponent)}}}"
    return f"${power}$" if mantissa == "1" else f"${mantissa}{{\\times}}{power}$"


FORMATS: dict[str, Callable[[float], str]] = {"f3": f3, "s3": s3, "f4": f4, "s4": s4, "int": count, "lam": lam}


def pending(what: str) -> str:
    return f"\\pending{{BERT results: {what}}}"


def pending_float(what: str) -> str:
    """The placeholder of a table or figure whose data has not been produced yet."""
    return f"\\pendingfloat{{{pending(what)}}}\n"


def pending_row(columns: int, what: str, key: str) -> str:
    """A table row across ``columns`` columns that marks ``what`` as pending, keyed ``pending:<key>``."""
    return f"\\multicolumn{{{columns}}}{{@{{}}l}}{{{pending(what)}}} \\\\ % pending:{key}"


# --- reading ---------------------------------------------------------------------------------------------------------

class Csv(NamedTuple):
    """The rows of one CSV file, each a mapping of its columns to their text."""

    name: str
    rows: list[dict[str, str]]


def read_csv(results_dir: Path, name: str) -> Csv:
    """The rows of ``results_dir/name``; ``ValueError`` when it is missing or its header is not its writer's."""
    path = Path(results_dir) / name
    if not path.is_file():
        raise ValueError(f"{name} is missing from {results_dir} ({WRITERS[name]} writes it)")
    with open(path, encoding="utf8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None or tuple(header) != COLUMNS[name]:
            raise ValueError(f"{name}: malformed header, not the columns {WRITERS[name]} writes")
        rows = []
        for line, cells in enumerate(reader, 2):
            if len(cells) != len(header):
                raise ValueError(f"{name}: line {line} has {len(cells)} cells, not {len(header)}")
            rows.append(dict(zip(header, cells)))
    table = Csv(name, rows)
    for row in rows:  # every number parses (a decision row holds its label and outcome instead); intervals are whole
        if row.get("metric") != "verdict":
            for column in NUMBER_COLUMNS[name]:
                number(table, row, column)
        for lo, hi in INTERVALS[name]:
            interval(table, row, lo, hi)
    return table


def _matches(row: Mapping[str, str], keys: Mapping[str, object]) -> bool:
    for column, wanted in keys.items():
        held, wanted = row[column], str(wanted)
        if column in NUMERIC_KEYS and held != "" and wanted != "":
            if float(held) != float(wanted):
                return False
        elif held != wanted:
            return False
    return True


def select(table: Csv, **keys) -> list[dict[str, str]]:
    return [row for row in table.rows if _matches(row, keys)]


def one(table: Csv, **keys) -> dict[str, str]:
    """The one row of ``table`` with ``keys``; ``ValueError`` when there is none or more than one."""
    rows = select(table, **keys)
    if len(rows) != 1:
        what = "no row" if not rows else f"{len(rows)} rows"
        raise ValueError(f"{table.name}: {what} for {_describe(keys)}")
    return rows[0]


def _describe(keys: Mapping[str, object]) -> str:
    return ", ".join(f"{column}={value}" for column, value in keys.items())


def number(table: Csv, row: Mapping[str, str], column: str) -> float | None:
    """The number in ``row[column]``, or None for an empty cell that is allowed to be empty: a value in a row that a
    note marks (``chưa chạy`` or another reason), a deviation or interval end that the row lacks. ``ValueError`` for
    text that is no finite number, or an empty value in a row without a note."""
    text = row[column]
    if text == "":
        if column == "value" and not row.get("note"):
            raise ValueError(f"{table.name}: empty value without a note in {_describe(_key(table, row))}")
        return None
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{table.name}: {column} {text!r} is no number in {_describe(_key(table, row))}") from None
    if not math.isfinite(value):
        raise ValueError(f"{table.name}: {column} {text!r} is not finite in {_describe(_key(table, row))}")
    return value


def interval(table: Csv, row: Mapping[str, str], lo: str = "lo", hi: str = "hi") -> tuple[float, float] | None:
    """The interval of ``row`` whose ends are in the columns ``lo`` and ``hi``, None for a row without one;
    ``ValueError`` for an interval with one end only (``read_csv`` refuses such a row, wherever it would be read)."""
    ends = number(table, row, lo), number(table, row, hi)
    if (ends[0] is None) != (ends[1] is None):
        raise ValueError(f"{table.name}: the interval {lo}, {hi} has one end only in {_describe(_key(table, row))}")
    return None if ends[0] is None else ends


def _key(table: Csv, row: Mapping[str, str]) -> dict[str, str]:
    return {column: row[column] for column in KEYS[table.name] if row[column] != ""}


def _name(names: Mapping, key: object, what: str, table: Csv, row: Mapping[str, str]) -> str:
    """``names[key]``, the word of a macro name for ``key``; ``ValueError`` for a ``key`` that no macro name has a
    word for (an arm, a lambda, an effect, a subset or a test set that the report does not know)."""
    if key not in names:
        raise ValueError(f"{table.name}: {what} {key!r} has no word in the report's macro names (known: "
                         f"{', '.join(map(str, names))}) in {_describe(_key(table, row))}")
    return names[key]


def _arm_name(table: Csv, row: Mapping[str, str]) -> str:
    return _name(ARM_NAMES, row["arm"], "arm", table, row)


def _lambda_name(table: Csv, row: Mapping[str, str]) -> str:
    return _name(LAMBDA_NAMES, float(row["att_lambda"]), "lambda", table, row)


def has_values(table: Csv, **keys) -> bool:
    """Whether a row with ``keys`` holds a value: False for a family whose rows all read ``chưa chạy``."""
    return any(row["value"] != "" for row in select(table, **keys))


#: The variants that the GPU trains (R2 and the BERT presets of phase 2): while a GPU stage is missing, a group of
#: theirs without runs is a pending row of a shared table or a row of dashes of an Option 2 table; any other is an
#: error.
GPU_VARIANTS = ("bert", "bert_hatexplain")


def not_run(table: Csv, **keys) -> bool:
    """Whether ``hx table`` writes the group of ``keys`` as one without runs: one row, without a metric, that reads
    ``chưa chạy`` (a grid point, an arm of the attention statistics). ``ValueError`` for such a group of a variant that
    the GPU does not train (``GPU_VARIANTS``)."""
    rows = select(table, **keys)
    if len(rows) != 1 or rows[0]["metric"] or rows[0]["note"] != NOT_RUN:
        return False
    if rows[0]["variant"] not in GPU_VARIANTS:
        raise ValueError(f"{table.name}: {_describe(keys)} has no runs; only the GPU runs may be missing")
    return True


def read_results(results_dir: Path) -> list[tuple[Path, dict]]:
    """The ``result.json`` of every archived run under ``results_dir``, with its path relative to it."""
    results = []
    for path in sorted(Path(results_dir).glob("**/result.json"), key=lambda p: p.relative_to(results_dir).as_posix()):
        try:
            results.append((path.relative_to(results_dir), json.loads(path.read_text(encoding="utf8"))))
        except ValueError as err:
            raise ValueError(f"{path.relative_to(results_dir).as_posix()}: no valid JSON ({err})") from None
    return results


# --- numbers.tex -----------------------------------------------------------------------------------------------------

class Numbers:
    """The macros of numbers.tex, in the order they are added."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.names: set[str] = set()

    def add(self, name: str, text: str, source: str) -> None:
        if not re.fullmatch("[A-Za-z]+", name):
            raise ValueError(f"\\{name}: a macro name holds letters only")
        if name in self.names:
            raise ValueError(f"two numbers named \\{name}")
        self.names.add(name)
        self.lines.append(f"\\newcommand{{\\{name}}}{{{text}}}% {source}")

    def cell(self, table: Csv, row: Mapping[str, str], column: str, fmt: str, name: str) -> None:
        """The macro of ``row[column]`` in format ``fmt``; nothing for an empty cell that may be empty."""
        value = number(table, row, column)
        if value is not None:
            keys = ";".join(f"{key}={value}" for key, value in _key(table, row).items())
            self.add(name, FORMATS[fmt](value), f"csv:{table.name}|{keys}|{column}|{fmt}")

    def text(self) -> str:
        header = ["% Generated by scripts/report_tables.py from results/; do not edit. One macro per number that the",
                  "% report's prose may quote; each line ends with its source (tests/test_report_tables.py)."]
        return "\n".join(header + self.lines) + "\n"


def _metric_format(metric: str) -> str:
    return "int" if metric in COUNT_METRICS else "s3" if metric in SIGNED_METRICS else "f3"


def _group_name(table: Csv, row: Mapping[str, str]) -> str | None:
    """The macro name of a row's group (variant, arm, lambda, data trained on), None for a variant without one."""
    name = VARIANT_NAMES.get(row["variant"])
    if name is None:
        return None
    if row.get("trained_on") == "davidson":
        name = "In" + name
    if row.get("arm"):
        name += _arm_name(table, row)
        if row["arm"] != UNSUPERVISED and float(row["att_lambda"]) != MAIN_LAMBDA:
            name += "Lam" + _lambda_name(table, row)
    return name


def _stat_name(metric: str) -> str | None:
    """``normal.head3.kl_gt_attention`` -> ``NormalHeadThreeKl``; None for a name of another form."""
    name = ""
    *scopes, stat = metric.split(".")
    for scope in scopes:
        if scope == "normal":
            name += "Normal"
        elif scope == "heads_mean":
            name += "HeadsMean"
        elif re.fullmatch(r"head\d+", scope) and int(scope[4:]) < len(WORDS):
            name += "Head" + WORDS[int(scope[4:])]
        else:
            return None
    return name + STAT_NAMES[stat] if stat in STAT_NAMES else None


def _option2_numbers(numbers: Numbers, table: Csv, key: str, variant: str) -> None:
    for row in select(table, variant=variant):
        section, metric, arm, contrast = row["section"], row["metric"], row["arm"], row["contrast"]
        if row["value"] == "" and metric != "verdict":
            continue
        if section in ("main", "conditional"):
            prefix = key + ("Main" if section == "main" else "Cond")
            if metric == "verdict":
                if row["verdict"]:
                    _decision_numbers(numbers, table, row, prefix)
            elif metric in METRIC_NAMES and contrast:
                for column, suffix in (("value", "Diff"), ("lo", "Lo"), ("hi", "Hi")):
                    numbers.cell(table, row, column, "s3", prefix + METRIC_NAMES[metric] + suffix)
            elif metric in METRIC_NAMES and arm:
                name = prefix + METRIC_NAMES[metric] + _arm_name(table, row)
                numbers.cell(table, row, "value", "f3", name)
                numbers.cell(table, row, "std", "f3", name + "Std")
        elif section == "lambda_selection":
            if metric == "val_macro_f1":
                numbers.cell(table, row, "value", "f3",
                             f"{key}Val{_arm_name(table, row)}Lam{_lambda_name(table, row)}")
            elif metric == "lambda_star":
                numbers.cell(table, row, "value", "lam", f"{key}LambdaStar{_arm_name(table, row)}")
        elif section == "lambda_sensitivity" and metric in METRIC_NAMES:
            numbers.cell(table, row, "value", "f3", f"{key}Sens{_arm_name(table, row)}Lam"
                                                    f"{_lambda_name(table, row)}{METRIC_NAMES[metric]}")
        elif section == "2x2" and metric in METRIC_NAMES:
            if contrast:
                effect = _name(EFFECT_NAMES, contrast, "effect", table, row)
                for column, suffix in (("value", "Diff"), ("lo", "Lo"), ("hi", "Hi")):
                    numbers.cell(table, row, column, "s3", f"{key}Eff{effect}{METRIC_NAMES[metric]}{suffix}")
            else:
                name = f"{key}Arm{_arm_name(table, row)}{METRIC_NAMES[metric]}"
                numbers.cell(table, row, "value", "f3", name)
                numbers.cell(table, row, "std", "f3", name + "Std")
        elif section == "attention" and _stat_name(metric):
            name = f"{key}Att{_arm_name(table, row)}{_stat_name(metric)}"
            numbers.cell(table, row, "value", "f3", name)
            numbers.cell(table, row, "std", "f3", name + "Std")
        elif section == "loss":
            match = re.fullmatch(r"epoch(\d+)\.(train_loss_att|floor|kl)", metric)
            if match and int(match[1]) < len(WORDS):
                quantity = {"train_loss_att": "", "floor": "Floor", "kl": "Kl"}[match[2]]
                numbers.cell(table, row, "value", "f4",
                             f"{key}Loss{_arm_name(table, row)}{quantity}Epoch{WORDS[int(match[1])]}")


def _decision(table: Csv, row: Mapping[str, str]) -> tuple[str, str]:
    """The label of a decision row and its registered outcome, read through ``paired``'s constants only."""
    label, reason = row["verdict"], row["reason"]
    if label not in VERDICT_WORDS:
        raise ValueError(f"{table.name}: unknown decision label {label!r} in {_describe(_key(table, row))}")
    if reason == paired.MET:
        met = True
    elif reason.startswith(paired.NOT_MET):
        met = False
    else:
        raise ValueError(f"{table.name}: a registered outcome is {paired.MET!r} or starts with {paired.NOT_MET!r}, "
                         f"not {reason!r}, in {_describe(_key(table, row))}")
    if met != (label == paired.IMPROVED):
        raise ValueError(f"{table.name}: the label {label!r} and the outcome {reason!r} disagree in "
                         f"{_describe(_key(table, row))}")
    return VERDICT_WORDS[label], "met" if met else "not met"


def _decision_numbers(numbers: Numbers, table: Csv, row: Mapping[str, str], prefix: str) -> None:
    word, outcome = _decision(table, row)
    keys = ";".join(f"{key}={value}" for key, value in _key(table, row).items())
    numbers.add(prefix + "Verdict", word, f"csv:{table.name}|{keys}|verdict|verdict")
    numbers.add(prefix + "Outcome", outcome, f"csv:{table.name}|{keys}|reason|outcome")


def _ablation_numbers(numbers: Numbers, table: Csv, key: str, variant: str) -> None:
    for row in select(table, variant=variant):
        metric = row["metric"]
        if row["value"] == "" or metric not in METRIC_NAMES:
            continue
        name = f"{key}Abl{METRIC_NAMES[metric]}"
        if row["contrast"]:
            for column, suffix in (("value", "Diff"), ("lo", "Lo"), ("hi", "Hi")):
                numbers.cell(table, row, column, "s3", name + suffix)
        else:
            numbers.cell(table, row, "value", "f3", name + _arm_name(table, row))
            numbers.cell(table, row, "std", "f3", name + _arm_name(table, row) + "Std")


def _davidson_numbers(numbers: Numbers, table: Csv) -> None:
    for row in table.rows:
        group, metric = _group_name(table, row), row["metric"]
        if row["value"] == "" or group is None or metric not in METRIC_NAMES:
            continue
        subset = _name(SUBSET_NAMES, row["subset"], "subset", table, row)
        name = f"dav{group}{WORDS[int(row['num_classes'])]}{subset}{METRIC_NAMES[metric]}"
        numbers.cell(table, row, "value", _metric_format(metric), name)
        if metric not in COUNT_METRICS:
            numbers.cell(table, row, "std", "f3", name + "Std")


def _per_class_numbers(numbers: Numbers, table: Csv) -> None:
    shares: dict[tuple, list[dict[str, str]]] = {}
    for row in table.rows:
        section, part, metric = row["section"], row["part"], row["metric"]
        if section == "community":
            community = re.sub("[^A-Za-z]", "", part)
            if not row["variant"]:
                kind = {"n_toxic": "Toxic", "n_non_toxic": "NonToxic"}.get(metric)
                if kind:
                    numbers.cell(table, row, "value", "int", f"community{community}{kind}")
            elif metric in ("subgroup", "bpsn", "bnsp") and _group_name(table, row):
                numbers.cell(table, row, "value", "f3",
                             f"auc{_group_name(table, row)}{community}{metric.capitalize()}")
            continue
        group = _group_name(table, row)
        if group is None or part not in PART_NAMES:
            continue
        test_set = _name(TEST_SET_NAMES, row["test_set"], "test set", table, row)
        if section == "per_class" and metric in METRIC_NAMES:
            numbers.cell(table, row, "value", _metric_format(metric),
                         f"cls{group}{test_set}{PART_NAMES[part]}{METRIC_NAMES[metric]}")
        elif section == "length" and metric in METRIC_NAMES:
            numbers.cell(table, row, "value", _metric_format(metric),
                         f"len{group}{WORDS[int(row['num_classes'])]}{PART_NAMES[part]}{METRIC_NAMES[metric]}")
        elif section == "confusion":
            shares.setdefault(tuple(row[column] for column in KEYS[PER_CLASS][:-2]) + (part,), []).append(row)
    for rows in shares.values():
        total = sum(number(table, row, "value") for row in rows)
        for row in rows:
            if row["metric"] not in PART_NAMES or total <= 0:
                continue
            keys = ";".join(f"{key}={value}" for key, value in _key(table, row).items()
                            if key not in ("part", "metric"))
            test_set = _name(TEST_SET_NAMES, row["test_set"], "test set", table, row)
            numbers.add(f"confShare{_group_name(table, row)}{test_set}{PART_NAMES[row['part']]}"
                        f"{PART_NAMES[row['metric']]}",
                        f"{100 * number(table, row, 'value') / total:.1f}\\%",
                        f"share:{keys}|{row['part']}|{row['metric']}")


def _table5_name(table: Csv, row: Mapping[str, str]) -> str:
    variant, value = row["variant"], float(row["att_lambda"])
    name = VARIANT_NAMES[variant]
    return name if value in (0.0, report.PAPER_LAMBDA.get(variant, 0.0)) else name + "Lam" + _lambda_name(table, row)


def _table5_numbers(numbers: Numbers, table: Csv) -> None:
    for variant, paper in report.PAPER.items():
        for metric, value in zip(report.METRICS, paper):
            numbers.add(f"paper{VARIANT_NAMES[variant]}{METRIC_NAMES[metric]}", f3(value), f"paper:{variant}|{metric}")
    for variant, notebook in report.NOTEBOOK.items():  # what the authors' own notebooks print
        for metric, value in zip(report.METRICS, notebook):
            if value is not None:
                numbers.add(f"notebook{VARIANT_NAMES[variant]}{METRIC_NAMES[metric]}", f3(value),
                            f"notebook:{variant}|{metric}")
    for row in table.rows:
        variant, value = row["variant"], number(table, row, "att_lambda")
        if variant not in VARIANT_NAMES or value is None:
            continue
        name, paper = "tfive" + _table5_name(table, row), report.paper_values(variant, value)
        for index, metric in enumerate(report.METRICS):
            mean = number(table, row, f"{metric}_mean")
            numbers.cell(table, row, f"{metric}_mean", "f3", name + METRIC_NAMES[metric])
            numbers.cell(table, row, f"{metric}_std", "f3", name + METRIC_NAMES[metric] + "Std")
            if paper is not None and mean is not None:
                delta = round(round(mean, 3) - round(paper[index], 3), 3) + 0.0
                numbers.add(name + METRIC_NAMES[metric] + "DeltaPaper", s3(delta),
                            f"delta:{variant}|{row['att_lambda']}|{metric}")


def _run_values(table: Csv, variant: str, value: float, classes: int, metric: str) -> np.ndarray:
    rows = select(table, variant=variant, att_lambda=value, num_classes=classes)
    return np.array([number(table, row, metric) for row in rows if row[metric] != ""], dtype=float)


#: The first part of the macro names of each direction check of spec section 8 (``report.DIRECTION_CHECKS``), by its
#: supervised variant: BiRNN's pair, then BERT's bias criterion.
DIRECTION_NAMES = {"birnn_hatexplain": "dir", "bert_hatexplain": "dirBert"}
#: The report's words for each conclusion of a direction check (``report._conclusion``, read through its constants).
DIRECTION_OUTCOMES = {report.SAME_DIRECTION: "same direction as the paper",
                      report.OPPOSITE_DIRECTION: "opposite to the paper's direction",
                      report.WITHIN_SEED_NOISE: "within seed noise",
                      report.MET_WITHOUT_DIFFERENCE: "met with no difference",
                      report.PAPER_WITHOUT_DIFFERENCE: "no difference in the paper"}


def direction_outcome(lo: float, hi: float, observed: float, paper: float, at_least: bool) -> str:
    """The outcome of a direction check in the report's words (``DIRECTION_OUTCOMES``): ``report._conclusion`` from
    Welch's interval ``[lo, hi]``, our difference ``observed`` and the paper's ``paper`` (both at the paper's 3
    decimals), ``at_least`` for a criterion "≥", as ``hx table``'s Table 5 concludes; ``ValueError`` for a conclusion
    that has no words here."""
    conclusion = report._conclusion(lo, hi, observed, paper, at_least)
    if conclusion not in DIRECTION_OUTCOMES:
        raise ValueError(f"the direction check concludes {conclusion!r}, which the report has no words for")
    return DIRECTION_OUTCOMES[conclusion]


def _direction_numbers(numbers: Numbers, runs: Csv) -> None:
    """Spec section 8's direction checks (``report.DIRECTION_CHECKS``), from the runs' own values (``runs.csv``): per
    metric the difference of the seed means at the paper's 3 decimals, Welch's 95% interval over the seeds
    (``report.welch_interval``) and the paper's difference, named ``DIRECTION_NAMES`` + the metric. BiRNN's pair,
    BiRNN-HateXplain (lambda 100) - BiRNN-Attn, quotes ``DIRECTION_METRICS`` (its own metrics and the GMB); every other
    check quotes its own metrics and also gets its outcome in words (``...Outcome``, ``direction_outcome``): BERT's bias
    criterion, BERT-HateXplain (lambda 100) >= BERT on the GMB of the two-class runs. Nothing for a metric while a side
    has fewer than ``report.DIRECTION_MIN_SEEDS`` runs."""
    for (variant, value), (baseline, base_value), criteria, informational, criterion in report.DIRECTION_CHECKS:
        birnn = variant == "birnn_hatexplain"
        for metric in DIRECTION_METRICS if birnn else (*criteria, *informational):
            classes = 2 if metric in report.BIAS_METRICS else 3
            a = _run_values(runs, variant, value, classes, metric)
            b = _run_values(runs, baseline, base_value, classes, metric)
            if len(a) < report.DIRECTION_MIN_SEEDS or len(b) < report.DIRECTION_MIN_SEEDS:
                continue
            index, name = report.METRICS.index(metric), DIRECTION_NAMES[variant] + METRIC_NAMES[metric]
            source = f"direction:{metric}" if birnn else f"direction:{variant}|{metric}"
            diff = round(round(a.mean(), 3) - round(b.mean(), 3), 3) + 0.0
            paper = round(report.PAPER[variant][index] - report.PAPER[baseline][index], 3) + 0.0
            numbers.add(name + "Diff", s3(diff), f"{source}|diff")
            lo, hi = report.welch_interval(a, b)
            if math.isfinite(lo) and math.isfinite(hi):
                numbers.add(name + "Lo", s3(lo), f"{source}|lo")
                numbers.add(name + "Hi", s3(hi), f"{source}|hi")
            numbers.add(name + "Paper", s3(paper), f"{source}|paper")
            if not birnn:
                numbers.add(name + "Outcome",
                            direction_outcome(lo, hi, diff, paper, at_least=criterion == "≥" and metric in criteria),
                            f"{source}|outcome")


#: The metrics on which the difference of the Table 5 pair is split at the lambda-0 model.
DECOMPOSITION_METRICS = ("macro_f1", "iou_f1", "token_f1", "auprc", *report.BIAS_METRICS)


def _decomposition_numbers(numbers: Numbers, table5: Csv, ablation: Csv, key: str, variant: str) -> None:
    """The difference of the Table 5 pair (``variant`` at lambda 100 minus its baseline, ``BASELINES``) split at the
    lambda-0 model of the ablation, which has the supervised model's configuration without its supervision: the change
    of configuration (lambda 0 minus the baseline, ``<key>Pair<metric>Config``) and the change of supervision
    (lambda 100 minus lambda 0, ``...Sup``), with the whole difference (``...Total``). All three are differences of
    the seed means at the paper's 3 decimals, as ``_direction_numbers`` computes the pair's, so that the two parts add
    up to the whole as the report prints them: point estimates of a sequential split, with supervision measured in the
    supervised model's configuration. The configuration's step also gets Welch's interval over the seeds
    (``...ConfigWelchLo``/``Hi``), from the two sides' unrounded means, deviations and counts: the two models differ
    in architecture, so the same seed does not give them the same initial weights, and their seeds do not pair. (The
    supervision's step is the ablation's, whose intervals the ablation's macros give.) Nothing for a family without
    ablation runs, nor for a GPU family whose baseline has no row yet (R2 missing); ``ValueError`` when Table 5 holds
    its baseline's row twice, or not at all for another family with ablation runs."""
    if not has_values(ablation, section="ablation", variant=variant):
        return
    baseline = BASELINES[variant]
    rows = select(table5, variant=baseline, att_lambda=0.0)
    if not rows and variant in GPU_VARIANTS:  # the GPU stage of the baseline (R2) is missing: the split waits for it
        return
    if len(rows) != 1:
        raise ValueError(f"{table5.name}: {'no row' if not rows else f'{len(rows)} rows'} of {baseline}, whose "
                         f"difference to {variant} the ablation splits")
    for metric in DECOMPOSITION_METRICS:
        base_stats = tuple(number(table5, rows[0], f"{metric}_{part}") for part in ("mean", "std", "n"))
        arms = [one(ablation, section="ablation", variant=variant, arm=arm, metric=metric)
                for arm in (UNSUPERVISED, "as_run")]
        means = [base_stats[0], *(number(ablation, row, "value") for row in arms)]
        if None in means:
            continue
        base, unsupervised, supervised = (round(mean, 3) for mean in means)
        for part, value in (("Config", unsupervised - base), ("Sup", supervised - unsupervised),
                            ("Total", supervised - base)):
            numbers.add(f"{key}Pair{METRIC_NAMES[metric]}{part}", s3(round(value, 3) + 0.0),
                        f"decomp:{baseline}|{variant}|{metric}|{part.lower()}")
        welch = welch_interval(base_stats, _side_stats(ablation, arms[0]))
        if welch is not None:
            for end, value in (("lo", welch[1]), ("hi", welch[2])):
                numbers.add(f"{key}Pair{METRIC_NAMES[metric]}ConfigWelch{end.capitalize()}", s3(value),
                            f"decompwelch:{baseline}|{variant}|{metric}|{end}")


def _runs_numbers(numbers: Numbers, runs: Csv) -> None:
    released = one(runs, variant=report.RELEASED)
    for metric in report.TEST_CI_METRICS:
        numbers.cell(runs, released, f"{metric}_ci_lo", "f3", f"rzero{METRIC_NAMES[metric]}Lo")
        numbers.cell(runs, released, f"{metric}_ci_hi", "f3", f"rzero{METRIC_NAMES[metric]}Hi")
    # the widest GMB-Subgroup interval of an R1 BiRNN-HateXplain run (runs.csv holds R0 and R1): the example of how
    # wide these intervals are
    widths = []
    for row in select(runs, variant="birnn_hatexplain", num_classes=2):
        ends = interval(runs, row, "gmb_subgroup_ci_lo", "gmb_subgroup_ci_hi")
        if ends is not None:
            widths.append((ends[1] - ends[0], row["run_id"], row))
    if widths:
        row = max(widths, key=lambda item: (item[0], item[1]))[2]
        for column, suffix, fmt in (("gmb_subgroup_ci_lo", "Lo", "f3"), ("gmb_subgroup_ci_hi", "Hi", "f3"),
                                    ("gmb_subgroup_n_valid", "Valid", "int"), ("gmb_n_boot", "Boot", "int"),
                                    ("seed", "Seed", "int")):
            numbers.cell(runs, row, column, fmt, "gmbWide" + suffix)
    # the valid resamples behind each GMB interval of the two-class runs: one count, or their range
    for metric in report.BIAS_METRICS:
        counts = sorted({number(runs, row, f"{metric}_n_valid") for row in select(runs, num_classes=2)
                         if row[f"{metric}_n_valid"] != ""})
        if counts:
            text = count(counts[0]) if len(counts) == 1 else f"{count(counts[0])}–{count(counts[-1])}"
            numbers.add("gmbValid" + METRIC_NAMES[metric].removeprefix("Gmb"), text, f"valid:{metric}")


#: The blocks of the archive, ``results/<block>/<run_id>/`` (R0's block, and the first preset of scripts/run_matrix.py
#: that planned the run: README, "Dựng lại bảng từ results/"), each with its kind; and the device that the runs of
#: each kind ran on: R0, R1 and the BiRNN presets of phase 2 on the CPU laptop, R2 and the BERT presets on a GPU.
BLOCKS = {"r0": "r0", "r1": "r1", "r2": "r2",
          **dict.fromkeys(("ablation_birnn", "opt2_birnn", "davidson_birnn", "opt2_birnn_best"), "phase2_cpu"),
          **dict.fromkeys(("ablation_bert", "opt2_bert", "opt2_bert_2x2", "opt2_bert_lambda", "davidson_bert",
                           "opt2_bert_best"), "phase2_gpu")}
DEVICES = {"r0": "cpu", "r1": "cpu", "phase2_cpu": "cpu", "r2": "cuda", "phase2_gpu": "cuda"}
ENV_FIELDS = {"python": "Python", "torch": "Torch", "transformers": "Transformers", "numpy": "Numpy",
              "scipy": "Scipy", "scikit_learn": "Sklearn", "pandas": "Pandas", "hardware": "Hardware",
              "torch_threads": "Threads", "commit": "Commit"}
#: The environment of the GPU runs (macros ``envGpu<name>``) also names the version of CUDA.
GPU_ENV_FIELDS = {**ENV_FIELDS, "cuda": "Cuda"}


class Run(NamedTuple):
    """An archived run: its ``result.json`` (path relative to the results folder), its block's kind and its device."""

    path: str
    result: dict
    kind: str
    device: str


def _runs(results: Sequence[tuple[Path, dict]]) -> list[Run]:
    """The archived runs with their kind and device (``cpu`` or ``cuda``, from ``env.device``); ``ValueError`` for a
    run in a block that is not one of ``BLOCKS``, without a device, or on another device than its block's runs."""
    runs = []
    for path, result in results:
        relative, block = path.as_posix(), path.parts[0]
        kind = BLOCKS.get(block)
        if kind is None:
            raise ValueError(f"{relative}: the block {block!r} is none of the archive's ({', '.join(sorted(BLOCKS))})")
        env = (result.get("env") if isinstance(result, dict) else None) or {}
        device = str(env.get("device") or "").split(":")[0]
        if device not in ("cpu", "cuda"):
            raise ValueError(f"{relative}: env.device is {env.get('device')!r}, neither cpu nor cuda")
        if device != DEVICES[kind]:
            raise ValueError(f"{relative}: a {device} run in the block {block}, whose runs are {DEVICES[kind]} runs")
        runs.append(Run(relative, result, kind, device))
    return runs


#: The trademark signs of a processor's name as the system reports it ("Intel(R) Core(TM) i7"), left out of the text.
TRADEMARKS = re.compile(r" ?\((?:R|TM)\)", re.IGNORECASE)


def _env_value(result: Mapping, field: str) -> str:
    env = result.get("env") or {}
    if field == "commit":
        return ((env.get("code") or {}).get("git_commit") or "")[:7]
    value = env.get(field)
    if value is None:
        return ""
    return TRADEMARKS.sub("", str(value)) if field == "hardware" else str(value)


def _env_numbers(numbers: Numbers, results: Sequence[tuple[Path, dict]]) -> None:
    """The environment of the CPU runs (``env<name>``: one value per field, which every CPU run that records the field
    must share) and of the GPU runs (``envGpu<name>``: their values joined, since a GPU session may draw another GPU);
    the number of runs of each kind of block and of each device; the shortest and the longest training run of each
    device, in minutes, and the time of the GPU runs in all (the GPU session's budget), in hours."""
    runs = _runs(results)
    for device, prefix, fields in (("cpu", "env", ENV_FIELDS), ("cuda", "envGpu", GPU_ENV_FIELDS)):
        chosen = [run.result for run in runs if run.device == device]
        for field, name in fields.items():
            values = sorted({value for value in (_env_value(result, field) for result in chosen) if value})
            if device == "cpu" and len(values) > 1:
                raise ValueError(f"the CPU runs disagree on env.{field}: {', '.join(values)}")
            if values:
                text = latex_escape(", ".join(values))
                if field == "hardware":  # a model number such as i7-1360P: no line break after its hyphen
                    text = " ".join(rf"\mbox{{{word}}}" if "-" in word else word for word in text.split(" "))
                numbers.add(prefix + name, text, f"env:{device}|{field}")
    kinds, devices = Counter(run.kind for run in runs), Counter(run.device for run in runs)
    # the CPU runs that record every field of ENV_FIELDS: older runs (R0, R1) lack the library versions and the commit
    full = sum(run.device == "cpu" and all(_env_value(run.result, field) for field in ENV_FIELDS) for run in runs)
    for name, kind, total in (("nRunsAll", "all", len(runs)), ("nRunsCpu", "cpu", devices["cpu"]),
                              ("nRunsGpu", "cuda", devices["cuda"]), ("nRunsRone", "r1", kinds["r1"]),
                              ("nRunsRtwo", "r2", kinds["r2"]), ("nRunsPhaseTwo", "phase2_cpu", kinds["phase2_cpu"]),
                              ("nRunsPhaseTwoGpu", "phase2_gpu", kinds["phase2_gpu"]),
                              ("nRunsEnvFull", "env_full", full)):
        numbers.add(name, count(total), f"runs:{kind}")
    for device, infix in (("cpu", ""), ("cuda", "Gpu")):
        seconds = [run.result["seconds"] for run in runs if run.device == device and run.result.get("seconds")]
        if seconds:
            numbers.add(f"runMinutes{infix}Min", count(min(seconds) / 60), f"minutes:{device}|min")
            numbers.add(f"runMinutes{infix}Max", count(max(seconds) / 60), f"minutes:{device}|max")
            if device == "cuda":
                numbers.add("runHoursGpuTotal", f"{sum(seconds) / 3600:.1f}", "hours:cuda|total")


#: The authors' configuration files of BiRNN-Attn and BiRNN-HateXplain: their ``vocab_size`` is the size of the GloVe
#: vocabulary of the run that saved them.
ORIGINAL_VOCAB_FILE = paths.third_party_dir() / "best_model_json" / "bestModel_birnnatt.json"
ORIGINAL_HX_VOCAB_FILE = paths.third_party_dir() / "best_model_json" / "bestModel_birnnscrat.json"


def _vocab_numbers(numbers: Numbers, results_dir: Path) -> None:
    """The size of our GloVe vocabulary, which every archived word run trained on HateXplain records in its
    ``davidson_eval.json`` (``data.vocab.size``, rebuilt from its training split; they must agree), against the
    original's (``ORIGINAL_VOCAB_FILE``), the difference, and the size that the authors' BiRNN-HateXplain file records
    (``ORIGINAL_HX_VOCAB_FILE``): theirs varied between their runs."""
    results_dir, sizes = Path(results_dir), set()
    for path in sorted(results_dir.glob("**/davidson_eval.json"), key=lambda p: p.relative_to(results_dir).as_posix()):
        relative = path.relative_to(results_dir).as_posix()
        try:
            record = json.loads(path.read_text(encoding="utf8"))
        except ValueError as err:
            raise ValueError(f"{relative}: no valid JSON ({err})") from None
        vocab = ((record.get("data") if isinstance(record, dict) else None) or {}).get("vocab") or {}
        if vocab.get("dataset") == "hatexplain":
            try:
                sizes.add(int(vocab["size"]))
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"{relative}: data.vocab.size {vocab.get('size')!r} is no number") from None
    if len(sizes) != 1:
        raise ValueError(f"the davidson_eval.json of the word runs trained on HateXplain record {len(sizes)} "
                         f"vocabulary sizes ({', '.join(map(str, sorted(sizes))) or 'none'}), not one")
    ours, original = sizes.pop(), int(json.loads(ORIGINAL_VOCAB_FILE.read_text(encoding="utf8"))["vocab_size"])
    original_hx = int(json.loads(ORIGINAL_HX_VOCAB_FILE.read_text(encoding="utf8"))["vocab_size"])
    numbers.add("vocabOurs", count(ours), "vocab:ours")
    numbers.add("vocabOriginal", count(original), "vocab:original")
    numbers.add("vocabGap", count(original - ours), "vocab:gap")
    numbers.add("vocabOriginalHx", count(original_hx), "vocab:original_hx")


#: The per-tweet Davidson files read: those of the three-class BiRNN-Attn runs, trained on HateXplain (the
#: cross-domain model) and on Davidson (the in-domain one), as their ``result.json`` configuration names them.
PREDICTION_GROUPS = {"hatexplain": "BirnnAttn", "davidson": "InBirnnAttn"}


def _davidson_prediction_numbers(numbers: Numbers, results_dir: Path,
                                 results: Sequence[tuple[Path, dict]]) -> None:
    """Comprehensiveness on Davidson-test by predicted class: comprehensiveness is taken for the class that a model
    predicts, so a model that calls many toxic tweets normal also explains them as normal. For each group of
    ``PREDICTION_GROUPS``, the mean over its runs of the share of the toxic tweets (labelled hate speech or offensive)
    predicted normal (``davPred<group>NormalShare``), and of their mean comprehensiveness drop when predicted normal
    and when predicted offensive (``...NormalComp``, ``...OffensiveComp``), from each run's
    ``crossdata.CROSS_PREDICTIONS`` (its labels and probabilities index ``LABELS[3]``; the predicted class is the
    argmax). ``ValueError`` for a group without runs, a run without that file, or a toxic tweet without its
    comprehensiveness."""
    labels, values = LABELS[3], {}
    for path, result in results:
        config = (result.get("config") if isinstance(result, dict) else None) or {}
        trained_on = config.get("dataset") or "hatexplain"
        if config.get("variant") != "birnn_attn" or config.get("num_classes") != 3 or trained_on not in \
                PREDICTION_GROUPS:
            continue
        run_dir = Path(results_dir) / path.parent
        file = attention_stats.run_file(run_dir, crossdata.CROSS_PREDICTIONS)
        if file is None:
            raise ValueError(f"{path.parent.as_posix()}: no {crossdata.CROSS_PREDICTIONS} (the archived run must "
                             "keep its Davidson predictions)")
        toxic = [record for record in paired.read_jsonl(file) if labels[record["label"]] != "normal"]
        if not toxic or any("comprehensiveness_drop" not in record for record in toxic):
            raise ValueError(f"{path.parent.as_posix()}: toxic tweets without their comprehensiveness in "
                             f"{file.name}")
        predicted = [labels[int(np.argmax(record["probs"]))] for record in toxic]
        per_run = values.setdefault(trained_on, {"NormalShare": [], "NormalComp": [], "OffensiveComp": []})
        per_run["NormalShare"].append(predicted.count("normal") / len(toxic))
        for label in ("normal", "offensive"):
            drops = [record["comprehensiveness_drop"] for record, guess in zip(toxic, predicted) if guess == label]
            if drops:
                per_run[label.capitalize() + "Comp"].append(sum(drops) / len(drops))
    for trained_on, group in PREDICTION_GROUPS.items():
        if trained_on not in values:
            raise ValueError(f"no archived three-class BiRNN-Attn run trained on {trained_on} with Davidson "
                             "predictions")
        for quantity, means in values[trained_on].items():
            if not means:
                continue
            mean = sum(means) / len(means)
            part, kind = ("normal", "share") if quantity == "NormalShare" else (quantity[:-4].lower(), "comp")
            numbers.add(f"davPred{group}{quantity}", f"{100 * mean:.1f}\\%" if kind == "share" else f3(mean),
                        f"davpred:{trained_on}|{part}|{kind}")


#: The released file of Davidson et al. (2017), pinned by ``hxrepro.data.davidson.SHA256``: its tweets, their majority
#: labels, and the tweets whose word-cache tokens hold ``rt`` and ``<url>`` (design spec section 12.1, counted before
#: any run). The data tests of tests/test_report_tables.py count each again in the file and in its word cache.
DAVIDSON_TWEETS = 24783
DAVIDSON_HATE, DAVIDSON_OFFENSIVE, DAVIDSON_NORMAL = 1430, 19190, 4163
DAVIDSON_RT, DAVIDSON_URL = 7159, 2940
#: HateXplain's official split (its ``post_id_divisions.json``), and its posts whose preprocessed tokens (the word
#: cache) are those of a post of another split: test posts with a copy in train, validation posts with one in train,
#: test posts with one in validation (docs/reproduction_log.md, 2026-11-21). The data tests count each again.
HATEXPLAIN_TRAIN, HATEXPLAIN_VAL, HATEXPLAIN_TEST = 15383, 1922, 1924
HATEXPLAIN_TEST_IN_TRAIN, HATEXPLAIN_VAL_IN_TRAIN, HATEXPLAIN_TEST_IN_VAL = 6, 3, 1


CONSTANTS = (("reproTolerance", "report.TOLERANCE", report.TOLERANCE, "lam"),
             ("nResamples", "paired.N_RESAMPLES", paired.N_RESAMPLES, "int"),
             ("bootSeed", "paired.SEED", paired.SEED, "int"),
             ("decisionMargin", "paired.MARGIN", paired.MARGIN, "lam"),
             ("decisionSeeds", "analysis_tables.DECISION_SEEDS", analysis_tables.DECISION_SEEDS, "int"),
             ("nDavidsonTest", "analysis_tables.N_DAVIDSON_TEST", analysis_tables.N_DAVIDSON_TEST, "int"),
             ("nNoRtUrl", "analysis_tables.N_NO_RT_URL", analysis_tables.N_NO_RT_URL, "int"),
             ("nNearDup", "analysis_tables.N_NEAR_DUPLICATES", analysis_tables.N_NEAR_DUPLICATES, "int"),
             ("davidsonTweets", "report_tables.DAVIDSON_TWEETS", DAVIDSON_TWEETS, "int"),
             ("davidsonHate", "report_tables.DAVIDSON_HATE", DAVIDSON_HATE, "int"),
             ("davidsonOffensive", "report_tables.DAVIDSON_OFFENSIVE", DAVIDSON_OFFENSIVE, "int"),
             ("davidsonNormal", "report_tables.DAVIDSON_NORMAL", DAVIDSON_NORMAL, "int"),
             ("nHxTrain", "report_tables.HATEXPLAIN_TRAIN", HATEXPLAIN_TRAIN, "int"),
             ("nHxVal", "report_tables.HATEXPLAIN_VAL", HATEXPLAIN_VAL, "int"),
             ("nHxTest", "report_tables.HATEXPLAIN_TEST", HATEXPLAIN_TEST, "int"),
             ("nHxTestInTrain", "report_tables.HATEXPLAIN_TEST_IN_TRAIN", HATEXPLAIN_TEST_IN_TRAIN, "int"),
             ("nHxValInTrain", "report_tables.HATEXPLAIN_VAL_IN_TRAIN", HATEXPLAIN_VAL_IN_TRAIN, "int"),
             ("nHxTestInVal", "report_tables.HATEXPLAIN_TEST_IN_VAL", HATEXPLAIN_TEST_IN_VAL, "int"))
#: Shares of the Davidson file's tweets, in percent with one decimal: (macro, constant, its value).
DAVIDSON_SHARES = (("davidsonShareHate", "DAVIDSON_HATE", DAVIDSON_HATE),
                   ("davidsonShareOffensive", "DAVIDSON_OFFENSIVE", DAVIDSON_OFFENSIVE),
                   ("davidsonShareNormal", "DAVIDSON_NORMAL", DAVIDSON_NORMAL),
                   ("davidsonShareRt", "DAVIDSON_RT", DAVIDSON_RT), ("davidsonShareUrl", "DAVIDSON_URL", DAVIDSON_URL))


def percent(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}\\%"


# --- tables ----------------------------------------------------------------------------------------------------------

def _row(cells: Iterable[str], key: str) -> str:
    return " & ".join(cells) + f" \\\\ % {key}"


def _msd(mean: float, deviation: float) -> str:
    """A mean with its compact standard deviation: ``\\msd{mean}{sd}``, which the report typesets inline or stacked."""
    return f"\\msd{{{f3(mean)}}}{{{sd(deviation)}}}"


def _cell(table: Csv, row: Mapping[str, str] | None) -> str:
    """A mean with its compact standard deviation (``_msd``); the mean alone for one run; a dash without a value."""
    if row is None:
        return DASH
    value = number(table, row, "value")
    if value is None:
        return DASH
    deviation = number(table, row, "std")
    n = number(table, row, "n")
    if deviation is None or n is None or n < 2:
        return f3(value)
    return _msd(value, deviation)


def _ci(table: Csv, row: Mapping[str, str] | None, fmt: Callable[[float], str] = s3) -> str:
    """The interval of a contrast row, marked ``\\welch`` when it is Welch's; a dash without one."""
    ends = None if row is None else interval(table, row)
    if ends is None:
        return DASH
    return f"[{fmt(ends[0])}, {fmt(ends[1])}]" + ("\\welch" if row["ci"] == "welch" else "")


def _diff(table: Csv, row: Mapping[str, str] | None, fmt: Callable[[float], str] = s3) -> str:
    value = None if row is None else number(table, row, "value")
    return DASH if value is None else fmt(value)


def _plain(table: Csv, row: Mapping[str, str] | None) -> str:
    value = None if row is None else number(table, row, "value")
    return DASH if value is None else f3(value)


def _tabular(spec: str, lines: Sequence[str]) -> str:
    return "\n".join([f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *lines, "\\bottomrule", "\\end{tabular}"]) + "\n"


def _code(name: str) -> str:
    return f"\\code{{{latex_escape(name)}}}"


def _arm_label(arm: str) -> str:
    return r"no supervision ($\lambda = 0$)" if arm == UNSUPERVISED else _code(arm)


def _family_title(variant: str, columns: int, what: str = "") -> str:
    return f"\\multicolumn{{{columns}}}{{@{{}}l}}{{\\textbf{{{MODEL_LABELS[variant]}}}{what}}} \\\\"


def _lambda_star(table: Csv, variant: str) -> dict[str, float | None]:
    stars = {}
    for arm in selection.LAMBDA_ARMS:
        rows = select(table, section="lambda_selection", variant=variant, arm=arm, metric="lambda_star")
        stars[arm] = number(table, rows[0], "value") if len(rows) == 1 else None
    return stars


def option2_main(table: Csv, variant: str) -> str:
    """The main comparison (lambda 100) beside the conditional block (each arm at its lambda*), with the decision."""
    if not has_values(table, section="main", variant=variant):
        return pending_float(f"Option 2 main comparison of {MODEL_LABELS[variant]}")
    stars = _lambda_star(table, variant)
    conditional = has_values(table, section="conditional", variant=variant)
    star_text = (f"{_code('as_run')} {lam(stars['as_run'])}, {_code('proposed')} {lam(stars['proposed'])}"
                 if conditional and None not in stars.values() else "not run")
    lines = [_family_title(variant, 10),
             r" & & \multicolumn{4}{c}{Main comparison, $\lambda = 100$} & "
             f"\\multicolumn{{4}}{{c}}{{Secondary: each arm at its $\\lambda^*$ ({star_text})}} \\\\",
             r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
             f"Metric & C & {_code('as_run')} & {_code('proposed')} & $\\Delta$ & 95\\% CI & {_code('as_run')} & "
             f"{_code('proposed')} & $\\Delta$ & 95\\% CI \\\\",
             r"\midrule"]
    for metric, classes in MAIN_METRICS:
        cells = [METRIC_LABELS[metric], str(classes)]
        for section, contrast in (("main", "proposed-as_run"), ("conditional", "conditional")):
            if section == "conditional" and not conditional:
                cells += [DASH] * 4
                continue
            arms = [one(table, section=section, variant=variant, arm=arm, metric=metric)
                    for arm in ("as_run", "proposed")]
            row = one(table, section=section, variant=variant, contrast=contrast, metric=metric)
            cells += [_cell(table, arms[0]), _cell(table, arms[1]), _diff(table, row), _ci(table, row)]
        lines.append(_row(cells, metric))
    decisions = []
    for section, contrast in (("main", "proposed-as_run"), ("conditional", "conditional")):
        rows = select(table, section=section, variant=variant, contrast=contrast, metric="verdict")
        if section == "main" and len(rows) != 1:
            raise ValueError(f"{table.name}: {len(rows)} decision rows of the main comparison of {variant}")
        if len(rows) == 1 and rows[0]["verdict"]:
            word, outcome = _decision(table, rows[0])
            # only the main comparison is the registered one: the secondary cell says whether the same rule holds
            decisions.append(f"{word} (rule {outcome})" if section == "main" else f"rule {outcome} (secondary)")
        else:
            decisions.append(DASH)
    lines += [r"\midrule",
              f"\\multicolumn{{2}}{{@{{}}l}}{{Decision rule}} & \\multicolumn{{4}}{{l}}{{{decisions[0]}}} & "
              f"\\multicolumn{{4}}{{l}}{{{decisions[1]}}} \\\\ % verdict"]
    return _tabular("@{}l c cccc cccc@{}", lines)


class Comparison(NamedTuple):
    """A difference of the sensitivity analysis, b - a: the infix of its macros, its column head, the CSV and section
    of its rows, its contrast row, the arms of its two sides, the metrics it covers, and whether the decision rule of
    spec section 4.4 applies to it (the two comparisons of Option 2)."""

    key: str
    head: str
    csv: str
    section: str
    contrast: str
    side_a: str
    side_b: str
    metrics: tuple[str, ...]
    rule: bool


#: The metrics of the sensitivity analysis: those of the decision rule and of the explanations, the GMB of the
#: two-class models, then the transfer to Davidson (the three-class models, on all of Davidson-test and on its subset
#: without retweet markers and links, and the two-class models).
SENSITIVITY_METRICS = ("macro_f1", "token_f1", "auprc", "iou_f1", "comprehensiveness", "sufficiency",
                       *report.BIAS_METRICS, "davidson_macro_f1", "davidson_macro_f1_no_rt_url",
                       "davidson_binary_macro_f1")
#: The simple effects of the 2x2 design, each repair at each level of the other, with their column heads.
SIMPLE_EFFECTS = {"b1_at_tau1": r"at $\tau = 1$", "b1_at_tau0.2": r"at $\tau = 0.2$",
                  "b2_with_faithful": "original loss", "b2_with_ce": "CE loss"}
_EFFECT_WEIGHTS = {key: weights for key, (_, _, weights) in zip(analysis_tables.EFFECT_KEYS, analysis_tables.EFFECTS)}


def _simple_effect(key: str) -> Comparison:
    """The simple effect ``key`` of the 2x2 design: its arm of weight 1 in ``analysis_tables.EFFECTS`` minus its arm of
    weight -1, on the metrics of the 2x2 table."""
    weights = _EFFECT_WEIGHTS[key]
    return Comparison("Eff" + EFFECT_NAMES[key], SIMPLE_EFFECTS[key], OPTION2, "2x2", key,
                      min(weights, key=weights.get), max(weights, key=weights.get), EFFECT_METRICS, False)


#: The differences of the sensitivity analysis (rulings R-P52 and R-P61): the two comparisons of Option 2, the
#: lambda-0 ablation and the simple effects of the 2x2 design. Spec section 4.4 registers none of their intervals but
#: the paired bootstrap of the main comparison's decision metrics. Macro-F1 of the two Option 2 comparisons carries four
#: decimals (``FINE_METRICS``), since its lower end is compared with the margin -``paired.MARGIN``.
SENSITIVITY = (
    Comparison("Main", r"main, $\lambda = 100$", OPTION2, "main", "proposed-as_run", "as_run", "proposed",
               SENSITIVITY_METRICS, True),
    Comparison("Cond", r"secondary, $\lambda^*$", OPTION2, "conditional", "conditional", "as_run", "proposed",
               SENSITIVITY_METRICS, True),
    Comparison("Abl", r"$\lambda = 100$ vs.\ 0", ABLATION, "ablation", "as_run-unsupervised", UNSUPERVISED, "as_run",
               SENSITIVITY_METRICS, False),
    *(_simple_effect(key) for key in SIMPLE_EFFECTS))
#: The heads above the columns of ``SENSITIVITY``: (number of columns, head).
SENSITIVITY_GROUPS = ((2, r"Option 2: \code{proposed} $-$ \code{as\_run}"), (1, "Ablation"),
                      (2, "Effect of B1 (the CE loss)"), (2, r"Effect of B2 ($\tau = 0.2$)"))
FINE_METRICS = {"macro_f1"}
#: Where an archived run keeps each score that the seed-paired intervals read: (file, key path).
RUN_SCORES = {"macro_f1": (report.RESULT_FILE, ("test", "macro_f1")),
              **{metric: (report.ERASER_FILE, ("summary", metric)) for metric in report.ERASER_METRICS},
              **{metric: (report.BIAS_FILE, ("gmb", key)) for metric, key in report.GMB_KEYS.items()},
              "davidson_macro_f1": (crossdata.CROSS_FILE, ("three_class", "performance", "macro_f1")),
              "davidson_binary_macro_f1": (crossdata.CROSS_FILE, ("binary", "performance", "macro_f1"))}
#: The score that no run file keeps: a three-class run's macro-F1 on the registered subset of Davidson-test without
#: retweet markers and links, from its per-tweet Davidson file (``crossdata.CROSS_PREDICTIONS``) and the committed ids
#: of the subset (``analysis_tables.no_rt_url_ids``; ``analysis_tables.subset_macro_f1``), as ``hx table`` scores it
#: with the subset counted in the Davidson word cache, which this script does not read.
SUBSET_SCORE = "davidson_macro_f1_no_rt_url"


def _format(comparison: Comparison, metric: str) -> str:
    return "s4" if comparison.rule and metric in FINE_METRICS else "s3"


def welch_interval(a: tuple[float | None, float | None, float | None],
                   b: tuple[float | None, float | None, float | None]) -> tuple[float, float, float] | None:
    """``b - a`` and Welch's 95% t-interval of it over the seeds, from each side's (mean, sample standard deviation
    (ddof 1), seed count), with the Welch-Satterthwaite degrees of freedom: the interval that
    ``scipy.stats.ttest_ind(..., equal_var=False)`` gives on the seeds' own values (``report.welch_interval``, which
    ``hx table`` uses for the metrics it does not resample). Unlike the paired bootstrap, it counts the variation
    between training seeds; it takes the two sides' seeds as independent samples. None when a side has fewer than two
    seeds or neither side has any spread."""
    sides = []
    for mean, deviation, n in (a, b):
        if mean is None or deviation is None or n is None or n < 2:
            return None
        sides.append((mean, deviation * deviation / n, n))
    (mean_a, var_a, n_a), (mean_b, var_b, n_b) = sides
    total = var_a + var_b
    if total == 0:
        return None
    dof = total * total / (var_a * var_a / (n_a - 1) + var_b * var_b / (n_b - 1))
    half = float(stats.t.ppf(0.975, dof)) * math.sqrt(total)
    return mean_b - mean_a, mean_b - mean_a - half, mean_b - mean_a + half


def seed_paired_interval(a: Mapping[int, float], b: Mapping[int, float]) -> tuple[float, float, float] | None:
    """``b - a`` and its seed-paired 95% t-interval, from each side's scores by seed: the mean of the differences
    b_s - a_s, plus or minus t(0.975, n - 1) times their standard error, the interval that
    ``scipy.stats.ttest_rel(b, a)`` gives. The arms of a comparison share their seeds (the same seed gives them the same
    initial weights and order of training batches: ``scripts/check_seed_pairing.py`` checks it for every comparison and
    writes its verdicts into ``results/seed_pairing.md``), so the pairing takes out what a seed does to both sides,
    which Welch's interval leaves in; with three seeds it has two degrees of freedom. None for fewer than
    two seeds or differences that do not vary; ``ValueError`` naming both seed sets when the sides hold other seeds,
    which no pairing by seed can match."""
    seeds = sorted(a)
    if sorted(b) != seeds:
        raise ValueError(f"the seed-paired interval pairs the runs of one seed, but the two sides hold the seeds "
                         f"{', '.join(map(str, seeds)) or 'none'} and {', '.join(map(str, sorted(b))) or 'none'}")
    if len(seeds) < 2:
        return None
    differences = np.array([b[seed] - a[seed] for seed in seeds])
    spread = float(np.std(differences, ddof=1))
    if spread == 0:
        return None
    mean = float(differences.mean())
    half = float(stats.t.ppf(0.975, len(seeds) - 1)) * spread / math.sqrt(len(seeds))
    return mean, mean - half, mean + half


def pending_seeds(variant: str, a: Mapping[int, float], b: Mapping[int, float]) -> bool:
    """Whether a seed-paired interval of ``variant`` waits for a GPU stage: the variant is one of ``GPU_VARIANTS`` and
    one side's seeds are a strict subset of the other's. That is a partial GPU outcome: ``opt2_bert_best`` missing
    while one arm keeps lambda* = 100 (the conditional block then pairs that arm's seeds of R2 with the other arm's
    lone seed-42 grid run), or a stage cut short after some of its seeds. Such a comparison gets no seed-paired
    interval (a dash) until the stage is in; seed sets that are not nested, and unequal ones of another variant, go to
    ``seed_paired_interval``, which refuses them."""
    return variant in GPU_VARIANTS and (set(a) < set(b) or set(b) < set(a))


def _side_stats(table: Csv, row: Mapping[str, str]) -> tuple[float | None, float | None, float | None]:
    """The mean, standard deviation and number of runs of an arm's row of a long-format CSV."""
    return number(table, row, "value"), number(table, row, "std"), number(table, row, "n")


def _archived_runs(results_dir: Path) -> dict:
    """The archived runs of ``results_dir`` by group, as ``hx table`` groups the runs of its roots: its
    ``analysis_tables.collect`` over each block of ``BLOCKS`` that the folder holds."""
    roots = [Path(results_dir) / block for block in BLOCKS if (Path(results_dir) / block).is_dir()]
    return analysis_tables.collect(roots)


def _run_score(run: analysis_tables.Run, metric: str) -> float | None:
    """The score ``metric`` of ``run``: from its own files (``RUN_SCORES``), or its score on the subset
    (``SUBSET_SCORE``) from its per-tweet Davidson file; None when it lacks it."""
    if metric == SUBSET_SCORE:
        if metric not in run.memo:  # once per run: the comparisons that pair it share it
            run.memo[metric] = analysis_tables.subset_macro_f1(run, analysis_tables.no_rt_url_ids())
        return run.memo[metric]
    name, keys = RUN_SCORES[metric]
    value = run.result if name == report.RESULT_FILE else run.json(name)
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _score_file(metric: str) -> str:
    """The file of a run that gives its score ``metric``."""
    return crossdata.CROSS_PREDICTIONS if metric == SUBSET_SCORE else RUN_SCORES[metric][0]


def _seed_scores(table: Csv, row: Mapping[str, str], runs: Mapping, metric: str) -> dict[int, float] | None:
    """The score ``metric`` of each archived run of the arm whose row of ``table`` is ``row``, by seed; None for a row
    without a value or a metric that no run gives. ``ValueError`` when a run lacks the score, or when the scores do
    not give the row's mean, standard deviation and number of runs: the archive and the tables must hold the same
    runs."""
    if (metric not in RUN_SCORES and metric != SUBSET_SCORE) or number(table, row, "value") is None:
        return None
    group = analysis_tables.Group(row["variant"], row["arm"], float(row["att_lambda"]), int(float(row["num_classes"])),
                                  row["trained_on"] or "hatexplain")
    scores = {}
    for run in runs.get(group, []):
        score = _run_score(run, metric)
        if score is None:
            raise ValueError(f"{run.path.parent.name}/{run.path.name}: no {metric} in its {_score_file(metric)}")
        scores[run.cfg.seed] = score
    mean, deviation, n = _side_stats(table, row)
    values = list(scores.values())
    same = len(values) == n and math.isclose(float(np.mean(values)), mean, rel_tol=0.0,
                                             abs_tol=analysis_tables.TOLERANCE)
    if same and n >= 2 and deviation is not None:
        same = math.isclose(float(np.std(values, ddof=1)), deviation, rel_tol=0.0, abs_tol=analysis_tables.TOLERANCE)
    if not same:
        runs_text = "the row holds no number of runs" if n is None else f"{n:g}"
        raise ValueError(f"{table.name}: the {len(values)} archived runs of {_describe(_key(table, row))} (seeds "
                         f"{', '.join(map(str, sorted(scores))) or 'none'}) do not give its mean, standard deviation "
                         f"and number of runs ({runs_text}): the archive and the tables must hold the same runs")
    return scores


class Sensitivity(NamedTuple):
    """One metric of one ``Comparison``: its contrast row (the difference and the interval of the main tables), and its
    Welch and seed-paired intervals over the seeds, each (b - a, lo, hi) or None."""

    table: Csv
    row: dict[str, str]
    welch: tuple[float, float, float] | None
    seed: tuple[float, float, float] | None


def _sensitivity(tables: Mapping[str, Csv], runs: Mapping, variant: str,
                 comparison: Comparison) -> dict[str, Sensitivity]:
    """Each metric of ``comparison`` for ``variant``, by metric; empty for a comparison without runs. A side whose
    seeds wait for a GPU stage (``pending_seeds``) leaves the metric without a seed-paired interval."""
    table = tables[comparison.csv]
    if not has_values(table, section=comparison.section, variant=variant):
        return {}
    results = {}
    for metric in comparison.metrics:
        a, b = (one(table, section=comparison.section, variant=variant, arm=arm, metric=metric)
                for arm in (comparison.side_a, comparison.side_b))
        scores = [_seed_scores(table, row, runs, metric) for row in (a, b)]
        try:
            seed = (None if None in scores or pending_seeds(variant, *scores)
                    else seed_paired_interval(*scores))
        except ValueError as err:  # arms of other seeds: name the comparison
            raise ValueError(f"{table.name}: {comparison.contrast} of {variant} ({comparison.side_b} - "
                             f"{comparison.side_a}), {metric}: {err}") from None
        results[metric] = Sensitivity(
            table, one(table, section=comparison.section, variant=variant, contrast=comparison.contrast,
                       metric=metric),
            welch_interval(_side_stats(table, a), _side_stats(table, b)), seed)
    return results


#: The two kinds of interval over the seeds: (``Sensitivity``'s field, the word of their macros, their source, the
#: source of the decision rule on them).
SEED_KINDS = (("welch", "Welch", "welch", "welchrule"), ("seed", "Seed", "seedpaired", "seedrule"))


def _intervals(results: Mapping[str, Sensitivity], kind: str) -> dict[str, tuple[float, float, float]]:
    return {metric: getattr(result, kind) for metric, result in results.items() if getattr(result, kind) is not None}


def _rule(intervals: Mapping[str, tuple[float, float, float]]) -> tuple[str, str] | None:
    """Spec section 4.4's rule applied to ``intervals`` (a sensitivity analysis, not the registered outcome): its label
    and outcome through ``paired``'s functions and constants; None without an interval of every decision metric."""
    if not all(metric in intervals for metric in paired.DECISION_METRICS):
        return None
    given = {metric: dict(zip(("diff", "lo", "hi"), intervals[metric])) for metric in paired.DECISION_METRICS}
    return VERDICT_WORDS[paired.verdict(given)], "met" if paired.reason(given) == paired.MET else "not met"


def _sensitivity_numbers(numbers: Numbers, tables: Mapping[str, Csv], runs: Mapping, key: str, variant: str) -> None:
    """The intervals of the sensitivity analysis, ``<key><comparison><metric><Welch|Seed><Lo|Hi>``, and for the two
    Option 2 comparisons the rule applied to each kind (``...<Welch|Seed>Verdict``, ``...Outcome``)."""
    for comparison in SENSITIVITY:
        results = _sensitivity(tables, runs, variant, comparison)
        where = (f"{comparison.csv}|{comparison.section}|{comparison.contrast}|{variant}|{comparison.side_a}|"
                 f"{comparison.side_b}")
        for kind, word, source, rule_source in SEED_KINDS:
            intervals = _intervals(results, kind)
            for metric, (_, lo, hi) in intervals.items():
                fmt = _format(comparison, metric)
                for end, value in (("lo", lo), ("hi", hi)):
                    numbers.add(f"{key}{comparison.key}{METRIC_NAMES[metric]}{word}{end.capitalize()}",
                                FORMATS[fmt](value), f"{source}:{where}|{metric}|{end}|{fmt}")
            rule = _rule(intervals) if comparison.rule else None
            if rule is not None:
                numbers.add(f"{key}{comparison.key}{word}Verdict", rule[0], f"{rule_source}:{where}|verdict")
                numbers.add(f"{key}{comparison.key}{word}Outcome", rule[1], f"{rule_source}:{where}|outcome")


#: The rows of each metric of the sensitivity table: the difference, then its three intervals.
SENSITIVITY_ROWS = {"diff": r"$\Delta$", "main": "Main tables", "welch": "Welch", "seed": "Seed-paired"}


def _rule_cell(tables: Mapping[str, Csv], results: Mapping[str, Sensitivity], variant: str, comparison: Comparison,
               kind: str) -> str:
    """Whether the decision rule is met on the ``kind`` of interval of ``comparison`` (the main tables' is its
    decision row's outcome); a dash for a comparison without a rule or without runs."""
    if not comparison.rule or not results:
        return DASH
    if kind == "main":
        table = tables[comparison.csv]
        rows = select(table, section=comparison.section, variant=variant, contrast=comparison.contrast,
                      metric="verdict")
        return _decision(table, rows[0])[1] if len(rows) == 1 and rows[0]["verdict"] else DASH
    rule = _rule(_intervals(results, kind))
    return DASH if rule is None else rule[1]


def sensitivity_table(tables: Mapping[str, Csv], runs: Mapping, variant: str) -> str:
    """The sensitivity analysis, one column per difference of ``SENSITIVITY``: for each metric its Δ (of the unrounded
    means) and three intervals, that of the main tables (Tables V, VII and VIII: the paired bootstrap, or Welch where
    the bootstrap does not recompute the metric), Welch's over the seeds and the seed-paired one; then the decision rule
    on each kind of interval, for the two comparisons of Option 2. A cell of a metric that a comparison does not cover,
    of a comparison without runs, or of an interval that its runs do not give (one seed, no spread, seeds that wait
    for a GPU stage: ``pending_seeds``), is a dash."""
    if not has_values(tables[OPTION2], section="main", variant=variant):
        return pending_float(f"Welch and seed-paired intervals of {MODEL_LABELS[variant]}")
    results = {comparison.key: _sensitivity(tables, runs, variant, comparison) for comparison in SENSITIVITY}
    heads, rules, start = [], [], 3
    for span, head in SENSITIVITY_GROUPS:
        heads.append(f"\\multicolumn{{{span}}}{{c}}{{{head}}}")
        rules.append(f"\\cmidrule(lr){{{start}-{start + span - 1}}}")
        start += span
    lines = [_family_title(variant, 2 + len(SENSITIVITY)), " & & " + " & ".join(heads) + " \\\\", "".join(rules),
             "Metric & Interval & " + " & ".join(comparison.head for comparison in SENSITIVITY) + " \\\\", r"\midrule"]
    for index, metric in enumerate(SENSITIVITY_METRICS):
        if index:
            lines.append(r"\addlinespace")
        for kind, label in SENSITIVITY_ROWS.items():
            cells = [METRIC_LABELS[metric] if kind == "diff" else "", label]
            for comparison in SENSITIVITY:
                result, fmt = results[comparison.key].get(metric), FORMATS[_format(comparison, metric)]
                if result is None:
                    cells.append(DASH)
                elif kind == "diff":
                    cells.append(_diff(result.table, result.row, fmt))
                elif kind == "main":
                    cells.append(_ci(result.table, result.row, fmt))
                else:
                    ends = getattr(result, kind)
                    cells.append(DASH if ends is None else f"[{fmt(ends[1])}, {fmt(ends[2])}]")
            lines.append(_row(cells, f"{metric}:{kind}"))
    lines.append(r"\midrule")
    for kind in ("main", "welch", "seed"):
        cells = ["Decision rule" if kind == "main" else "", SENSITIVITY_ROWS[kind]]
        cells += [_rule_cell(tables, results[comparison.key], variant, comparison, kind) for comparison in SENSITIVITY]
        lines.append(_row(cells, f"rule:{kind}"))
    columns = " ".join("c" * span for span, _ in SENSITIVITY_GROUPS)
    return _tabular(f"@{{}}ll {columns}@{{}}", lines)


def option2_2x2(table: Csv, variant: str) -> str:
    """The four arms at lambda 100, then the effects of B1, B2 and their interaction with paired intervals."""
    if not has_values(table, section="2x2", variant=variant):
        return pending_float(f"Option 2 two-by-two design of {MODEL_LABELS[variant]}")
    arms = [_family_title(variant, 11, r", the four arms ($\lambda = 100$)"),
            "Arm & Loss & $\\tau$ & " + " & ".join(METRIC_LABELS[metric] for metric in ARM_METRICS) + " \\\\",
            r"\midrule"]
    for arm in ARMS:
        settings = selection.ARMS[arm]
        cells = [_code(arm), LOSS_LABELS[str(settings["att_loss"])], lam(float(settings["tau"]))]
        cells += [_cell(table, one(table, section="2x2", variant=variant, arm=arm, metric=metric))
                  for metric in ARM_METRICS]
        arms.append(_row(cells, f"arm:{arm}"))
    effects = ["Effect (paired 95\\% CI) & " + " & ".join(METRIC_LABELS[metric] for metric in EFFECT_METRICS) + " \\\\",
               r"\midrule"]
    for effect in analysis_tables.EFFECT_KEYS:
        cells = [EFFECT_LABELS[effect]]
        for metric in EFFECT_METRICS:
            row = one(table, section="2x2", variant=variant, contrast=effect, metric=metric)
            cells.append(f"\\dci{{{_diff(table, row)}}}{{{_ci(table, row)}}}")
        effects.append(_row(cells, f"effect:{effect}"))
    return (_tabular("@{}l c c cccccccc@{}", arms) + "\\par\\medskip\n"
            + _tabular("@{}l ccccc@{}", effects))


def lambda_grid(table: Csv, variant: str) -> str:
    """The seed-42 runs of the lambda grid: the val macro-F1 that chooses lambda* (starred) and test scores."""
    if not has_values(table, section="lambda_sensitivity", variant=variant):
        return pending_float(f"the lambda grid of {MODEL_LABELS[variant]}")
    stars = _lambda_star(table, variant)
    # the split of each column above its metric (GRID_METRICS' order): validation, HateXplain-test, Davidson-test
    lines = [_family_title(variant, 9),
             r" & & Val & \multicolumn{5}{c}{HateXplain-test} & Dav. \\",
             r"\cmidrule(lr){3-3}\cmidrule(lr){4-8}\cmidrule(lr){9-9}",
             "Arm & $\\lambda$ & Macro F1 & Macro F1 & Token F1 & AUPRC & Comp. & Suff.$\\downarrow$ & Macro F1 \\\\",
             r"\midrule"]
    for arm in selection.LAMBDA_ARMS:
        for value in selection.GRID:
            cells = [_code(arm), lam(value) + ("$^{*}$" if stars[arm] == value else "")]
            if not_run(table, section="lambda_sensitivity", variant=variant, arm=arm, att_lambda=value):
                cells += [DASH] * len(GRID_METRICS)  # a GPU stage of the grid is missing
            else:
                cells += [_plain(table, one(table, section="lambda_sensitivity", variant=variant, arm=arm,
                                            att_lambda=value, metric=metric)) for metric in GRID_METRICS]
            lines.append(_row(cells, f"{arm}:{lam(value)}"))
    return _tabular("@{}l c ccccccc@{}", lines)


def attention_table(table: Csv, variant: str) -> str:
    """The attention statistics of the arms on the toxic test posts, and on the normal ones (means over seeds)."""
    if not has_values(table, section="attention", variant=variant):
        return pending_float(f"attention statistics of {MODEL_LABELS[variant]}")
    lines = [_family_title(variant, 8),
             r" & \multicolumn{5}{c}{Toxic test posts} & \multicolumn{2}{c}{Normal test posts} \\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}",
             r"Arm & $H(a)$ & $H(g)$ & $\mathrm{KL}(g\Vert a)$ & Mass & $\max g$ & $H(a)$ & $\mathrm{KL}(u\Vert a)$ \\",
             r"\midrule"]
    for arm in (*ARMS, UNSUPERVISED):
        cells = [_arm_label(arm)] if arm != UNSUPERVISED else [r"$\lambda = 0$"]
        if not_run(table, section="attention", variant=variant, arm=arm):
            cells += [DASH] * len(ATTENTION_STATS)  # the GPU stage of this arm is missing
        else:
            cells += [_plain(table, one(table, section="attention", variant=variant, arm=arm, metric=stat))
                      for stat in ATTENTION_STATS]
        lines.append(_row(cells, arm))
    return _tabular("@{}l ccccc cc@{}", lines)


def ablation_table(table: Csv, variant: str) -> str:
    """Supervision (as_run, lambda 100) against none (lambda 0), same configuration otherwise."""
    if not has_values(table, section="ablation", variant=variant):
        return pending_float(f"lambda-0 ablation of {MODEL_LABELS[variant]}")
    lines = [_family_title(variant, 6),
             f"Metric & C & $\\lambda = 0$ & {_code('as_run')} & $\\Delta$ & 95\\% CI \\\\", r"\midrule"]
    for metric, classes in MAIN_METRICS:
        row = one(table, section="ablation", variant=variant, contrast="as_run-unsupervised", metric=metric)
        cells = [METRIC_LABELS[metric], str(classes),
                 _cell(table, one(table, section="ablation", variant=variant, arm=UNSUPERVISED, metric=metric)),
                 _cell(table, one(table, section="ablation", variant=variant, arm="as_run", metric=metric)),
                 _diff(table, row), _ci(table, row)]
        lines.append(_row(cells, metric))
    return _tabular("@{}l c cccc@{}", lines)


#: The groups of the Davidson and per-class tables: (key, variant, arm, lambda, data trained on, label).
GROUPS = {
    family: [(baseline, baseline, "", 0.0, "hatexplain", SHORT_LABELS[baseline]),
             *((f"{variant}:{arm}", variant, arm, 0.0 if arm == UNSUPERVISED else MAIN_LAMBDA, "hatexplain",
                f"{SHORT_LABELS[variant]}, " + (r"$\lambda = 0$" if arm == UNSUPERVISED else _code(arm)))
               for arm in (*ARMS, UNSUPERVISED))]
    for family, variant, baseline in (("birnn", "birnn_hatexplain", "birnn_attn"), ("bert", "bert_hatexplain", "bert"))
}
RELEASED_GROUP = (report.RELEASED, report.RELEASED, "", 0.0, "hatexplain", SHORT_LABELS[report.RELEASED])
IN_DOMAIN = {"birnn": ("in_domain:birnn_attn", "birnn_attn", "", 0.0, "davidson", "BiRNN-Attn, in domain"),
             "bert": ("in_domain:bert", "bert", "", 0.0, "davidson", "BERT, in domain")}


def _group_keys(variant: str, arm: str, value: float, trained_on: str) -> dict[str, object]:
    keys: dict[str, object] = {"variant": variant, "arm": arm, "num_classes": 3, "trained_on": trained_on}
    if arm:
        keys["att_lambda"] = value
    return keys


def davidson_table(table: Csv) -> str:
    """Macro-F1 on HateXplain-test and on Davidson-test of the 3-class models, with the subsets and per-class F1."""
    lines = [r" & \multicolumn{4}{c}{Macro F1} & \multicolumn{3}{c}{F1 on Davidson-test} & & "
             r"\multicolumn{2}{c}{Binary (toxic)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){10-11}",
             r"Model (3 classes) & HateXplain-test & Davidson-test & $\Delta$ & Gap & hate & offensive & normal & "
             r"Macro F1, no RT/URL & Macro F1 & AUROC \\",
             r"\midrule"]
    bert_in_domain = has_values(table, section="davidson", variant="bert", trained_on="davidson")
    bert_models = any(has_values(table, section="davidson", **_group_keys(*group[1:5])) for group in GROUPS["bert"])
    for family in FAMILIES:
        groups = GROUPS[family] + ([RELEASED_GROUP] if family == "bert" else [])
        present = [group for group in groups if has_values(table, section="davidson",
                                                            **_group_keys(*group[1:5]))]
        missing = [group for group in groups if group not in present]
        if RELEASED_GROUP in missing or (family != "bert" and missing):  # only a GPU group may be missing
            raise ValueError(f"{table.name}: no Davidson rows for {', '.join(group[0] for group in missing)}")
        if family == "bert" and not bert_models:  # no GPU run yet: one row for them all
            lines.append(pending_row(11, "BERT and BERT-HateXplain on Davidson-test", "bert"))
        for group in groups:
            key, variant, arm, value, trained_on, label = group
            if group in missing:  # its GPU stage is missing
                if bert_models:
                    lines.append(pending_row(11, f"{label} on Davidson-test", key))
                continue
            keys = _group_keys(variant, arm, value, trained_on)

            def row(metric, subset="all"):
                return one(table, section="davidson", **keys, subset=subset, metric=metric)

            gaps = select(table, section="davidson", **keys, subset="all", metric="gap_in_domain")
            if gaps:
                gap = _diff(table, gaps[0])
            elif family == "bert" and not bert_in_domain:
                gap = DASH  # its reference, BERT trained on Davidson, is pending: its row says so
            else:
                raise ValueError(f"{table.name}: no gap to the in-domain reference for {key}")
            cells = [label, _cell(table, row("hatexplain_macro_f1")), _cell(table, row("davidson_macro_f1")),
                     _diff(table, row("delta")), gap,
                     *(_plain(table, row(metric)) for metric in ("f1_hatespeech", "f1_offensive", "f1_normal")),
                     _cell(table, row("davidson_macro_f1", "no_rt_url")),
                     _plain(table, row("binary_macro_f1")), _plain(table, row("binary_auroc"))]
            lines.append(_row(cells, key))
    lines.append(r"\midrule")
    for family in FAMILIES:
        key, variant, arm, value, trained_on, label = IN_DOMAIN[family]
        keys = _group_keys(variant, arm, value, trained_on)
        if not has_values(table, section="davidson", **keys):
            if family == "birnn":
                raise ValueError(f"{table.name}: no rows of the in-domain BiRNN-Attn")
            gaps = "the gaps of R0 and of the BERT models" if bert_models else "the gap of R0"
            lines.append(pending_row(11, f"BERT trained on Davidson, and {gaps} to it", "in_domain:bert"))
            continue
        for subset, suffix, title in (("all", "", label), ("no_near_duplicates", ":no_near_duplicates",
                                                             r"\quad without near-duplicates of train")):
            rows = select(table, section="davidson", **keys, subset=subset)
            if not rows:
                continue

            def row(metric, subset=subset):
                return one(table, section="davidson", **keys, subset=subset, metric=metric)

            no_rt = (_cell(table, one(table, section="davidson", **keys, subset="no_rt_url",
                                      metric="davidson_macro_f1")) if subset == "all" else DASH)
            cells = [title, DASH, _cell(table, row("davidson_macro_f1")), DASH, DASH,
                     *(_plain(table, row(metric)) for metric in ("f1_hatespeech", "f1_offensive", "f1_normal")),
                     no_rt, _plain(table, row("binary_macro_f1")), _plain(table, row("binary_auroc"))]
            lines.append(_row(cells, key + suffix))
    return _tabular("@{}l cccc ccc c cc@{}", lines)


def per_class_table(table: Csv) -> str:
    """Per-class F1 of the 3-class models on HateXplain-test and on Davidson-test (means over seeds)."""
    lines = [r" & \multicolumn{3}{c}{HateXplain-test} & \multicolumn{3}{c}{Davidson-test} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Model & hate & offensive & normal & hate & offensive & normal \\", r"\midrule"]
    parts = ("hatespeech", "offensive", "normal")

    def f1(keys, test_set, part):
        rows = select(table, section="per_class", **keys, test_set=test_set, part=part, metric="f1")
        if len(rows) > 1:
            raise ValueError(f"{table.name}: {len(rows)} rows for {_describe(keys)}, {test_set}, {part}")
        return _plain(table, rows[0]) if rows else DASH

    for family in FAMILIES:
        groups = GROUPS[family] + ([RELEASED_GROUP] if family == "bert" else []) + [IN_DOMAIN[family]]
        present = [group for group in groups if select(table, section="per_class", **_group_keys(*group[1:5]))]
        missing = [group for group in groups if group not in present]
        if RELEASED_GROUP in missing or (family != "bert" and missing):  # only a GPU group may be missing
            raise ValueError(f"{table.name}: no per-class rows for {', '.join(group[0] for group in missing)}")
        if family == "bert" and present == [RELEASED_GROUP]:  # no GPU run yet: one row for them all
            lines.append(pending_row(7, "per-class F1 of the BERT models", "bert"))
        for group in groups:
            key, variant, arm, value, trained_on, label = group
            if group in missing:  # its GPU stage is missing
                if present != [RELEASED_GROUP]:
                    lines.append(pending_row(7, f"per-class F1 of {label}", key))
                continue
            keys = _group_keys(variant, arm, value, trained_on)
            cells = [label] + [f1(keys, test_set, part) for test_set in ("hatexplain", "davidson") for part in parts]
            lines.append(_row(cells, key))
    return _tabular("@{}l ccc ccc@{}", lines)


def table5_table(table: Csv) -> str:
    """Table 5 of the paper reproduced: our means over seeds (compact deviations) under the paper's numbers."""
    lines = [r" & & \multicolumn{3}{c}{Performance} & \multicolumn{3}{c}{Bias (GMB AUC)} & "
             r"\multicolumn{5}{c}{Explainability, [Attn]} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-13}",
             "Model & Runs & " + " & ".join(METRIC_LABELS[metric].replace("GMB-", "")
                                            for metric in report.METRICS) + " \\\\",
             r"\midrule"]

    def runs(row):  # three-class / two-class runs, a dash for none (R0 is one evaluation, without a 2-class model)
        return "/".join(DASH if number(table, row, column) == 0 else row[column] for column in ("runs_3c", "runs_2c"))

    def mean(row, metric):
        n, value = number(table, row, f"{metric}_n"), number(table, row, f"{metric}_mean")
        if not n or value is None:
            return DASH
        deviation = number(table, row, f"{metric}_std")
        return f3(value) if deviation is None or n < 2 else _msd(value, deviation)

    def ours(variant, value, label, key):
        rows = select(table, variant=variant, att_lambda=value)
        if len(rows) != 1:
            return None
        row = rows[0]
        return _row([label, runs(row), *(mean(row, metric) for metric in report.METRICS)], key)

    def paper(variant, label):
        return _row([label, ""] + [f3(value) for value in report.PAPER[variant]], f"paper:{variant}")

    for variant in ("birnn_attn", "birnn_hatexplain"):
        value = report.PAPER_LAMBDA.get(variant, 0.0)
        line = ours(variant, value, SHORT_LABELS[variant] + (r" ($\lambda = 100$)" if value else ""),
                    f"ours:{variant}")
        if line is None:
            raise ValueError(f"{table.name}: no row of {variant}")
        lines += [line, paper(variant, r"\quad paper")]
    bert_rows = [ours("bert", 0.0, "BERT", "ours:bert"),
                 ours("bert_hatexplain", MAIN_LAMBDA, r"BERT-HX ($\lambda = 100$)", "ours:bert_hatexplain"),
                 ours("bert_hatexplain", 0.001, r"BERT-HX ($\lambda = 0.001$)", "ours:bert_hatexplain:0.001")]
    if bert_rows[0] is None and bert_rows[1] is None:
        lines += [pending_row(13, "R2, BERT and BERT-HateXplain", "bert"),
                  paper("bert", r"\quad BERT, paper"), paper("bert_hatexplain", r"\quad BERT-HX, paper")]
    else:  # a row whose runs R2 has not made yet is pending
        for line, variant, label in zip(bert_rows[:2], ("bert", "bert_hatexplain"),
                                        ("BERT", r"BERT-HateXplain ($\lambda = 100$)")):
            lines += [line or pending_row(13, f"R2, {label}", f"ours:{variant}"), paper(variant, r"\quad paper")]
        if bert_rows[2] is not None:
            lines.append(bert_rows[2])
    released = ours(report.RELEASED, 0.0, SHORT_LABELS[report.RELEASED], f"ours:{report.RELEASED}")
    if released is None:
        raise ValueError(f"{table.name}: no row of R0 ({report.RELEASED})")
    lines += [r"\midrule", released]
    return _tabular("@{}l c ccc ccc ccccc@{}", lines)


def runs_table(table: Csv) -> str:
    """Every run that Table 5 averages, with its bootstrap intervals (95%, test posts); a pending row for the runs of R2
    while they are missing (key ``pending:bert``), or those of one model of its pair (``pending:runs:<variant>``)."""

    def with_ci(row, metric):
        value = number(table, row, metric)
        ends = interval(table, row, f"{metric}_ci_lo", f"{metric}_ci_hi")
        if value is None:
            return DASH
        return f3(value) if ends is None else f"\\mci{{{f3(value)}}}{{{sd(ends[0])}}}{{{sd(ends[1])}}}"

    def head(rows):  # a run id is a name from the code: in the code face, as the text sets it
        return [_code(rows["run_id"]), rows["seed"] or DASH, rows["best_epoch"] or DASH]

    three = ["Run & Seed & Ep. & Acc [CI] & Macro F1 [CI] & AUROC [CI] & IOU F1 & Token F1 & AUPRC & Comp. & "
             "Suff.$\\downarrow$ \\\\", r"\midrule"]
    two = ["Run & Seed & Ep. & Acc [CI] & Macro F1 [CI] & AUROC [CI] & GMB-Sub [CI] & GMB-BPSN [CI] & "
           "GMB-BNSP [CI] \\\\", r"\midrule"]
    if not select(table, variant="birnn_hatexplain") or not select(table, variant=report.RELEASED):
        raise ValueError(f"{table.name}: no runs of BiRNN-HateXplain or of R0")
    for row in table.rows:
        cells = head(row) + [with_ci(row, metric) for metric in report.TEST_CI_METRICS]
        if row["num_classes"] == "2":
            two.append(_row(cells + [with_ci(row, metric) for metric in report.BIAS_METRICS], row["run_id"]))
        else:
            three.append(_row(cells + [_plain_column(table, row, metric) for metric in report.ERASER_METRICS],
                              row["run_id"]))
    waiting = [variant for variant in GPU_VARIANTS if not select(table, variant=variant)]  # R2's pair: BERT, BERT-HX
    if len(waiting) == 2:  # no R2 run yet
        three.append(pending_row(11, "the R2 runs, BERT and BERT-HateXplain", "bert"))
    elif waiting:  # R2 cut short: the runs of one model of the pair wait
        three.append(pending_row(11, f"the R2 runs of {MODEL_LABELS[waiting[0]]}", f"runs:{waiting[0]}"))
    return _tabular("@{}l c c ccc ccccc@{}", three) + "\\par\\medskip\n" + _tabular("@{}l c c cccccc@{}", two)


def _plain_column(table: Csv, row: Mapping[str, str], column: str) -> str:
    value = number(table, row, column)
    return DASH if value is None else f3(value)


HYPERPARAMETERS = ("model", "hidden_size", "train_embed", "drop_embed", "drop_hidden", "drop_fc", "dropout_bert",
                   "learning_rate", "batch_size", "epochs", "max_length", "class_weights", "att_lambda",
                   "num_supervised_heads")
HYPERPARAMETER_LABELS = {"model": "Encoder", "hidden_size": "LSTM hidden size", "train_embed": "GloVe vectors",
                         "drop_embed": "Dropout, whole posts", "drop_hidden": "Dropout, LSTM$^{*}$",
                         "drop_fc": "Dropout, classifier", "dropout_bert": "Dropout, BERT",
                         "learning_rate": "Learning rate", "batch_size": "Batch size", "epochs": "Epochs",
                         "max_length": "Max. tokens", "class_weights": "Class weights",
                         "att_lambda": r"$\lambda$", "num_supervised_heads": "Supervised heads"}


def hyperparameter_table(config_dir: Path = CONFIG_DIR) -> str:
    """The base configuration of the four variants (``configs/<variant>.yaml``); the ablation, the lambda grid and
    Option 2 change lambda, tau or the attention loss on top of it."""
    variants = ("birnn_attn", "birnn_hatexplain", "bert", "bert_hatexplain")
    configs = [load_config(Path(config_dir) / f"{variant}.yaml") for variant in variants]
    lines = ["Parameter & " + " & ".join(SHORT_LABELS[variant] for variant in variants) + " \\\\", r"\midrule"]
    for field in HYPERPARAMETERS:
        cells = [HYPERPARAMETER_LABELS[field]]
        for cfg in configs:
            word = cfg.model == "birnn_attn"
            value = getattr(cfg, field)
            if field == "model":
                cells.append("BiLSTM" if word else "BERT-base")
            elif field == "train_embed":
                cells.append(("trained" if value else "frozen") if word else DASH)
            elif field in ("hidden_size", "drop_embed", "drop_hidden", "drop_fc"):
                cells.append((str(value) if field == "hidden_size" else lam(value)) if word else DASH)
            elif field == "dropout_bert":
                cells.append(DASH if word else lam(value))
            elif field == "learning_rate":
                cells.append(sci(value))
            elif field == "att_lambda":
                cells.append(lam(value))
            elif field == "num_supervised_heads":
                cells.append(str(value) if cfg.train_att and not word else DASH)
            else:
                cells.append(latex_escape(str(value)))
        lines.append(_row(cells, field))
    return _tabular("@{}l cccc@{}", lines)


# --- figures ---------------------------------------------------------------------------------------------------------

def figure_fragment(name: str, figures_dir: Path) -> str:
    """The graphics of a figure that scripts/make_figures.py drew; a pending placeholder for a BERT figure that it has
    not drawn yet (it draws one only when the BERT runs are in); ``ValueError`` for any other missing figure."""
    if (Path(figures_dir) / f"{name}.pdf").is_file():
        return f"\\includegraphics[width=\\linewidth]{{figures/{name}.pdf}}\n"
    if FIGURES[name] is None:
        raise ValueError(f"figure {name}.pdf is missing from {figures_dir} (python scripts/make_figures.py draws it)")
    return pending_float(FIGURES[name])


def table5_has_bert(table: Csv) -> bool:
    """Whether Table 5 holds the BERT pair (R2): a row of ours of BERT and one of BERT-HateXplain at the paper's lambda,
    both; until then the Table 5 figure keeps its pending mark."""
    return all(len(select(table, variant=variant, att_lambda=value)) == 1
               for variant, value in (("bert", 0.0), ("bert_hatexplain", MAIN_LAMBDA)))


# --- building and writing --------------------------------------------------------------------------------------------

def build(results_dir: Path, figures_dir: Path, config_dir: Path = CONFIG_DIR) -> dict[str, str]:
    """Every file of report/generated/ but examples.tex, as {name: text}, from the results in ``results_dir`` and the
    figures in ``figures_dir``; ``ValueError`` (nothing built) for any problem of the module docstring."""
    tables = {name: read_csv(results_dir, name) for name in COLUMNS}
    option2, ablation = tables[OPTION2], tables[ABLATION]
    runs = _archived_runs(results_dir)
    numbers = Numbers()
    _table5_numbers(numbers, tables[TABLE5])
    _direction_numbers(numbers, tables[RUNS])
    _runs_numbers(numbers, tables[RUNS])
    for key, variant in FAMILIES.items():
        _option2_numbers(numbers, option2, key, variant)
        _ablation_numbers(numbers, ablation, key, variant)
        _sensitivity_numbers(numbers, tables, runs, key, variant)
        _decomposition_numbers(numbers, tables[TABLE5], ablation, key, variant)
    _davidson_numbers(numbers, tables[DAVIDSON])
    _per_class_numbers(numbers, tables[PER_CLASS])
    results = read_results(results_dir)
    _env_numbers(numbers, results)
    _vocab_numbers(numbers, results_dir)
    _davidson_prediction_numbers(numbers, results_dir, results)
    for name, source, value, fmt in CONSTANTS:
        numbers.add(name, FORMATS[fmt](value), f"const:{source}|{fmt}")
    if DAVIDSON_HATE + DAVIDSON_OFFENSIVE + DAVIDSON_NORMAL != DAVIDSON_TWEETS:
        raise ValueError("the Davidson file's labels do not add up to its tweets (DAVIDSON_*)")
    for name, constant, value in DAVIDSON_SHARES:
        numbers.add(name, percent(value, DAVIDSON_TWEETS),
                    f"ratio:report_tables.{constant}|report_tables.DAVIDSON_TWEETS")

    files = {NUMBERS_FILE: numbers.text(),
             "tab_table5.tex": table5_table(tables[TABLE5]),
             "tab_runs.tex": runs_table(tables[RUNS]),
             "tab_davidson.tex": davidson_table(tables[DAVIDSON]),
             "tab_per_class.tex": per_class_table(tables[PER_CLASS]),
             "tab_hyperparams.tex": hyperparameter_table(config_dir)}
    for key, variant in FAMILIES.items():
        files[f"tab_option2_main_{key}.tex"] = option2_main(option2, variant)
        files[f"tab_option2_2x2_{key}.tex"] = option2_2x2(option2, variant)
        files[f"tab_lambda_{key}.tex"] = lambda_grid(option2, variant)
        files[f"tab_attention_{key}.tex"] = attention_table(option2, variant)
        files[f"tab_ablation_{key}.tex"] = ablation_table(ablation, variant)
        files[f"tab_sensitivity_{key}.tex"] = sensitivity_table(tables, runs, variant)
    for name in FIGURES:
        files[f"fig_{name}.tex"] = figure_fragment(name, figures_dir)
    if not table5_has_bert(tables[TABLE5]):  # scripts/make_figures.py draws the BERT pair into it with the R2 runs
        files["fig_table5_reproduction.tex"] += pending_float("the BERT pair of AAAI Table~5 (R2) in this figure")
    header = "% Generated by scripts/report_tables.py from results/; do not edit.\n"
    return {name: (text if name == NUMBERS_FILE else header + text) for name, text in sorted(files.items())}


def write(files: Mapping[str, str], out_dir: Path) -> list[Path]:
    """Write ``files`` into ``out_dir`` (UTF-8, LF line ends, each file atomically); the paths, in name order."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in sorted(files):
        path = out_dir / name
        paths.write_atomic(path, files[name].encode("utf8"))
        written.append(path)
    return written


# --- pending items ---------------------------------------------------------------------------------------------------

MARKER = "\\pending{"


class Pending(NamedTuple):
    """One ``\\pending{...}`` of the report: its file (relative to the report folder), line and text."""

    path: str
    line: int
    what: str


def _uncommented(line: str) -> str:
    """``line`` without its LaTeX comment: from the first ``%`` that no backslash escapes."""
    match = re.search(r"(?<!\\)%", line)
    return line if match is None else line[:match.start()]


def _braced(text: str, start: int, where: str) -> tuple[str, int]:
    """The text inside the braces that open at ``text[start]``, and the index after they close."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{" and text[index - 1] != "\\":
            depth += 1
        elif text[index] == "}" and text[index - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1:index], index + 1
    raise ValueError(f"{where}: \\pending{{ without its closing brace on the same line")


def list_pending(report_dir: Path) -> list[Pending]:
    """Every ``\\pending{...}`` of the ``.tex`` files under ``report_dir``, by file, line and position; comments are
    left out."""
    report_dir = Path(report_dir)
    items = []
    for path in sorted(report_dir.rglob("*.tex"), key=lambda p: p.relative_to(report_dir).as_posix()):
        relative = path.relative_to(report_dir).as_posix()
        for number_, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
            text, start = _uncommented(line), 0
            while (index := text.find(MARKER, start)) >= 0:
                what, start = _braced(text, index + len(MARKER) - 1, f"{relative}:{number_}")
                items.append(Pending(relative, number_, what))
    return items


#: The Markdown files whose team markers are pending items of the team beside the report's own (``team_markers``), as
#: glob patterns relative to the repository: the README, the report's README and the video materials.
TEAM_FILES = ("README.md", "report/README.md", "docs/video/*.md")
#: A team marker: the words "nhóm điền" (the team fills in), in any case, in every form the files use: a bracket
#: ``[nhóm điền: ...]``, a parenthesis ``(nhóm điền)``, a sentence.
TEAM_MARKER = re.compile(r"nhóm\s+điền", re.IGNORECASE)
#: A fence of a Markdown code block: three backticks or tildes or more, after any indentation (a list indents its own).
FENCE = re.compile(r"[ \t]*(`{3,}|~{3,})")
#: A Markdown code span: a run of backticks, up to the next run of as many (a lone run is text).
CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`).*?(?<!`)\1(?!`)")


def _around(line: str, start: int, end: int, before: int = 40, after: int = 60) -> str:
    """The text of ``line`` around its part ``[start, end)``, an ellipsis where it is cut, spaces collapsed."""
    first, last = max(0, start - before), min(len(line), end + after)
    return " ".join((("…" if first else "") + line[first:last] + ("…" if last < len(line) else "")).split())


def team_markers(root: Path) -> list[Pending]:
    """Every team marker (``TEAM_MARKER``) of the files of ``TEAM_FILES`` under ``root`` (the repository, or a folder
    that holds them as a commit has them), by file, line and position, each a ``team`` item whose text is its line
    around it (``_around``); its path is relative to ``root``. A marker inside a code span or a fenced code block
    describes the marker and is not one. The text is read in Unicode's composed form (NFC), so that a marker typed
    with combining accents counts too."""
    root, items = Path(root), []
    for pattern in TEAM_FILES:
        for path in sorted(root.glob(pattern)):
            fence = None
            for number, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
                line = unicodedata.normalize("NFC", line)
                match = FENCE.match(line)
                if fence is None and match:
                    fence = match[1]
                elif fence is not None:  # a closing fence: the same character, at least as many, nothing after
                    if match and match[1][0] == fence[0] and len(match[1]) >= len(fence) and \
                            not line[match.end():].strip():
                        fence = None
                else:
                    prose = CODE_SPAN.sub(lambda span: " " * len(span[0]), line)  # the code spans blanked out
                    items += [Pending(path.relative_to(root).as_posix(), number,
                                      f"team: {_around(line, marker.start(), marker.end())}")
                              for marker in TEAM_MARKER.finditer(prose)]
    return items


def pending_lines(items: Sequence[Pending], prefix: str = "report", markers: Sequence[Pending] = ()) -> list[str]:
    """``--list-pending``'s lines: ``<prefix>/<file>:<line>: <what>`` per item of the report (``items``), then
    ``<file>:<line>: <what>`` per team marker of the other files (``markers``, ``team_markers``), then the count of
    them all by kind (the text before the first colon: ``BERT results``, ``team``)."""
    lines = [f"{prefix}/{item.path}:{item.line}: {item.what}" for item in items]
    lines += [f"{item.path}:{item.line}: {item.what}" for item in markers]
    every = [*items, *markers]
    kinds = Counter(item.what.split(":", 1)[0].strip() for item in every)
    detail = ", ".join(f"{n} {kind}" for kind, n in sorted(kinds.items()))
    lines.append(f"{len(every)} pending item{'' if len(every) == 1 else 's'}" + (f" ({detail})" if detail else ""))
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    tolerant_console()
    parser = argparse.ArgumentParser(description="Write the report's tables and numbers (report/generated/*.tex) "
                                                 "from the committed results, or list its pending items.")
    parser.add_argument("--results", type=Path, default=paths.results_dir(),
                        help="the results folder (default results/)")
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR,
                        help="the figures folder, scripts/make_figures.py's output (default report/figures/)")
    parser.add_argument("--out", type=Path, default=GENERATED_DIR, help="output folder (default report/generated/)")
    parser.add_argument("--list-pending", action="store_true",
                        help="print every \\pending{...} of the report and every team marker ('nhóm điền') of "
                             "README.md, report/README.md and docs/video/*.md with its file and line, then their count")
    parser.add_argument("--report", type=Path, default=REPORT_DIR,
                        help="the report folder that --list-pending reads; the folder that holds it holds the other "
                             "files it reads (default report/)")
    args = parser.parse_args(argv)
    try:
        if args.list_pending:
            report_dir = args.report.resolve()
            print("\n".join(pending_lines(list_pending(report_dir), report_dir.name, team_markers(report_dir.parent))))
            return 0
        written = write(build(args.results, args.figures), args.out)
    except (ValueError, FileNotFoundError) as err:
        print(f"report_tables.py: error: {err}", file=sys.stderr)
        return 1
    print(f"wrote {len(written)} files to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
