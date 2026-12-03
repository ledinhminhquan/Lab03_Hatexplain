"""The figures of the report (plan Task 10): vector PDFs drawn from the tables in ``results/``.

``make_figures(results_dir, out_dir)`` draws every figure of ``FIGURES`` whose data ``results_dir`` holds and writes it
as ``<name>.pdf`` into ``out_dir`` (``FIGURES_DIR``, ``report/figures/``, from the command line). A figure whose data is
missing is skipped, and the reason printed: ``skipped <name>.pdf: <reason>``; an earlier ``<name>.pdf`` in ``out_dir``
is then removed, and the line says so. The tables are read as their writers write them (ruling R-P8: the long format
of ``hxrepro.analysis_tables.CSV_COLUMNS`` for ``hx table``'s phase-2 tables):

1. ``table5_reproduction`` (from ``table5_reproduction.csv``, ``hx table``): Table 5 of the paper reproduced. Per
   metric, each model's mean over its seeds with their standard deviation as error bar, beside the paper's number; only
   the rows of the paper's own configurations (``report.paper_values``; R0 against BERT-HateXplain).
2. ``community_auc_<family>`` (from ``per_class.csv``, ``scripts/error_analysis.py``): the AUC of each target community
   (Subgroup, BPSN, BNSP) of the two 2-class models of Table 5's pair, as the paper's Figure 3, with the toxic and
   non-toxic test posts of each community under its name.
3. ``option2_arms_<family>`` (from ``option2.csv``): the four arms of Option 2 at lambda 100, mean and std over seeds,
   and below them the paired 95% intervals of proposed - as_run, of the main effects of B1 and B2 and of their
   interaction, with the -0.01 margin of spec section 4.4 on macro-F1.
4. ``lambda_sensitivity_<family>`` (from ``option2.csv``): the lambda grid of as_run and proposed (seed 42): the val
   macro-F1 that chooses lambda* (ringed), and test scores, with the 3-seed means at lambda 100 and at lambda* (the
   conditional block, a secondary analysis).
5. ``davidson_<family>`` (from ``davidson.csv``): the 3-class macro-F1 of each model trained on HateXplain on its own
   test split (in domain) and on Davidson's (out of domain; all tweets, and the registered subset without ``rt`` or
   ``<url>``), against the model trained on Davidson (the in-domain reference). The legend names the splits as the
   report's tables do (HateXplain-test, Davidson-test) and not their domain, which differs between the rows.
6. ``attention_stats_<family>`` (from ``option2.csv``): the attention statistics of the four arms and of the lambda-0
   ablation: entropy of the attention and of its ground truth, KL(g || a), the attention on the rationale, and on the
   normal posts KL(u || a) to the uniform distribution (``attention_normal.jsonl``); for BERT also the mean of the
   supervised heads (``attention_heads``).

A figure of a family (``FAMILIES``: BiRNN, BERT) needs that family's runs, so a BERT figure is skipped until the GPU
runs are in; a figure of the four arms needs all four. Colours (``PALETTE``) are the first three slots of a categorical
palette whose every pair the data-visualisation validator passes for colour-vision deficiency, each series with its own
marker shape as well; reference marks are neutral ink (``NEUTRALS``). Every axis is labelled; no figure has a title
of its own, since the report's caption says what it shows and of which family.

Typography (ruling R-P48): each figure is drawn at the width at which the report prints it, one column (``COLUMN``) or
the text width (``PAGE``), so that it prints at scale 1 and its text at the sizes of ``STYLE``: axis labels, titles and
the figure's own labels at 8 pt, as the IEEE template asks of figure labels; tick labels and legends at 7 pt. The text
is set in STIX, the Times design that ships with matplotlib (``mpl-data/fonts/ttf/STIXGeneral*.ttf``, SIL Open Font
License), beside the report's TeX Gyre Termes. Termes itself is not used: matplotlib cannot embed the CFF-based Termes
OTF of Tectonic's cache as TrueType (Type 42); a TrueType copy converted from it would have to be committed, and the
GUST Font License asks that a derived font be renamed; otherwise the font would have to be found in a Tectonic cache
path that differs from machine to machine. STIX ships inside matplotlib, so every machine with the pinned environment
(``requirements.txt``) embeds the same font file. Fonts are embedded as TrueType (Type 42), subset by fontTools (pinned
there too), and the files carry no creation date, so that the same tables give the same bytes.

Usage: ``python scripts/make_figures.py [--results results] [--out report/figures]``.
"""
from __future__ import annotations

import argparse
import math
import sys
import warnings
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import NamedTuple

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from hxrepro import analysis_tables, paths, report, selection
from hxrepro.analysis_tables import UNSUPERVISED, Group
from hxrepro.evaluate import bias, paired

FIGURES_DIR = paths.REPO_ROOT / "report" / "figures"
OPTION2, DAVIDSON = "option2.csv", "davidson.csv"
PER_CLASS_FILE = "per_class.csv"  # written by scripts/error_analysis.py (its PER_CLASS_FILE)
WRITERS = {report.CSV_FILE: "hx table writes it", OPTION2: "hx table writes it", DAVIDSON: "hx table writes it",
           PER_CLASS_FILE: "scripts/error_analysis.py writes it"}

#: Categorical slots 1-3 (blue, orange, aqua) of the data-visualisation skill's validated palette: on a white surface
#: every pair stays apart under protanopia, deuteranopia and tritanopia (worst Delta E 9.2, target 8). Aqua is below 3:1
#: contrast, so each series also has a marker shape of its own (``MARKERS``) and a legend.
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a")
MARKERS = ("o", "D", "^")
INK, SECONDARY, MUTED, GRID, BASELINE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
NEUTRALS = (INK, SECONDARY, MUTED, GRID, BASELINE)
SURFACE = "#ffffff"
#: The widths at which the report prints a figure (``\includegraphics[width=\linewidth]``), in inches: IEEEtran's
#: ``\columnwidth`` (21 pc, in a ``figure`` float) and ``\textwidth`` (43 pc, in a ``figure*``) in this report, at 72.27
#: TeX points to the inch. A figure drawn at one of them prints at scale 1, its text at the sizes of ``STYLE``.
COLUMN, PAGE = 252 / 72.27, 516 / 72.27
STYLE = {
    # STIX for every text, mathtext too; labels and titles (of the axes and of the figure) 8 pt, ticks and legends 7 pt
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "figure.labelsize": 8, "figure.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": BASELINE, "axes.linewidth": 0.6,
    "xtick.color": SECONDARY, "ytick.color": SECONDARY, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
    "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "lines.linewidth": 1.2, "lines.markersize": 4.5, "errorbar.capsize": 0,
    "pdf.fonttype": 42,
}
MISSING_GLYPH = r"Glyph \d+ .* missing from font"  # the start of matplotlib's warning for a character the font lacks
POINT = {"markersize": 4.5, "markeredgecolor": SURFACE, "markeredgewidth": 0.5, "elinewidth": 0.9,
         "linestyle": "none", "zorder": 3}  # a mean with its error bar, ringed by the surface
PAPER_MARK = {"color": INK, "marker": "D", "markersize": 4.5, "markerfacecolor": "none", "markeredgecolor": INK,
              "markeredgewidth": 0.8, "linestyle": "none", "zorder": 4}
STAR_MARK = {"color": INK, "marker": "o", "markersize": 9, "markerfacecolor": "none", "markeredgecolor": INK,
             "markeredgewidth": 0.8, "linestyle": "none", "zorder": 3}  # the lambda* chosen on val

NAMES = {"birnn": "BiRNN", "cnn_gru": "CNN-GRU", "birnn_attn": "BiRNN-Attn", "birnn_hatexplain": "BiRNN-HateXplain",
         "bert": "BERT", "bert_hatexplain": "BERT-HateXplain", report.RELEASED: "R0 (released)"}
METHOD_NAMES = {"subgroup": "Subgroup", "bpsn": "BPSN", "bnsp": "BNSP"}


class Family(NamedTuple):
    """A family of models: the HateXplain variant of Option 2, the unsupervised model of Table 5's pair, the model
    trained on Davidson, and the released checkpoint (R0) if the family has one."""

    name: str
    variant: str
    baseline: str
    in_domain: str
    released: str | None


FAMILIES = {key: Family(name, variant, analysis_tables.TABLE5_PAIRS[variant], analysis_tables.TABLE5_PAIRS[variant],
                        released)
            for key, name, variant, released in (("birnn", "BiRNN", "birnn_hatexplain", None),
                                                 ("bert", "BERT", "bert_hatexplain", report.RELEASED))}
assert {family.in_domain for family in FAMILIES.values()} == set(analysis_tables.IN_DOMAIN)


class MissingData(Exception):
    """The data of a figure is not in the tables; the message, in ASCII for any console, says what is missing."""


class Stat(NamedTuple):
    """A group row of a table: the mean over the group's runs, their sample std (NaN for one run) and their number."""

    mean: float
    std: float
    n: int


class Interval(NamedTuple):
    """A contrast row: the difference and its 95% interval."""

    diff: float
    lo: float
    hi: float


# --- reading the tables ----------------------------------------------------------------------------

class _Tables:
    """The tables of ``results_dir``, each read once as its writer wrote it; ``MissingData`` for one that is not
    there."""

    def __init__(self, results_dir: Path):
        self.dir = Path(results_dir)
        self._frames: dict[str, pd.DataFrame | None] = {}

    def __call__(self, name: str) -> pd.DataFrame:
        if name not in self._frames:
            path = self.dir / name
            self._frames[name] = (pd.read_csv(path, keep_default_na=False, na_values=[""]) if path.is_file()
                                  else None)
        frame = self._frames[name]
        if frame is None:
            raise MissingData(f"{self.dir / name} is missing ({WRITERS[name]})")
        return frame


def _rows(frame: pd.DataFrame, **values) -> pd.DataFrame:
    """The rows of ``frame`` whose columns hold ``values``; a value of None asks for an empty cell."""
    keep = np.ones(len(frame), dtype=bool)
    for column, value in values.items():
        cells = frame[column]
        keep &= cells.isna().to_numpy() if value is None else (cells == value).fillna(False).to_numpy(dtype=bool)
    return frame[keep]


def _described(group: Group) -> str:
    """``group`` in ASCII words, for a message: e.g. ``birnn_hatexplain as_run, lambda 100, 2 classes``."""
    parts = [f"{group.variant} {group.arm}".strip(), *([f"lambda {group.att_lambda:g}"] if group.arm else []),
             f"{group.num_classes} classes"]
    return ", ".join(parts) + (" trained on Davidson" if group.dataset == "davidson" else "")


def _of(group: Group) -> dict:
    """The columns that name ``group`` in a table (``analysis_tables.GROUP_COLUMNS``)."""
    return {"variant": group.variant, "arm": group.arm or None, "att_lambda": group.att_lambda,
            "num_classes": group.num_classes, "trained_on": group.dataset}


def _one(frame: pd.DataFrame, **values) -> pd.Series | None:
    rows = _rows(frame, **values)
    if len(rows) > 1:
        raise ValueError(f"{len(rows)} rows of a table hold {values}, where its writer writes one")
    return None if rows.empty else rows.iloc[0]


def _stat(frame: pd.DataFrame, **values) -> Stat | None:
    """The group row of ``frame`` with ``values``; None without it, or when it rests on no run."""
    row = _one(frame, **values)
    if row is None or pd.isna(row["value"]) or pd.isna(row["n"]) or int(row["n"]) == 0:
        return None
    return Stat(float(row["value"]), math.nan if pd.isna(row["std"]) else float(row["std"]), int(row["n"]))


def _value(frame: pd.DataFrame, **values) -> float | None:
    row = _one(frame, **values)
    return None if row is None or pd.isna(row["value"]) else float(row["value"])


def _interval(frame: pd.DataFrame, **values) -> Interval | None:
    row = _one(frame, **values)
    if row is None or any(pd.isna(row[column]) for column in ("value", "lo", "hi")):
        return None
    return Interval(float(row["value"]), float(row["lo"]), float(row["hi"]))


# --- drawing ---------------------------------------------------------------------------------------

def _figure(width: float, height: float) -> Figure:
    return Figure(figsize=(width, height), layout="constrained")


def _error(stat: Stat) -> float | None:
    """The error bar of a mean: the std over the seeds, none for a single run."""
    return stat.std if stat.n > 1 and math.isfinite(stat.std) else None


def _key(slot: int, label: str, line: bool = False) -> Line2D:
    """A legend entry for the series of ``slot``."""
    return Line2D([], [], color=PALETTE[slot], marker=MARKERS[slot], markeredgecolor=SURFACE, markeredgewidth=0.5,
                  linestyle="-" if line else "none", label=label)


def _ticks(ax, labels: Sequence[str], rotation: float = 30) -> None:
    ax.set_xticks(range(len(labels)), labels, rotation=rotation, ha="right" if rotation else "center",
                  rotation_mode="anchor")
    ax.set_xlim(-0.5, len(labels) - 0.5)


def _table5(tables: _Tables) -> Figure:
    frame = tables(report.CSV_FILE)
    rows = []
    for row in frame.to_dict("records"):
        paper = report.paper_values(row["variant"], float(row["att_lambda"]))
        if paper is not None:
            rows.append((row, paper))
    if not rows:
        raise MissingData(f"no row of {report.CSV_FILE} is one of the configurations of the paper's Table 5")
    figure = _figure(PAGE, 3.4)  # under the community figure, on one float page of the appendix: see _community_auc
    axes = figure.subplots(2, 6)
    names = [NAMES.get(row["variant"], row["variant"]) for row, _ in rows]
    for ax, metric, header in zip(axes.flat, report.METRICS, report.HEADERS):
        for x, (row, paper) in enumerate(rows):
            n, mean, std = row[f"{metric}_n"], row[f"{metric}_mean"], row[f"{metric}_std"]
            if not n or pd.isna(mean):
                continue  # e.g. R0 has no 2-class model, so no GMB
            ax.errorbar(x, mean, yerr=None if n < 2 or pd.isna(std) else std, fmt="o", color=PALETTE[0], **POINT)
            ax.plot(x, paper[report.METRICS.index(metric)], **PAPER_MARK)
        _ticks(ax, names, 40)
        ax.margins(y=0.2)
        ax.set_ylabel(header + (" ↓" if metric in report.LOWER_IS_BETTER else ""))
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles=[_key(0, "ours: mean ± std\nover seeds"),
                                  Line2D([], [], **PAPER_MARK, label="paper (Table 5,\nAAAI 2021)")], loc="center")
    figure.supxlabel("model (HateXplain test split; GMB of the 2-class models, the other metrics of the 3-class ones)")
    return figure


def _community_auc(tables: _Tables, family: str) -> Figure:
    fam = FAMILIES[family]
    frame = _rows(tables(PER_CLASS_FILE), section="community", test_set="hatexplain")
    groups = {f"{NAMES[fam.baseline]} (no rationale supervision)": Group(fam.baseline, "", 0.0, 2),
              f"{NAMES[fam.variant]} (λ = {selection.MAIN_LAMBDA:g})": Group(fam.variant, "as_run",
                                                                         selection.MAIN_LAMBDA, 2)}
    aucs = {name: _rows(frame, **_of(group)) for name, group in groups.items()}
    missing = [_described(group) for name, group in groups.items() if aucs[name]["value"].dropna().empty]
    if missing:
        raise MissingData(f"{PER_CLASS_FILE} holds no community AUC of {' or '.join(missing)}")
    counts = _rows(frame, variant=None)
    communities = list(dict.fromkeys(counts["part"])) or list(dict.fromkeys(next(iter(aucs.values()))["part"]))
    # 4.0 in, and 3.4 in for the Table 5 figure: the two share a float page of the appendix with their captions
    # (report/sections/appendix.tex)
    figure = _figure(PAGE, 4.0)
    axes = figure.subplots(3, 1, sharex=True)
    width = 0.38
    for ax, method in zip(axes, bias.METHODS):
        for slot, rows in enumerate(aucs.values()):
            for x, community in enumerate(communities):
                stat = _stat(rows, part=community, metric=method)
                if stat is not None:
                    error = _error(stat)
                    ax.bar(x + (slot - 0.5) * (width + 0.02), stat.mean, width, color=PALETTE[slot], zorder=2,
                           yerr=None if error is None else [[error], [error]],
                           error_kw={"ecolor": INK, "elinewidth": 0.6, "capsize": 0})
        ax.axhline(0.5, color=MUTED, linewidth=0.6, zorder=1)
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"{METHOD_NAMES[method]} AUC")
    labels = []
    for community in communities:
        toxic = _value(counts, part=community, metric="n_toxic")
        non_toxic = _value(counts, part=community, metric="n_non_toxic")
        labels.append(community if toxic is None or non_toxic is None else f"{community}\n{toxic:g} / {non_toxic:g}")
    axes[-1].set_xticks(range(len(communities)), labels)
    axes[-1].set_xlim(-0.6, len(communities) - 0.4)
    axes[-1].set_xlabel("target community" + (" (toxic / non-toxic test posts)" if not counts.empty else "")
                        + "; bars: mean over seeds, error bars: std; grey line: AUC 0.5")
    figure.legend(handles=[Patch(color=PALETTE[slot], label=name) for slot, name in enumerate(aucs)],
                  loc="outside upper center", ncols=2)
    return figure


#: The contrasts of figure 3: name, the section of option2.csv that holds it, and its key there.
CONTRASTS = (("proposed − as_run", "main", "proposed-as_run"), ("B1: main effect", "2x2", "b1_main"),
             ("B2: main effect", "2x2", "b2_main"), ("B1 × B2 interaction", "2x2", "interaction"))


def _option2_arms(tables: _Tables, family: str) -> Figure:
    fam = FAMILIES[family]
    frame = tables(OPTION2)
    arms, metrics = tuple(selection.ARMS), analysis_tables.EFFECT_METRICS
    stats = {(arm, metric): _stat(frame, section="2x2", metric=metric,
                                  **_of(Group(fam.variant, arm, selection.MAIN_LAMBDA, 3)))
             for arm in arms for metric in metrics}
    missing = [arm for arm in arms if all(stats[arm, metric] is None for metric in metrics)]
    if missing:
        raise MissingData(f"{OPTION2} has no run of the arm(s) {', '.join(missing)} of {fam.variant} at "
                          f"lambda {selection.MAIN_LAMBDA:g}")
    intervals = {(key, metric): _interval(frame, section=section, variant=fam.variant, num_classes=3, contrast=key,
                                          metric=metric) for _, section, key in CONTRASTS for metric in metrics}
    if all(interval is None for interval in intervals.values()):
        raise MissingData(f"{OPTION2} holds no paired interval of the contrasts of {fam.variant} (the runs' per-post "
                          "files were missing when hx table ran)")
    figure = _figure(PAGE, 4.0)
    # no titles: the report's caption says what the two rows show, and of which family
    arms_part, contrasts_part = figure.subfigures(2, 1, height_ratios=(1.1, 1))
    tops, bottoms = arms_part.subplots(1, len(metrics)), contrasts_part.subplots(1, len(metrics), sharey=True)
    for top, bottom, metric in zip(tops, bottoms, metrics):
        header = analysis_tables.METRIC[metric].header
        for x, arm in enumerate(arms):
            stat = stats[arm, metric]
            if stat is not None:
                top.errorbar(x, stat.mean, yerr=_error(stat), fmt="o", color=PALETTE[0], **POINT)
        _ticks(top, arms, 45)
        top.margins(y=0.25)
        top.set_ylabel(f"{header} (test)")
        for y, (_, _, key) in zip(range(len(CONTRASTS) - 1, -1, -1), CONTRASTS):
            interval = intervals[key, metric]
            if interval is not None:
                bottom.errorbar(interval.diff, y, xerr=[[interval.diff - interval.lo], [interval.hi - interval.diff]],
                                fmt="o", color=PALETTE[0], **POINT)
        bottom.axvline(0, color=INK, linewidth=0.6, zorder=1)
        if metric == "macro_f1":
            bottom.axvline(-paired.MARGIN, color=MUTED, linewidth=0.8, zorder=1)
        bottom.locator_params(axis="x", nbins=3)
        bottom.set_ylim(-0.6, len(CONTRASTS) - 0.4)
        bottom.grid(axis="x")
        bottom.grid(axis="y", visible=False)
        bottom.set_xlabel(f"Δ {header}")
    bottoms[0].set_yticks(range(len(CONTRASTS) - 1, -1, -1), [name for name, _, _ in CONTRASTS])
    return figure


LAMBDA_PANELS = (("val_macro_f1", f"macro F1 (val, seed {selection.SELECTION_SEED})"), ("macro_f1", "macro F1 (test)"),
                 ("token_f1", "token F1 (test)"), ("auprc", "AUPRC (test)"))
SHIFT = (0.86, 1.16)  # where each arm's 3-seed means stand beside its lambda, on the log axis


def _lambda_sensitivity(tables: _Tables, family: str) -> Figure:
    fam = FAMILIES[family]
    frame = tables(OPTION2)
    arms, grid = selection.LAMBDA_ARMS, selection.GRID

    def seed_run(arm, lam, metric):
        return _stat(frame, section="lambda_sensitivity", metric=metric, **_of(Group(fam.variant, arm, lam, 3)))

    missing = [f"{arm} lambda {lam:g}" for arm in arms for lam in grid
               if seed_run(arm, lam, "val_macro_f1") is None]
    if missing:
        raise MissingData(f"{OPTION2} lacks the seed-{selection.SELECTION_SEED} runs of the lambda grid of "
                          f"{fam.variant}: {', '.join(missing)}")
    stars = {arm: _value(frame, section="lambda_selection", variant=fam.variant, arm=arm, num_classes=3,
                         metric="lambda_star") for arm in arms}
    figure = _figure(PAGE, 2.5)
    axes = figure.subplots(1, len(LAMBDA_PANELS))
    for ax, (metric, label) in zip(axes, LAMBDA_PANELS):
        for slot, arm in enumerate(arms):
            points = [(lam, seed_run(arm, lam, metric)) for lam in grid]
            points = [(lam, stat.mean) for lam, stat in points if stat is not None]
            ax.plot(*zip(*points), color=PALETTE[slot], marker=MARKERS[slot], markersize=3.5, markeredgecolor=SURFACE,
                    markeredgewidth=0.5, zorder=2)  # the marker of its legend entry (_key)
            star = stars[arm]
            if metric == "val_macro_f1":
                if star is not None:
                    ax.plot(star, dict(points)[star], **STAR_MARK)
                continue
            for lam, section in ((selection.MAIN_LAMBDA, "main"), (star, "conditional")):
                if lam is None or (section == "conditional" and lam == selection.MAIN_LAMBDA):
                    continue
                stat = _stat(frame, section=section, metric=metric, **_of(Group(fam.variant, arm, lam, 3)))
                if stat is not None:
                    ax.errorbar(lam * SHIFT[slot], stat.mean, yerr=_error(stat), fmt="s", color=PALETTE[slot], **POINT)
        ax.set_xscale("log")
        ax.set_xticks(grid, [f"{lam:g}" for lam in grid])
        ax.minorticks_off()
        ax.set_xlim(0.6, 180)
        ax.set_ylabel(label)
        ax.margins(y=0.2)
    # one label under the four panels: the layout does not make room for an axis label wider than its panel, so the
    # last panel's would run past the right edge of the page
    figure.supxlabel("λ (weight of the attention loss)")
    handles = [_key(slot, f"{arm}, seed {selection.SELECTION_SEED}", line=True) for slot, arm in enumerate(arms)]
    handles += [Line2D([], [], color=SECONDARY, marker="s", linestyle="none",
                       label=f"3 seeds, mean ± std (λ = {selection.MAIN_LAMBDA:g} and λ*)"),
                Line2D([], [], **STAR_MARK, label="λ*, chosen on val")]
    figure.legend(handles=handles, loc="outside upper center", ncols=len(handles))
    return figure


def _davidson_groups(fam: Family) -> list[tuple[str, Group]]:
    """The 3-class models of ``fam`` trained on HateXplain that figure 5 shows, in the order of the tables."""
    groups = [] if fam.released is None else [(NAMES[fam.released], Group(fam.released, "", 0.0, 3))]
    groups.append((NAMES[fam.baseline], Group(fam.baseline, "", 0.0, 3)))
    other = sorted({lam for variant, lam in report.PLANNED_ROWS if variant == fam.variant} - {selection.MAIN_LAMBDA})
    for arm, lam in [("as_run", selection.MAIN_LAMBDA), *(("as_run", lam) for lam in other),
                     *((arm, selection.MAIN_LAMBDA) for arm in ("b1_only", "b2_only", "proposed"))]:
        groups.append((f"{arm} (λ = {lam:g})", Group(fam.variant, arm, lam, 3)))
    groups.append(("no supervision (λ = 0)", Group(fam.variant, UNSUPERVISED, 0.0, 3)))
    return groups


def _davidson(tables: _Tables, family: str) -> Figure:
    fam = FAMILIES[family]
    frame = _rows(tables(DAVIDSON), section="davidson")

    def score(group, subset, metric):
        return _stat(frame, subset=subset, metric=metric, **_of(group))

    in_domain = Group(fam.in_domain, "", 0.0, 3, "davidson")
    reference = (None, score(in_domain, "all", "davidson_macro_f1"), score(in_domain, "no_rt_url", "davidson_macro_f1"))
    if reference[1] is None:
        raise MissingData(f"{DAVIDSON} has no Davidson-test macro F1 of {NAMES[fam.in_domain]} trained on Davidson "
                          "(the in-domain reference)")
    rows = []
    for label, group in _davidson_groups(fam):
        scores = (score(group, "all", "hatexplain_macro_f1"), score(group, "all", "davidson_macro_f1"),
                  score(group, "no_rt_url", "davidson_macro_f1"))
        if scores[0] is not None and scores[1] is not None:
            rows.append((label, scores))
    if not rows:
        raise MissingData(f"{DAVIDSON} has no 3-class {fam.name} model trained on HateXplain with both test scores")
    rows.append((f"{NAMES[fam.in_domain]}, trained on Davidson", reference))
    figure = _figure(COLUMN, 0.3 * len(rows) + 1.25)
    ax = figure.subplots()
    for y, (_, scores) in zip(range(len(rows) - 1, -1, -1), rows):
        for slot, stat in enumerate(scores):  # each series a little apart, so that no error bar hides another
            if stat is not None:
                ax.errorbar(stat.mean, y + 0.22 * (1 - slot), xerr=_error(stat), fmt=MARKERS[slot],
                            color=PALETTE[slot], **POINT)
    ax.axvline(reference[1].mean, color=MUTED, linewidth=0.6, zorder=0)
    ax.axhline(0.5, color=BASELINE, linewidth=0.6, zorder=0)  # the in-domain reference below the line
    ax.set_yticks(range(len(rows) - 1, -1, -1), [label for label, _ in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("macro F1, 3 classes (mean ± std)")  # no title: the caption names the family
    # the test splits by the names of the report's tables; no word on domains, since Davidson-test is out of domain for
    # the models trained on HateXplain but in domain for the last row (the caption says so)
    figure.legend(handles=[_key(0, "HateXplain-test"), _key(1, "Davidson-test"),
                           _key(2, "Davidson-test, tweets without rt or <url>")], loc="outside lower center",
                  ncols=1)
    return figure


#: The panels of figure 6: the y label, then the series as (metric of option2.csv, legend name, palette slot). A KL
#: panel's y axis starts at 0: a divergence is never negative.
ATTENTION_PANELS = (
    ("entropy, toxic posts (nats)", (("entropy_attention", "attention a", 0),
                                     ("entropy_gt", "ground truth g", 1))),
    ("KL(g ‖ a), toxic posts (nats)", (("kl_gt_attention", "attention a", 0),
                                       ("heads_mean.kl_gt_attention", "supervised heads (mean)", 2))),
    ("attention on the rationale", (("mass_on_rationale", "attention a", 0),
                                    ("heads_mean.mass_on_rationale", "supervised heads (mean)", 2))),
    ("KL(u ‖ a), normal posts (nats)", (("normal.kl_uniform_attention", "attention a", 0),
                                        ("normal.heads_mean.kl_uniform_attention", "supervised heads (mean)", 2))),
)


def _attention_stats(tables: _Tables, family: str) -> Figure:
    fam = FAMILIES[family]
    frame = _rows(tables(OPTION2), section="attention", variant=fam.variant, num_classes=3, trained_on="hatexplain")
    groups = [(arm, selection.MAIN_LAMBDA) for arm in selection.ARMS] + [(UNSUPERVISED, 0.0)]

    def stat(arm, lam, metric):
        return _stat(frame, arm=arm, att_lambda=lam, metric=metric)

    present = [(arm, lam) for arm, lam in groups if stat(arm, lam, "entropy_attention") is not None]
    if not present:
        raise MissingData(f"{OPTION2} has no attention statistics of {fam.variant}")
    panels = [(label, [series for series in all_series if any(stat(arm, lam, series[0]) for arm, lam in present)])
              for label, all_series in ATTENTION_PANELS]
    panels = [(label, series) for label, series in panels if series]
    figure = _figure(PAGE, 2.5)
    axes = figure.subplots(1, len(panels), squeeze=False)[0]
    shown = {}
    for ax, (label, series) in zip(axes, panels):
        from_zero = label.startswith("KL")  # KL >= 0: no margin below 0, so no negative tick
        for k, (metric, name, slot) in enumerate(series):
            offset = (k - (len(series) - 1) / 2) * 0.24
            for x, (arm, lam) in enumerate(present):
                found = stat(arm, lam, metric)
                if found is not None:
                    mean, _, _ = ax.errorbar(x + offset, found.mean, yerr=_error(found), fmt=MARKERS[slot],
                                             color=PALETTE[slot], **POINT)
                    mean.set_clip_on(not from_zero)  # a mean near 0 is drawn whole on the axis, not cut at it
                    shown[slot] = name
        _ticks(ax, [arm if arm != UNSUPERVISED else "λ = 0" for arm, _ in present], 45)
        ax.margins(y=0.2)
        if from_zero:
            ax.set_ylim(bottom=0)
        ax.set_ylabel(label)
    figure.supxlabel(f"arm (λ = {selection.MAIN_LAMBDA:g}; λ = 0: no supervision); test posts, mean ± std over seeds")
    figure.legend(handles=[_key(slot, name) for slot, name in sorted(shown.items())], loc="outside upper center",
                  ncols=len(shown))
    return figure


#: Every figure of the report, by file name, in the order of plan Task 10.
FIGURES: tuple[tuple[str, Callable[[_Tables], Figure]], ...] = (
    ("table5_reproduction", _table5),
    *((f"community_auc_{key}", partial(_community_auc, family=key)) for key in FAMILIES),
    *((f"option2_arms_{key}", partial(_option2_arms, family=key)) for key in FAMILIES),
    *((f"lambda_sensitivity_{key}", partial(_lambda_sensitivity, family=key)) for key in FAMILIES),
    *((f"davidson_{key}", partial(_davidson, family=key)) for key in FAMILIES),
    *((f"attention_stats_{key}", partial(_attention_stats, family=key)) for key in FAMILIES),
)


def _save(figure: Figure, path: Path) -> None:
    """``figure`` as a vector PDF at ``path``, atomically, without a creation date."""
    paths.write_atomic_with(path, lambda tmp: figure.savefig(tmp, format="pdf", metadata={"CreationDate": None}))


def make_figures(results_dir: Path, out_dir: Path) -> list[Path]:
    """Draw each figure of ``FIGURES`` from the tables in ``results_dir`` and write it into ``out_dir`` as
    ``<name>.pdf``; print the reason of every figure skipped for missing data, and remove the ``<name>.pdf`` that an
    earlier call left in ``out_dir`` for it, which the tables no longer support (the line says so). Returns the paths
    written, in the order of ``FIGURES``. A character that the font lacks fails the drawing: matplotlib's warning
    ``Glyph ... missing from font(s) ...`` (it would print an empty box) is raised as an error, and that figure is not
    written."""
    tables, out_dir = _Tables(results_dir), Path(out_dir)
    written = []
    with matplotlib.rc_context(STYLE), warnings.catch_warnings():
        warnings.filterwarnings("error", message=MISSING_GLYPH)
        for name, draw in FIGURES:
            path = out_dir / f"{name}.pdf"
            try:
                figure = draw(tables)
            except MissingData as missing:
                stale = path.is_file()
                if stale:  # never leave a figure of older tables beside the new ones
                    path.unlink()
                print(f"skipped {name}.pdf: {missing}" + (f" (removed the earlier {path})" if stale else ""))
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            _save(figure, path)
            written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw the report's figures (vector PDF) from the tables in results/.")
    parser.add_argument("--results", type=Path, default=paths.results_dir(),
                        help="folder of the tables (default results/)")
    parser.add_argument("--out", type=Path, default=FIGURES_DIR, help="output folder (default report/figures/)")
    args = parser.parse_args(argv)
    for path in make_figures(args.results, args.out):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
