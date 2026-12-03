"""Table 5 of the paper, rebuilt from the run directories (spec sections 6 and 8), and a table of every run.

The paper's results table is Table 5 of the AAAI 2021 proceedings, the version the repository cites, and Table 6
of arXiv v2 (arXiv:2012.10289); both versions give the same numbers.

``collect`` reads every finished planned run under one or more roots into one DataFrame row per run;
``summarize`` aggregates the seeds of a variant and lambda; ``table5`` renders the Markdown table, with
the numbers of the paper and of the original repository's notebooks under the rows of their own
configuration, the spec section 8 performance verdict, the caveats of the comparison and the section 8
direction checks for explanations and bias (each difference with Welch's 95% interval over the seeds);
``runs_table`` lists every run with its bootstrap CIs; ``write`` saves ``table5_reproduction.md``/``.csv``
and ``runs.md``/``.csv``.

Where each column comes from: accuracy, macro-F1 and AUROC from the 3-class runs (``result.json``),
the five [Attn] ERASER scores from the same runs (``eraser_scores.json``), the three GMB columns from
the 2-class runs (``bias_scores.json``), as in the paper. Standard deviations are sample standard
deviations over seeds (``ddof=1``). The per-run 95% CIs come from ``result.json["test_ci"]`` and
``bias_scores.json["ci"]``.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from hxrepro import paths
from hxrepro.config import TrainConfig, config_differences, load_config

RESULT_FILE = "result.json"
ERASER_FILE = "eraser_scores.json"
BIAS_FILE = "bias_scores.json"
TABLE_FILE = "table5_reproduction.md"
CSV_FILE = "table5_reproduction.csv"
RUNS_TABLE_FILE = "runs.md"
RUNS_CSV_FILE = "runs.csv"
# The YAML of each variant (configs/<variant>.yaml): the configuration a planned run of that variant holds.
CONFIG_DIR = paths.REPO_ROOT / "configs"
# The paper's results table under both numberings (see the module docstring).
PAPER_TABLE = "Table 5 (AAAI 2021) = Table 6 (arXiv v2)"

METRICS = (
    "acc", "macro_f1", "auroc",
    "gmb_subgroup", "gmb_bpsn", "gmb_bnsp",
    "iou_f1", "token_f1", "auprc", "comprehensiveness", "sufficiency",
)
HEADERS = (
    "Acc", "Macro F1", "AUROC", "GMB-Sub", "GMB-BPSN", "GMB-BNSP",
    "IOU F1", "Token F1", "AUPRC", "Comp.", "Suff.",
)
BIAS_METRICS = ("gmb_subgroup", "gmb_bpsn", "gmb_bnsp")  # from the 2-class runs; the others from 3-class runs
GMB_KEYS = {"gmb_subgroup": "subgroup", "gmb_bpsn": "bpsn", "gmb_bnsp": "bnsp"}
HEADER_OF = dict(zip(METRICS, HEADERS))
ERASER_METRICS = ("iou_f1", "token_f1", "auprc", "comprehensiveness", "sufficiency")
LOWER_IS_BETTER = {"sufficiency"}  # "Suff.↓" in the paper; higher is better for every other metric
# Per-run 95% bootstrap CIs: of the test scores in result.json["test_ci"] (performance.CI_METRICS), and of the
# GMB values in bias_scores.json["ci"] with the number of valid resamples of each method out of its n_boot.
TEST_CI_METRICS = ("acc", "macro_f1", "auroc")
CI_COLUMNS = (
    *(f"{metric}_ci_{end}" for metric in TEST_CI_METRICS for end in ("lo", "hi")),
    *(f"{metric}_{part}" for metric in BIAS_METRICS for part in ("ci_lo", "ci_hi", "n_valid")),
    "gmb_n_boot",
)
# Integer columns that a run may lack (R0 has no best epoch, a 3-class run no GMB resample counts): pandas'
# nullable Int64, so that runs.csv writes 5, not 5.0.
INT_COLUMNS = ("best_epoch", *(f"{metric}_n_valid" for metric in BIAS_METRICS), "gmb_n_boot")

# Spec section 8, performance: the 3-seed means of macro-F1 and AUROC are within 0.02 of Table 5, compared at
# the paper's 3 decimals. Judged rows: the BiRNN variants and the main BERT runs (lambda 100 for BERT-HateXplain,
# spec section 6), as (variant, lambda).
TOLERANCE = 0.02
VERDICT_METRICS = ("macro_f1", "auroc")
VERDICT_SEEDS = 3
VERDICT_ROWS = {("birnn", 0.0), ("birnn_attn", 0.0), ("birnn_hatexplain", 100.0), ("bert", 0.0),
                ("bert_hatexplain", 100.0)}
# The rows of Table 5 a trained run may enter, as (variant, lambda): the judged rows and BERT-HateXplain at the
# notebooks' lambda 0.001 (spec section 6). The released checkpoint (R0, RELEASED) has a row of its own.
PLANNED_ROWS = VERDICT_ROWS | {("bert_hatexplain", 0.001)}
RELEASED = "bert_hatexplain_released"
# Spec section 8, explanations and bias: the difference that rationale supervision makes points the paper's way.
# Per check: (supervised row, baseline row, criterion metrics, informational metrics, criterion), rows as
# (variant, lambda). The criterion is ">" (the supervised model is better) or "≥" (at least as good: spec
# section 8 writes "BERT-HateXplain ≥ BERT về GMB", which a difference of 0 meets).
DIRECTION_CHECKS = (
    (("birnn_hatexplain", 100.0), ("birnn_attn", 0.0), ("token_f1", "auprc"),
     ("iou_f1", "comprehensiveness", "sufficiency"), ">"),
    (("bert_hatexplain", 100.0), ("bert", 0.0), BIAS_METRICS, (), "≥"),
)
DIRECTION_MIN_SEEDS = 2  # per side: Welch's interval needs a variance on each side

VARIANT_ORDER = ("cnn_gru", "birnn", "birnn_attn", "birnn_hatexplain", "bert", "bert_hatexplain", RELEASED)
# Variant whose paper row a variant is compared with (the released checkpoint is BERT-HateXplain).
PAPER_ROW = {RELEASED: "bert_hatexplain"}
# Lambda of the configuration behind Table 5 (lambda 100 for the supervised variants, spec section 6) and behind
# the notebook numbers (BiRNN-HateXplain with lambda 100; Bias_Calculation_NB ran BERT-HateXplain with lambda 0.001);
# every other variant: 0.
PAPER_LAMBDA = {"birnn_hatexplain": 100.0, "bert_hatexplain": 100.0}
NOTEBOOK_LAMBDA = {"birnn_hatexplain": 100.0, "bert_hatexplain": 0.001}

# Paper, Table 5 of the AAAI version (= Table 6 of arXiv v2), [Attn] rows (CNN-GRU and BiRNN: [LIME] rows, their
# only token method); order of METRICS.
PAPER = {
    "cnn_gru": (0.627, 0.606, 0.793, 0.654, 0.623, 0.659, 0.167, 0.385, 0.648, 0.316, -0.082),
    "birnn": (0.595, 0.575, 0.767, 0.640, 0.604, 0.671, 0.162, 0.361, 0.605, 0.421, -0.051),
    "birnn_attn": (0.621, 0.614, 0.795, 0.653, 0.662, 0.668, 0.167, 0.369, 0.643, 0.278, 0.001),
    "birnn_hatexplain": (0.629, 0.629, 0.805, 0.691, 0.636, 0.674, 0.222, 0.506, 0.841, 0.281, 0.039),
    "bert": (0.690, 0.674, 0.843, 0.762, 0.709, 0.757, 0.130, 0.497, 0.778, 0.447, 0.057),
    "bert_hatexplain": (0.698, 0.687, 0.851, 0.807, 0.745, 0.763, 0.120, 0.411, 0.626, 0.424, 0.160),
}
# Outputs committed in the notebooks of the original repository (hate-alert/HateXplain at commit 01d7422),
# rounded to 3 decimals; None = not reported. Cell indices count from 0.
# - GMB columns, all six models: third_party/HateXplain/Bias_Calculation_NB.ipynb, cell 24 prints
#   "<model> <method> <GMB>" (e.g. "BiRNN-HateXplain subgroup 0.6025971308391711"); cell 18 maps each model to
#   its bias file (BiRNN-HateXplain: bestModel_birnnscrat_bias.json; BERT-HateXplain:
#   bestModel_bert_base_uncased_Attn_train_TRUE_bias.json, whose best_model_json has att_lambda 0.001).
# - The other columns, BiRNN-HateXplain only: Example_HateExplain.ipynb (upstream; not vendored, see
#   third_party/HateXplain/PROVENANCE.md), which trains best_model_json/bestModel_birnnscrat.json (lambda 100) for
#   5 epochs on CPU with GloVe 42B. Cell 14: best_test_fscore 0.6394 (macro-F1), best_test_rocauc 0.8203 (AUROC).
#   Cell 56: IOU F1 0.2281, Token F1 0.5074, AUPRC 0.8384, comprehensiveness 0.2899, sufficiency 0.0014583.
# The BiRNN-HateXplain row thus combines two notebook runs: Example_HateExplain's performance and ERASER numbers,
# Bias_Calculation_NB's GMB (the Example run's own GMB, cell 36, is 0.664 / 0.656 / 0.704).
NOTEBOOK = {
    "cnn_gru": (None, None, None, 0.647, 0.569, 0.672, None, None, None, None, None),
    "birnn": (None, None, None, 0.681, 0.605, 0.681, None, None, None, None, None),
    "birnn_attn": (None, None, None, 0.666, 0.618, 0.650, None, None, None, None, None),
    "birnn_hatexplain": (None, 0.639, 0.820, 0.603, 0.487, 0.699, 0.228, 0.507, 0.838, 0.290, 0.001),
    "bert": (None, None, None, 0.757, 0.677, 0.764, None, None, None, None, None),
    "bert_hatexplain": (None, None, None, 0.780, 0.699, 0.780, None, None, None, None, None),
}
# Where the notebook numbers come from, as the generated table states it (cells counted from 0).
NOTEBOOK_SOURCES = (
    "Nguồn số notebook (repo gốc, commit 01d7422; ô đếm từ 0): cột GMB của mọi mô hình lấy từ "
    "`third_party/HateXplain/Bias_Calculation_NB.ipynb` ô 24; các cột khác chỉ có cho BiRNN-HateXplain, lấy từ "
    "`Example_HateExplain.ipynb` của repo gốc (không chép vào repo này) ô 14 (macro-F1, AUROC) và ô 56 (năm độ đo "
    "ERASER). Dòng notebook của BiRNN-HateXplain vì thế ghép hai lần chạy notebook khác nhau: GMB của chính lần chạy "
    "Example_HateExplain (ô 36) là 0.664 / 0.656 / 0.704."
)
# The caveats of the comparison (spec section 8 and the 2026-11-21 audit), as the generated table states them.
CAVEATS = (
    "Các số này không tương đương trực tiếp: bài báo, notebook của repo gốc và các lượt ở đây không theo cùng một "
    "giao thức. Mã gốc tính trọng số lớp từ nhãn test, ở đây từ nhãn train; vocab GloVe của các mô hình BiRNN ở đây "
    "ít hơn của mã gốc 98 từ; notebook huấn luyện BiRNN-HateXplain với GloVe 42B (ở đây GloVe 840B) và chạy "
    "BERT-HateXplain với λ = 0.001 (bài báo: λ = 100).",
    "Phạm vi: kế hoạch chỉ giải thích bằng attention ([Attn]) và không chạy CNN-GRU, BiRNN, nên bảng không có các "
    "dòng [LIME] và các dòng CNN-GRU, BiRNN của Table 5.",
    'GMB gộp AUC của 10 cộng đồng; cộng đồng mà bản AAAI gọi là "LGBTQ" mang tên "Homosexual" trong dữ liệu '
    "HateXplain (và trong `bias_scores.json`).",
)


def _read_json(path: Path) -> dict | None:
    """The JSON object in ``path``, or None if the file is missing, unreadable or not an object."""
    try:
        value = json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _run_dirs(roots: Sequence[Path]) -> Iterator[Path]:
    """The directories that may hold a run under ``roots``: each root itself, then its subdirectories by name."""
    for root in roots:
        yield root
        if root.is_dir():
            yield from sorted(path for path in root.iterdir() if path.is_dir())


def check_roots(roots: Sequence[Path]) -> None:
    """Raise ``ValueError`` naming every root of ``roots`` that is not an existing directory: ``_run_dirs`` passes over
    a missing root (the ``runs/`` of a fresh clone), so a mistyped path of a long ``--runs`` list would drop its runs
    silently. ``hx table`` (the roots its ``--runs`` names) and ``scripts/error_analysis.py`` check their ``--runs``
    with it before they read anything."""
    missing = [str(root) for root in roots if not Path(root).is_dir()]
    if missing:
        raise ValueError(f"--runs names {', '.join(missing)}, which {'is' if len(missing) == 1 else 'are'} no "
                         "existing directory: each root is a run's directory or a directory that holds runs")


def _departure(cfg: TrainConfig, stored: dict) -> str | None:
    """Why the finished run of ``cfg`` (its ``result.json`` config ``stored``) is no planned run of Table 5, or
    None when it is one (see ``collect``)."""
    departures = cfg.nondefault_settings()
    if departures:
        return "not a planned run (" + ", ".join(f"{name}={value}" for name, value in departures.items()) + ")"
    if cfg.variant == RELEASED:  # R0: no YAML of ours describes the released checkpoint
        return None
    if (cfg.variant, cfg.att_lambda) not in PLANNED_ROWS:
        return f"not a planned row of Table 5 ({cfg.variant} with lambda {cfg.att_lambda:g})"
    planned = load_config(CONFIG_DIR / f"{cfg.variant}.yaml", num_classes=cfg.num_classes, seed=cfg.seed,
                          att_lambda=cfg.att_lambda)
    differences = config_differences(stored, planned)
    if differences:
        return f"its config differs from configs/{cfg.variant}.yaml ({'; '.join(differences)})"
    return None


def collect(runs_dirs: Path | Sequence[Path]) -> pd.DataFrame:
    """One row per finished planned run under ``runs_dirs``, one root or several.

    A run directory holds a ``result.json`` with ``test`` and ``config``, one or two levels under a root: the root
    itself (``results/r0``) or a directory in it (``runs/<run_id>``, ``results/r1/<run_id>``). The run directories
    of the machine that ran them (``collect("runs")``) and their committed copies
    (``collect(["results/r0", "results/r1"])``) thus give the same frame. Any other directory (an unfinished run,
    ``runs/logs``) is passed over.

    Table 5 aggregates planned runs only. A run enters when its config is a valid ``TrainConfig`` without
    ``nondefault_settings`` (``limit`` set, epochs other than 5, paper mode, an attention loss other than the mode's
    (``att_loss``), tau other than 1, class weights other than the variant's), its (variant, lambda) is one of
    ``PLANNED_ROWS`` or it is the released checkpoint (R0),
    and, R0 aside, the stored config is that of ``configs/<variant>.yaml`` with the run's number of classes, seed
    and lambda (``config_differences``: ``device`` aside, a missing field read as its default). Any other run is
    skipped, and its directory printed with the reason. Raises ``ValueError`` naming both directories when two
    hold the same run id (a directory reached twice is one run).

    Columns: ``run_id``, ``variant``, ``num_classes``, ``att_lambda``, ``seed``, ``best_epoch``, ``METRICS``
    and ``CI_COLUMNS`` (NaN where the run has no such value: ERASER scores need ``eraser_scores.json``, GMB
    columns and their CIs ``bias_scores.json``, the test CIs a ``result.json`` written since runs store
    them); ``INT_COLUMNS`` are nullable ``Int64``. Rows are ordered by variant as in Table 5
    (``VARIANT_ORDER``), then by run id; a missing root gives no row.
    """
    roots = [Path(runs_dirs)] if isinstance(runs_dirs, (str, os.PathLike)) else [Path(root) for root in runs_dirs]
    columns = ["run_id", "variant", "num_classes", "att_lambda", "seed", "best_epoch", *METRICS, *CI_COLUMNS]
    rows = []
    directory_of: dict[str, Path] = {}
    visited: set[Path] = set()
    for run in _run_dirs(roots):
        key = run.resolve()
        if key in visited:
            continue
        visited.add(key)
        result = _read_json(run / RESULT_FILE)
        if result is None or not isinstance(result.get("test"), dict) or not isinstance(result.get("config"), dict):
            continue
        try:
            cfg = TrainConfig(**result["config"])
        except (TypeError, ValueError) as err:
            print(f"skipped {run}: its config is not a valid TrainConfig ({err})")
            continue
        departure = _departure(cfg, result["config"])
        if departure:
            print(f"skipped {run}: {departure}")
            continue
        if cfg.run_id in directory_of:
            raise ValueError(f"two directories hold run {cfg.run_id}: {directory_of[cfg.run_id]} and {run}; "
                             "keep one of them")
        directory_of[cfg.run_id] = run
        test = result["test"]
        row = {
            "run_id": cfg.run_id,
            "variant": cfg.variant,
            "num_classes": cfg.num_classes,
            "att_lambda": cfg.att_lambda,
            "seed": cfg.seed,
            "best_epoch": result.get("best_epoch"),
            **{m: np.nan for m in (*METRICS, *CI_COLUMNS)},
            **{m: test[m] for m in ("acc", "macro_f1", "auroc") if m in test},
        }
        test_ci = result.get("test_ci")
        if isinstance(test_ci, dict):
            for metric in TEST_CI_METRICS:
                row[f"{metric}_ci_lo"], row[f"{metric}_ci_hi"] = _interval(test_ci.get(metric))
        eraser = _read_json(run / ERASER_FILE)
        if eraser is not None and isinstance(eraser.get("summary"), dict):
            for key, value in eraser["summary"].items():
                if key in ERASER_METRICS:
                    row[key] = value
        bias = _read_json(run / BIAS_FILE)
        if bias is not None and isinstance(bias.get("gmb"), dict):
            for column, key in GMB_KEYS.items():
                row[column] = bias["gmb"].get(key, np.nan)
            ci = bias.get("ci")
            if isinstance(ci, dict):
                n_valid = ci.get("n_valid") if isinstance(ci.get("n_valid"), dict) else {}
                for column, key in GMB_KEYS.items():
                    row[f"{column}_ci_lo"], row[f"{column}_ci_hi"] = _interval(ci.get(key))
                    row[f"{column}_n_valid"] = n_valid.get(key, np.nan)
                row["gmb_n_boot"] = ci.get("n_boot", np.nan)
        rows.append(row)
    df = pd.DataFrame(rows, columns=columns).astype({column: "Int64" for column in INT_COLUMNS})
    df["_order"] = df["variant"].map(_order)
    df = df.sort_values(["_order", "run_id"], kind="stable")
    return df.drop(columns="_order").reset_index(drop=True)


def _interval(value: object) -> tuple[float, float]:
    """``(lo, hi)`` of a stored ``[lo, hi]`` CI; NaN for a missing or non-numeric one."""
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError):
            pass
    return np.nan, np.nan


def _order(variant: str) -> int:
    return VARIANT_ORDER.index(variant) if variant in VARIANT_ORDER else len(VARIANT_ORDER)


def _values(runs: pd.DataFrame, metric: str) -> np.ndarray:
    """``metric`` over the runs of ``runs`` that report it: the 2-class runs for a bias metric, the 3-class runs
    for any other (as in the paper); a run without the value is left out."""
    of_kind = runs[runs.num_classes == (2 if metric in BIAS_METRICS else 3)]
    return of_kind[metric].dropna().to_numpy(dtype=float)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, sample std (``ddof=1``; NaN for one seed) and seed count of every metric per variant and lambda.

    Bias columns use the 2-class runs, every other column the 3-class runs; ``runs_3c`` and ``runs_2c``
    count the runs of each kind (a metric's count is lower where a run lacks it). Rows are ordered as in
    Table 5, lambdas from the largest down.
    """
    rows = []
    for (variant, lam), group in df.groupby(["variant", "att_lambda"], sort=False):
        row = {"variant": variant, "att_lambda": lam,
               "runs_3c": int((group.num_classes == 3).sum()), "runs_2c": int((group.num_classes == 2).sum())}
        for metric in METRICS:
            values = _values(group, metric)
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
            row[f"{metric}_n"] = len(values)
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["_order"] = out["variant"].map(_order)
    out = out.sort_values(["_order", "att_lambda"], ascending=[True, False], kind="stable")
    return out.drop(columns="_order").reset_index(drop=True)


def _label(variant: str, lam: float) -> str:
    return f"{variant} (λ={lam:g})" if lam > 0 else variant


def _cell(mean: float, std: float, n: int, runs: int) -> str:
    """``mean ± std`` of ``n`` seeds, with ``(n=k)`` when ``n`` differs from the ``runs`` of its row."""
    if n == 0:
        return "–"
    text = f"{mean:.3f} ± {std:.3f}" if n > 1 else f"{mean:.3f} ± –"
    return text if n == runs else f"{text} (n={n})"


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def paper_values(variant: str, lam: float) -> tuple | None:
    """The Table 5 row a row of ours is compared with: the paper's own configuration, or R0's model."""
    if variant in PAPER_ROW:
        return PAPER[PAPER_ROW[variant]]
    return PAPER.get(variant) if lam == PAPER_LAMBDA.get(variant, 0.0) else None


def _notebook_values(variant: str, lam: float) -> tuple | None:
    """The notebook numbers of the configuration the repository's notebooks ran, if a row of ours is it."""
    return NOTEBOOK.get(variant) if lam == NOTEBOOK_LAMBDA.get(variant, 0.0) else None


def _rounded_difference(ours: float, theirs: float) -> float:
    """``ours - theirs``, both at the paper's 3 decimals; free of float residue (and of -0.0)."""
    return round(round(ours, 3) - round(theirs, 3), 3) + 0.0


def _delta_to_paper(row: pd.Series, metric: str, paper: tuple | None) -> str:
    if paper is None or row[f"{metric}_n"] == 0:
        return "–"
    return f"{_rounded_difference(row[f'{metric}_mean'], paper[METRICS.index(metric)]):+.3f}"


def _verdict(row: pd.Series, paper: tuple | None) -> str:
    """Spec section 8's performance verdict on a judged row (``VERDICT_ROWS``) with a 3-seed mean: ``đạt`` when
    macro-F1 and AUROC are both within ``TOLERANCE`` of Table 5 at its 3 decimals, else ``không đạt``."""
    variant, lam = row["variant"], row["att_lambda"]
    if variant in PAPER_ROW:  # the released checkpoint (R0): one evaluation, not a mean over seeds
        return "– (1 checkpoint)"
    if (variant, lam) not in VERDICT_ROWS:
        return "– (so với notebook)" if paper is None and _notebook_values(variant, lam) is not None else "–"
    n = min(row[f"{metric}_n"] for metric in VERDICT_METRICS)
    if n != VERDICT_SEEDS:
        return f"– (n={n})"
    gaps = [abs(_rounded_difference(row[f"{m}_mean"], paper[METRICS.index(m)])) for m in VERDICT_METRICS]
    return "đạt" if all(gap <= TOLERANCE + 1e-9 for gap in gaps) else "không đạt"


def welch_interval(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """95% CI of ``mean(a) - mean(b)`` over the seeds: Welch's t-interval (``scipy.stats.ttest_ind`` with
    ``equal_var=False``), which does not take the two sides' variances to be equal. NaN when neither side has any
    spread (each gives the same value on every seed): the interval is then undefined, which scipy versions report as
    NaN or as a width of 0, with a warning."""
    if np.ptp(a) == 0 and np.ptp(b) == 0:
        return math.nan, math.nan
    interval = stats.ttest_ind(a, b, equal_var=False).confidence_interval(confidence_level=0.95)
    return float(interval.low), float(interval.high)


#: The conclusions of a direction check (``_conclusion``), as the Markdown table words them; the report's words for each
#: are scripts/report_tables.py's (``DIRECTION_OUTCOMES``).
PAPER_WITHOUT_DIFFERENCE = "bài báo không chênh"
MET_WITHOUT_DIFFERENCE = "đạt (≥): không chênh"
WITHIN_SEED_NOISE = "không phân biệt được với nhiễu seed"
SAME_DIRECTION, OPPOSITE_DIRECTION = "cùng chiều", "ngược chiều"


def _conclusion(lo: float, hi: float, observed: float, paper: float, at_least: bool) -> str:
    """The conclusion of a direction check with enough seeds on both sides, from Welch's interval ``[lo, hi]``
    of our difference, our difference ``observed`` and the paper's ``paper`` (both at the paper's 3 decimals);
    ``at_least`` for a criterion "≥", which a difference of 0 meets. Without spread on either side Welch's interval
    is NaN, which tells nothing apart from seed noise."""
    if paper == 0:
        return PAPER_WITHOUT_DIFFERENCE
    if at_least and observed == 0:
        return MET_WITHOUT_DIFFERENCE
    if math.isnan(lo) or math.isnan(hi) or lo <= 0 <= hi:
        return WITHIN_SEED_NOISE
    return SAME_DIRECTION if (lo > 0) == (paper > 0) else OPPOSITE_DIRECTION


def _direction_metric(metric: str, informational: bool) -> str:
    """The name of ``metric`` in the direction checks: ``↓`` for a lower-is-better metric, said in words, and
    whether it is informational only."""
    lower = metric in LOWER_IS_BETTER
    notes = (["thấp hơn là tốt hơn"] if lower else []) + (["tham khảo"] if informational else [])
    name = HEADER_OF[metric] + (" ↓" if lower else "")
    return f"{name} ({'; '.join(notes)})" if notes else name


def _direction_lines(df: pd.DataFrame, summary: pd.DataFrame) -> list[str]:
    """The direction checks of spec section 8 (``DIRECTION_CHECKS``) as a Markdown table: the seed means of both
    rows, their difference with Welch's 95% interval over the seeds, the paper's difference and the conclusion."""
    rows = {(row["variant"], row["att_lambda"]): row for _, row in summary.iterrows()}
    header = ["So sánh", "Độ đo", "HateXplain", "Đối chứng", "Δ", "CI 95% của Δ", "Δ bài báo", "Kết luận"]
    lines = [_row(header), "|" + "|".join(["---"] * len(header)) + "|"]
    for supervised, baseline, criteria, informational, criterion in DIRECTION_CHECKS:
        comparison = f"{_label(*supervised)} − {_label(*baseline)}"
        seed_runs = [df[(df.variant == variant) & (df.att_lambda == lam)] for variant, lam in (supervised, baseline)]
        for metric in (*criteria, *informational):
            cells, means, counts = [], [], []
            for key in (supervised, baseline):
                row = rows.get(key)
                n = 0 if row is None else int(row[f"{metric}_n"])
                counts.append(n)
                means.append(None if n == 0 else row[f"{metric}_mean"])
                cells.append("–" if n == 0 else _cell(row[f"{metric}_mean"], row[f"{metric}_std"], n, VERDICT_SEEDS))
            index = METRICS.index(metric)
            paper = _rounded_difference(PAPER[supervised[0]][index], PAPER[baseline[0]][index])
            observed = None if None in means else _rounded_difference(*means)
            if min(counts) < DIRECTION_MIN_SEEDS:
                interval, outcome = "–", f"không đủ seed (n={counts[0]}/{counts[1]})"
            else:
                lo, hi = welch_interval(*(_values(runs, metric) for runs in seed_runs))
                interval = "–" if math.isnan(lo) or math.isnan(hi) else f"[{lo:+.3f}, {hi:+.3f}]"
                outcome = _conclusion(lo, hi, observed, paper, at_least=criterion == "≥" and metric in criteria)
            lines.append(_row([comparison, _direction_metric(metric, metric in informational), *cells,
                               "–" if observed is None else f"{observed:+.3f}", interval, f"{paper:+.3f}", outcome]))
    return lines


def table5(df: pd.DataFrame) -> str:
    """Markdown report: one row per variant and lambda (``mean ± std`` over seeds) followed by the paper's
    and the notebook's numbers where they belong, the Δ to Table 5 and the spec section 8 performance
    verdict; the caveats of the comparison (``CAVEATS``); then the direction checks of spec section 8 for
    explanations and bias, each difference with Welch's 95% interval over the seeds."""
    summary = summarize(df)
    header = ["Mô hình [Attn]", "seed (3 lớp/2 lớp)", *HEADERS, "Δ F1", "Δ AUROC", "§8 hiệu năng"]
    lines = [
        f"# Kết quả tái lập HateXplain — {PAPER_TABLE}",
        "",
        "Mỗi biến thể ở mỗi λ một dòng `mean ± std` qua các seed (std mẫu, ddof=1). Hiệu năng và ERASER lấy từ các "
        "lượt 3 lớp, GMB từ các lượt 2 lớp; cột seed ghi số lượt 3 lớp/2 lớp, và ô nào lấy trung bình trên số seed "
        "khác số đó thì ghi thêm `(n=k)`. Dưới dòng là số của bài báo (Table 5 của bản AAAI 2021 mà repo trích, cũng "
        "là Table 6 của arXiv v2: hai bản cùng số liệu; chỉ dưới cấu hình của bài báo: λ = 100 với các mô hình "
        "HateXplain) và số notebook của repo gốc (`–` = notebook không báo cáo; notebook chạy BERT-HateXplain với "
        "λ = 0.001 nên số của nó đứng dưới dòng λ = 0.001).",
        "",
        f"Cột `§8 hiệu năng` (spec §8): `đạt` khi |Δ| ≤ {TOLERANCE} cho cả macro-F1 lẫn AUROC, với Δ = trung bình "
        "làm tròn 3 chữ số như bài báo trừ số của bài báo (cột Δ F1, Δ AUROC). Chỉ xét trung bình "
        f"{VERDICT_SEEDS} seed của các dòng BiRNN, BiRNN-Attn, BiRNN-HateXplain (λ = 100), BERT và BERT-HateXplain "
        f"(λ = 100); `– (n=k)` = chưa đủ {VERDICT_SEEDS} seed. R0 là một checkpoint: chỉ ghi Δ. Dòng λ = 0.001 chỉ "
        "so với notebook.",
        "",
        NOTEBOOK_SOURCES,
    ]
    for caveat in CAVEATS:
        lines += ["", caveat]
    lines += ["", _row(header), "|" + "|".join(["---"] * len(header)) + "|"]
    blank = [""] * (len(header) - 2 - len(METRICS))
    for _, row in summary.iterrows():
        variant, lam = row["variant"], row["att_lambda"]
        paper = paper_values(variant, lam)
        cells = [_cell(row[f"{m}_mean"], row[f"{m}_std"], row[f"{m}_n"],
                       row["runs_2c" if m in BIAS_METRICS else "runs_3c"]) for m in METRICS]
        deltas = [_delta_to_paper(row, metric, paper) for metric in VERDICT_METRICS]
        lines.append(_row([_label(variant, lam), f"{row['runs_3c']}/{row['runs_2c']}", *cells, *deltas,
                           _verdict(row, paper)]))
        for label, values in (("↳ bài báo (Table 5)", paper), ("↳ notebook repo", _notebook_values(variant, lam))):
            if values is not None:
                lines.append(_row([label, "–", *("–" if v is None else f"{v:.3f}" for v in values), *blank]))
    lines += [
        "",
        "## Kiểm tra cùng chiều (spec §8: giải thích và bias)",
        "",
        "Δ = hiệu của hai trung bình seed (mô hình HateXplain trừ mô hình đối chứng), mỗi trung bình làm tròn 3 chữ "
        "số như bài báo; `Δ bài báo` là hiệu tương ứng trong Table 5. `CI 95% của Δ` là khoảng Welch t của hiệu hai "
        "trung bình qua các seed (`scipy.stats.ttest_ind` với `equal_var=False`, trên số chưa làm tròn). `Kết luận`: "
        "`cùng chiều` khi CI không chứa 0 và cùng dấu với Δ bài báo; `ngược chiều` khi CI không chứa 0 và khác dấu; "
        "`không phân biệt được với nhiễu seed` khi CI chứa 0; `không đủ seed` khi một bên có dưới "
        f"{DIRECTION_MIN_SEEDS} seed (`n=` số seed của hai bên); `bài báo không chênh` khi Δ bài báo bằng 0. Tiêu chí "
        "của §8 là Token F1 và AUPRC cho BiRNN (mô hình HateXplain hơn đối chứng) và ba cột GMB cho BERT "
        "(BERT-HateXplain ≥ BERT: Δ bằng 0 cũng đạt, ghi `đạt (≥): không chênh`); các cột ERASER khác chỉ để tham "
        "khảo. Suff. ↓: thấp hơn là tốt hơn, nên Δ dương của Suff. (ở bài báo cũng như ở đây) nghĩa là mô hình "
        "HateXplain kém hơn; `cùng chiều` chỉ nói hai dấu trùng nhau.",
        "",
        *_direction_lines(df, summary),
        "",
    ]
    return "\n".join(lines)


def _ci_cell(value: float, lo: float, hi: float, n_valid: float = np.nan, n_boot: float = np.nan) -> str:
    """``value [lo, hi]``, the CI left out when the run stores none; with resample counts, ``[–]`` for a CI
    without valid resample and ``(valid/total)`` after it."""
    if pd.isna(value):
        return "–"
    text = f"{value:.3f}"
    if not (pd.isna(lo) or pd.isna(hi)):
        text += f" [{lo:.3f}, {hi:.3f}]"
    elif not pd.isna(n_valid):
        text += " [–]"
    if not (pd.isna(n_valid) or pd.isna(n_boot)):
        text += f" ({int(n_valid)}/{int(n_boot)})"
    return text


def _runs_frame(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` as ``runs.md`` and ``runs.csv`` list it: lambda and seed of the released checkpoint (R0) left blank,
    since it publishes neither (its config only holds the ``TrainConfig`` defaults, lambda 0 and seed 42)."""
    out = df.astype({"seed": "Int64"})
    released = out["variant"] == RELEASED
    out.loc[released, "att_lambda"] = np.nan
    out.loc[released, "seed"] = pd.NA
    return out


def runs_table(df: pd.DataFrame) -> str:
    """Markdown list of every run of ``df`` (``collect``): the 3-class runs with their test scores and 95%
    bootstrap CIs and their ERASER scores, then the 2-class runs with their test scores, CIs and GMB values
    with their CIs and valid-resample counts; lambda and seed of the released checkpoint read ``–``."""
    performance = [f"{HEADER_OF[m]} [CI 95%]" for m in TEST_CI_METRICS]
    sections = (
        (3, "## Lượt 3 lớp: hiệu năng và ERASER [Attn]", [HEADER_OF[m] for m in ERASER_METRICS]),
        (2, "## Lượt 2 lớp: hiệu năng và bias", [f"{HEADER_OF[m]} [CI 95%] (hợp lệ/tổng)" for m in BIAS_METRICS]),
    )
    lines = [
        "# Kết quả từng lượt",
        "",
        "Mỗi lượt đã xong của kế hoạch một dòng (đúng các lượt mà bảng tái lập Table 5, `table5_reproduction.md`, lấy "
        "trung bình). Khoảng tin cậy 95% bootstrap trên tập test: hiệu năng lấy từ `result.json` (khoá `test_ci`), "
        "GMB lấy từ `bias_scores.json` (khoá `ci`) kèm số lần lấy mẫu lại hợp lệ / tổng số (`[–]` = không lần nào hợp "
        "lệ). Lượt không lưu CI chỉ ghi giá trị; `–` = lượt không có số này. Điểm ERASER không có CI: độ bất định của "
        "chúng chỉ là độ lệch chuẩn giữa các seed trong `table5_reproduction.md`.",
        "",
        f"Dòng `{RELEASED}` (R0) ghi λ và seed là `–`: checkpoint phát hành không công bố λ và seed. Cấu hình của lượt "
        "này chỉ giữ giá trị mặc định (λ = 0, seed 42), nên tên lượt mang `lam0_s42`.",
    ]
    frame = _runs_frame(df)
    for num_classes, title, extra in sections:
        header = ["run id", "biến thể", "λ", "lớp", "seed", "epoch chọn", *performance, *extra]
        lines += ["", title, "", _row(header), "|" + "|".join(["---"] * len(header)) + "|"]
        for _, run in frame[frame.num_classes == num_classes].iterrows():
            cells = [_ci_cell(run[m], run[f"{m}_ci_lo"], run[f"{m}_ci_hi"]) for m in TEST_CI_METRICS]
            if num_classes == 3:
                cells += ["–" if pd.isna(run[m]) else f"{run[m]:.3f}" for m in ERASER_METRICS]
            else:
                cells += [_ci_cell(run[m], run[f"{m}_ci_lo"], run[f"{m}_ci_hi"], run[f"{m}_n_valid"], run["gmb_n_boot"])
                          for m in BIAS_METRICS]
            lam = "–" if pd.isna(run["att_lambda"]) else f"{run['att_lambda']:g}"
            seed = "–" if pd.isna(run["seed"]) else str(int(run["seed"]))
            epoch = "–" if pd.isna(run["best_epoch"]) else str(int(run["best_epoch"]))
            lines.append(_row([run["run_id"], run["variant"], lam, str(num_classes), seed, epoch, *cells]))
    lines.append("")
    return "\n".join(lines)


def write(df: pd.DataFrame, out_dir: Path | None = None) -> tuple[Path, ...]:
    """Write ``table5_reproduction.md`` (``table5``), ``table5_reproduction.csv`` (``summarize``), ``runs.md``
    (``runs_table``) and ``runs.csv`` (``df`` as ``runs_table`` lists it, the CIs included) into ``out_dir``
    (default ``paths.results_dir()``), each atomically and with LF line ends on every platform; returns the four
    paths in that order."""
    out_dir = Path(out_dir) if out_dir is not None else paths.results_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    md, csv = out_dir / TABLE_FILE, out_dir / CSV_FILE
    runs_md, runs_csv = out_dir / RUNS_TABLE_FILE, out_dir / RUNS_CSV_FILE
    paths.write_atomic(md, table5(df).encode("utf8"))
    paths.write_atomic_with(csv, lambda tmp: summarize(df).to_csv(tmp, index=False, lineterminator="\n"))
    paths.write_atomic(runs_md, runs_table(df).encode("utf8"))
    paths.write_atomic_with(runs_csv, lambda tmp: _runs_frame(df).to_csv(tmp, index=False, lineterminator="\n"))
    return md, csv, runs_md, runs_csv


def recorded_run_ids(out_dir: Path) -> list[str]:
    """The run ids that the ``runs.csv`` in ``out_dir`` lists (as ``write`` writes it); empty without that file.
    Raises ``ValueError`` naming the file when it is there but cannot be read as one (empty, malformed, or without
    a ``run_id`` column)."""
    path = Path(out_dir) / RUNS_CSV_FILE
    if not path.is_file():
        return []
    try:
        return pd.read_csv(path, usecols=["run_id"], dtype=str)["run_id"].dropna().tolist()
    except ValueError as err:  # pandas' EmptyDataError and ParserError are ValueErrors too
        raise ValueError(f"{path} cannot be read as the {RUNS_CSV_FILE} that hx table writes "
                         f"({type(err).__name__}: {err})") from err
