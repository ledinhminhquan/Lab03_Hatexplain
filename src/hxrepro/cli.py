"""The ``hx`` command: data, train, explain, bias, r0, crosseval and table.

Heavy imports (torch, transformers) happen inside the handlers, so ``hx --help`` is instant and the
run matrix can import this module on a machine that only plans runs. ``train_run``, ``explain_run``,
``bias_run`` and ``crosseval_run`` are the steps the commands (and ``scripts/run_matrix.py``) share;
``normal_attention_run`` writes, for a run explained before it existed, what ``explain_run`` now also writes.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from hxrepro import paths
from hxrepro.config import TrainConfig, load_config

RESULT_FILE = "result.json"
MODEL_FILE = "model.pt"
PREDICTIONS_FILE = "test_predictions.jsonl"


def train_run(cfg: TrainConfig, out_dir: Path) -> dict:
    """Train ``cfg`` into ``out_dir`` (see ``train.run``)."""
    from hxrepro import train

    return train.run(cfg, Path(out_dir))


def finished_result(run_dir: Path) -> dict | None:
    """The ``result.json`` of the finished run in ``run_dir`` (a JSON object with a ``test`` key; training
    writes it last), or ``None`` when ``run_dir`` holds no finished run."""
    try:
        result = json.loads((Path(run_dir) / RESULT_FILE).read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    return result if isinstance(result, dict) and "test" in result else None


def _hatexplain_run(run_dir: Path, step: str, num_classes: int) -> tuple[dict, TrainConfig]:
    """``(result, cfg)``: the ``result.json`` of the finished run in ``run_dir`` and its configuration, for ``step``, a
    step that only a run trained by ``hx train`` on HateXplain with ``num_classes`` classes can take (explanations and
    the normal posts' attention: 3; bias: 2), as it scores the run against HateXplain's rationales or target
    communities. Raises ``ValueError``, before any data is read or file written, for R0's folder (the released
    checkpoint, which has no ``model.pt``: ``hx r0`` evaluates and explains it), for a run trained on another dataset
    (``hx crosseval`` scores it on its own test split) and for a run of another number of classes."""
    from hxrepro.evaluate.crossdata import R0_VARIANT

    result = json.loads((run_dir / RESULT_FILE).read_text(encoding="utf8"))
    cfg = TrainConfig(**result["config"])
    if cfg.variant == R0_VARIANT:
        raise ValueError(f"{step} takes a run trained by hx train, and {run_dir} holds R0, the released checkpoint "
                         "(no model.pt): `hx r0` evaluates and explains it")
    if cfg.dataset != "hatexplain":
        raise ValueError(f"{step} needs a run trained on HateXplain, whose rationales and target communities it scores "
                         f"against, and {run_dir} was trained on {cfg.dataset}: `hx crosseval --run {run_dir}` scores "
                         "it on its own test split")
    if cfg.num_classes != num_classes:
        raise ValueError(f"{step} needs a {num_classes}-class run, {run_dir} has num_classes={cfg.num_classes}")
    return result, cfg


def _load_run_model(run_dir: Path, step: str):
    """``(cfg, data, model)`` of the finished 3-class HateXplain run in ``run_dir``: the configuration of its
    ``result.json``, its ``train.prepare`` data and its model rebuilt from ``model.pt`` on the configuration's device,
    as ``explain_run`` and ``normal_attention_run`` (named ``step`` in errors) score it. Raises ``ValueError`` for a run
    that the step cannot take (``_hatexplain_run``: R0's folder, a Davidson run, a 2-class run), before reading any
    data, or for one trained on another aligned cache than the one there now (``train.check_run_cache``)."""
    import torch

    from hxrepro import train
    from hxrepro.models.factory import build_model

    result, cfg = _hatexplain_run(run_dir, step, 3)
    data = train.prepare(cfg)
    train.check_run_cache(result, data)
    device = train.resolve_device(cfg.device)
    model = build_model(cfg, None if data.vocab is None else data.vocab.embeddings).to(device)
    model.load_state_dict(torch.load(run_dir / MODEL_FILE, map_location=device))
    return cfg, data, model


def _write_normal_attention(run_dir: Path, cfg: TrainConfig, data, model) -> Path:
    """Write ``explain.attention_records`` of the normal test posts of ``data`` into ``run_dir`` (atomically, ``\\n``
    line ends, one line per post) and return the file's path (``normal_attention_run``)."""
    from hxrepro.data.batching import LABELS
    from hxrepro.evaluate import explain

    normal = LABELS[3].index("normal")
    lines = explain.attention_records(model, cfg, [e for e in data.examples["test"] if e.label == normal])
    path = Path(run_dir) / explain.NORMAL_ATTENTION_FILE
    paths.write_atomic(path, "".join(json.dumps(line, allow_nan=False) + "\n" for line in lines).encode("utf8"))
    return path


def normal_attention_run(run_dir: Path, *, force: bool = False) -> Path:
    """The [Attn] scores of the normal test posts of a finished 3-class run, which no explanation covers, written to
    ``attention_normal.jsonl`` (``explain.NORMAL_ATTENTION_FILE``) beside it; returns its path.

    The model is rebuilt as ``explain_run`` rebuilds it (``_load_run_model``), and the posts are scored by the pass
    over whole posts that the toxic posts' explanations come from (``explain.attention_records``): one line per normal
    test post, in dataset order, with ``post_id``, ``label`` (the class index), ``scores`` (the quantity of
    ``soft_rationale_predictions``) and for BERT ``attention_heads`` (every head of the layer), 6 significant digits.
    ``explain_run`` writes the same file; this function serves a run explained before it did. Raises
    ``FileExistsError`` when the file exists, unless ``force``.
    """
    from hxrepro.evaluate import explain

    run_dir = Path(run_dir)
    path = run_dir / explain.NORMAL_ATTENTION_FILE
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists already; pass force=True to score the normal test posts again")
    return _write_normal_attention(run_dir, *_load_run_model(run_dir, "normal-post attention"))


def explain_run(run_dir: Path) -> dict:
    """[Attn] explanations and ERASER scores of a finished 3-class run.

    Rebuilds the model of ``run_dir/result.json`` from ``model.pt`` (``_load_run_model``), writes the attention on the
    normal test posts (``attention_normal.jsonl``, as ``normal_attention_run``, replacing an earlier one), explains the
    toxic test posts (a BERT run's records with every head of the layer, ``attention_heads``) and writes
    ``explanations_top5.jsonl`` and, last, ``eraser_scores.json`` beside it: the file that marks the step as done for
    the run matrix, so that every other file of the step is written before it. Returns the ERASER scores.
    """
    from hxrepro.data import align
    from hxrepro.data.batching import LABELS
    from hxrepro.evaluate import eraser, explain

    run_dir = Path(run_dir)
    cfg, data, model = _load_run_model(run_dir, "explain")
    _write_normal_attention(run_dir, cfg, data, model)
    normal = LABELS[3].index("normal")
    test = data.examples["test"]
    toxic = [e for e in test if e.label != normal]
    records, stats = explain.explanation_records(model, cfg, toxic, attention_heads=cfg.model == "bert")
    test_ids = {e.post_id for e in test}  # with cfg.limit only these posts are explained
    aligned = [p for p in align.load_cache("bert" if cfg.model == "bert" else "word").values()
               if p.split != "test" or p.post_id in test_ids]
    with tempfile.TemporaryDirectory() as tmp:
        eraser.write_ground_truth(aligned, Path(tmp))
        return eraser.score_explanations(records, stats, Path(tmp), run_dir)


def bias_run(run_dir: Path) -> dict:
    """Community bias AUCs and GMB of a finished 2-class HateXplain run (``_hatexplain_run`` refuses any other run
    before reading data); writes ``bias_scores.json`` into ``run_dir``."""
    from hxrepro.data.dataset import load_divisions, load_posts
    from hxrepro.evaluate.bias import bias_report

    run_dir = Path(run_dir)
    _hatexplain_run(run_dir, "bias", 2)
    return bias_report(run_dir / PREDICTIONS_FILE, load_posts(), load_divisions())


def crosseval_run(run_dir: Path) -> dict:
    """Cross-dataset evaluation of a finished run on Davidson's test split (see ``crossdata.cross_evaluate``).

    Scores the model of ``run_dir`` (R0's: the released checkpoint) on the test tweets, encoded as the run encodes
    its inputs, and writes ``davidson_eval.json`` and ``test_predictions_davidson.jsonl`` beside it. Returns what
    ``davidson_eval.json`` holds.
    """
    from hxrepro.evaluate import crossdata

    return crossdata.cross_evaluate(Path(run_dir))


def _cmd_data(args: argparse.Namespace) -> None:
    from hxrepro.data import align, davidson, glove
    from hxrepro.data.download import fetch_hatexplain

    paths.ensure_hf_home()  # before transformers is imported by the BERT cache
    fetch_hatexplain()
    if args.cache_from:
        source = Path(args.cache_from)
        modes = [mode for mode in align.MODES if any((source / f"aligned_{mode}{suffix}").exists()
                                                      for suffix in (".jsonl.gz", ".report.json"))]
        if not modes:
            raise SystemExit(f"hx data: error: {source} holds no aligned cache (aligned_<mode>.jsonl.gz, or "
                             "aligned_<mode>.jsonl, and aligned_<mode>.report.json)")
        for mode in modes:
            try:
                report = align.install_cache(source, mode)
            except ValueError as err:
                raise SystemExit(f"hx data: error: {err}") from err
            print(f"cache {mode}: installed from {source}, {report['n_posts']} posts, "
                  f"cache_sha256 {report['cache_sha256']}")
    else:
        for mode in ("word", "bert"):
            report = align.build_cache(mode)
            print(f"cache {mode}: {report['n_posts']} posts, {report['n_mask_adjusted']} masks adjusted")
    if args.davidson:  # after the HateXplain caches: the tweets of HateXplain posts are left out of Davidson's test
        for mode in align.MODES:
            report = davidson.build_cache(mode)
            n = report["n_by_split"]
            print(f"davidson cache {mode}: {report['n_posts']} tweets, train/val/test {n['train']}/{n['val']}/"
                  f"{n['test']}, {report['n_overlap_removed_from_test']} left out of test as HateXplain duplicates, "
                  f"{report['n_empty_after_preprocessing']} empty after preprocessing")
    if args.glove:
        glove.download_glove()
        words = {w for p in align.load_cache("word").values() if p.split == "train" for w in p.tokens}
        with_vector = words & glove.cached_subset(words).keys()  # the subset also holds "unk", which is no train word
        print(f"GloVe subset: {len(with_vector)} of {len(words)} training words")


def _cmd_train(args: argparse.Namespace) -> None:
    overrides = {name: value for name, value in (
        ("seed", args.seed), ("num_classes", args.num_classes), ("att_lambda", args.att_lambda),
        ("epochs", args.epochs), ("limit", args.limit), ("mode", args.mode), ("att_loss", args.att_loss),
        ("tau", args.tau), ("class_weights", args.class_weights)) if value is not None}
    cfg = load_config(Path(args.config), **overrides)
    if args.out:
        out = Path(args.out)
    else:
        out = (paths.smoke_runs_dir() if cfg.is_smoke else paths.runs_dir()) / cfg.run_id
    if not args.force and finished_result(out) is not None:
        raise SystemExit(f"hx train: error: {out} already holds a finished run; pass --force to train it again "
                         "(its model, predictions and scores are replaced) or choose another --out")
    train_run(cfg, out)
    print(f"run written to {out}")


def _cmd_explain(args: argparse.Namespace) -> None:
    print(json.dumps(explain_run(Path(args.run))["summary"], indent=2))


def _cmd_bias(args: argparse.Namespace) -> None:
    report = bias_run(Path(args.run))
    print(json.dumps({"gmb": report["gmb"], "ci": report["ci"]}, indent=2))


def _cmd_r0(args: argparse.Namespace) -> None:
    out = Path(args.out) if args.out else paths.runs_dir() / "r0"
    if not args.force and finished_result(out) is not None:
        raise SystemExit(f"hx r0: error: {out} already holds a finished evaluation; pass --force to evaluate again "
                         "(its result, predictions and scores are replaced) or choose another --out")
    from hxrepro import r0_checkpoint

    result = r0_checkpoint.run(out)
    print(json.dumps({"test": {k: v for k, v in result["test"].items() if k != "confusion"},
                      "eraser": result["eraser"]}, indent=2))


def _cmd_crosseval(args: argparse.Namespace) -> None:
    from hxrepro.evaluate.crossdata import CROSS_FILE, CROSS_PREDICTIONS

    run = Path(args.run)
    if not args.force and (run / CROSS_FILE).exists():
        raise SystemExit(f"hx crosseval: error: {run} already holds {CROSS_FILE}; pass --force to evaluate again (its "
                         f"{CROSS_FILE} and {CROSS_PREDICTIONS} are replaced)")
    scores = crosseval_run(run)
    summary = {block: {k: v for k, v in scores[block]["performance"].items() if k != "confusion"}
               for block in ("three_class", "binary") if block in scores}
    if "faithfulness" in scores:
        summary["faithfulness"] = scores["faithfulness"]
    print(json.dumps(summary, indent=2))


def _cmd_table(args: argparse.Namespace) -> None:
    from hxrepro import analysis_tables, report

    roots = [Path(root) for root in args.runs] if args.runs else [paths.runs_dir()]
    if args.runs:  # a mistyped path of a long --runs list would drop its runs silently, whatever --force is
        report.check_roots(roots)
    out = Path(args.out) if args.out else paths.results_dir()
    where = ", ".join(str(root) for root in roots)
    df = report.collect(roots)
    kept = {}  # the phase-2 tables in --out, whose rows a rebuild must not lose
    if not args.force:  # the tables in --out are committed: never drop a run they list unasked
        if df.empty:
            raise SystemExit(f"hx table: error: no finished planned run in {where}; nothing written to {out} "
                             "(pass --force to write tables without runs)")
        try:
            recorded = report.recorded_run_ids(out)
        except ValueError as err:  # a broken runs.csv tells no recorded run: never taken for none
            raise SystemExit(f"hx table: error: {err}; nothing written (pass --force to replace the tables)") from err
        missing = sorted(set(recorded) - set(df["run_id"]))
        if missing:  # by id, not by count: as many runs or more (R2's runs alone) can still lack recorded ones
            raise SystemExit(f"hx table: error: {len(df)} runs in {where} lack {len(missing)} of the {len(recorded)} "
                             f"that {out / report.RUNS_CSV_FILE} lists (missing: {', '.join(missing)}); nothing "
                             "written. Name every directory that holds them in --runs (the committed copies: --runs "
                             "results/r0 results/r1 ...), or pass --force to replace the tables")
        try:
            kept = analysis_tables.kept_tables(out)
        except ValueError as err:  # a broken table CSV, or a key in two rows, tells no row: never taken for none
            raise SystemExit(f"hx table: error: {err}; nothing written (pass --force to replace the tables)") from err
    # every table is made before any is written, each with one row per key: an error leaves --out as it was
    tables = analysis_tables.build(roots)
    losses = analysis_tables.table_losses(kept, tables, out)
    if losses:  # row by row, as Table 5's guard goes by run id: the phase-2 runs are no runs of runs.csv
        raise SystemExit(f"hx table: error: built from the runs in {where}, the phase-2 tables would lose part of what "
                         f"the tables in {out} record: {analysis_tables.describe_losses(losses)}; nothing written. "
                         "Name every directory that holds their runs in --runs, with their per-post files and the data "
                         "directory's caches, or pass --force to write the tables anyway")
    written = (*report.write(df, out), *analysis_tables.write(tables, out))
    print(f"{len(df)} runs -> {', '.join(str(path) for path in written)}")


def build_parser() -> argparse.ArgumentParser:
    """Parser of the ``hx`` command; each subcommand sets ``func`` to its handler."""
    parser = argparse.ArgumentParser(prog="hx", description="HateXplain reproduction (hxrepro).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("data", help="download the dataset and build the word and BERT caches")
    p.add_argument("--glove", action="store_true", help="also download GloVe 840B and cache its train-vocabulary subset")
    p.add_argument("--cache-from", metavar="DIR",
                   help="install the aligned caches in DIR (built elsewhere, e.g. shipped in the Kaggle bundle) "
                        "instead of building any; their hashes are checked")
    p.add_argument("--davidson", action="store_true",
                   help="also split Davidson et al. (2017) and build its word and BERT caches from "
                        "data/davidson/labeled_data.csv, which must be there (nothing is downloaded)")
    p.set_defaults(func=_cmd_data)

    p = sub.add_parser("train", help="train one configuration and score test once")
    p.add_argument("--config", required=True, help="YAML file under configs/")
    p.add_argument("--seed", type=int)
    p.add_argument("--num-classes", type=int, choices=(2, 3))
    p.add_argument("--lambda", dest="att_lambda", type=float, help="attention loss weight")
    p.add_argument("--mode", choices=("faithful", "paper"), help="ground truth, loss and embeddings (spec 5.3)")
    p.add_argument("--att-loss", choices=("auto", "faithful", "ce"),
                   help="attention loss of each supervised head: the original's log-softmax (faithful), the true "
                        "cross entropy (ce), or auto, the loss of --mode (default)")
    p.add_argument("--tau", type=float,
                   help="temperature of the ground-truth softmax, both modes (default 1; faithful mode: 1 / the "
                        "original's variance, which its code never applied)")
    p.add_argument("--class-weights", choices=("train", "test", "none"),
                   help="split the balanced class weights come from, or none (spec 5.4)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--limit", type=int, help="keep only the first N posts of every split (smoke test)")
    p.add_argument("--out", help="run directory (default: runs/<run_id>; runs/smoke/<run_id> for a run "
                                 "shortened by --limit or --epochs)")
    p.add_argument("--force", action="store_true", help="train again into a directory that holds a finished run")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("explain", help="[Attn] explanations and ERASER scores of a 3-class run")
    p.add_argument("--run", required=True, help="run directory")
    p.set_defaults(func=_cmd_explain)

    p = sub.add_parser("bias", help="Subgroup/BPSN/BNSP AUCs and GMB of a 2-class run")
    p.add_argument("--run", required=True, help="run directory")
    p.set_defaults(func=_cmd_bias)

    p = sub.add_parser("r0", help="evaluate the released BERT-HateXplain checkpoint")
    p.add_argument("--out", help="output directory (default: runs/r0)")
    p.add_argument("--force", action="store_true", help="evaluate again into a directory that holds a finished result")
    p.set_defaults(func=_cmd_r0)

    p = sub.add_parser("crosseval", help="score a finished run on the test split of Davidson et al. (2017) without "
                                         "training again (a run trained on Davidson: its own test split)")
    p.add_argument("--run", required=True, help="run directory (runs/r0: the released checkpoint)")
    p.add_argument("--force", action="store_true", help="evaluate again a run directory that holds davidson_eval.json")
    p.set_defaults(func=_cmd_crosseval)

    p = sub.add_parser("table", help="build Table 5 (AAAI 2021) = Table 6 (arXiv v2), the per-run table (with CIs) "
                                     "and the phase-2 tables (option2, ablation, davidson) from the finished runs")
    p.add_argument("--runs", nargs="+", metavar="PATH",
                   help="run directories, or directories that hold them (default: runs/); e.g. --runs results/r0 "
                        "results/r1 rebuilds Table 5 from the committed copies of its runs, and the phase-2 tables "
                        "also need the directories of the phase-2 runs (their committed copies under results/)")
    p.add_argument("--out", help="output directory (default: results/)")
    p.add_argument("--force", action="store_true",
                   help="write even when no run is found, when a run that the runs.csv in --out lists is missing, or "
                        "when the new phase-2 tables would lose part of what their CSV in --out records: a row, its "
                        "value, its interval, its label, or runs")
    p.set_defaults(func=_cmd_table)
    return parser


def tolerant_console() -> None:
    """Keep the encoding of stdout and stderr, but make them print what it cannot show as backslash escapes instead of
    failing: a piped Windows console is cp1252, and the tables name groups with λ and Vietnamese
    (``analysis_tables.collect`` prints the label of each run it leaves out)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``hx`` command with ``argv`` (default ``sys.argv``) on a console that cannot fail on a character
    (``tolerant_console``); returns the exit code. A ``ValueError`` or an ``OSError`` of the command (a missing file, an
    interrupted download, no network) is printed as one line, ``hx <command>: error: <message>``, with exit code 1;
    ``HX_TRACEBACK=1`` raises it instead, with its traceback."""
    tolerant_console()
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    try:
        args.func(args)
    except (ValueError, OSError) as err:  # OSError: FileNotFoundError, glove.IncompleteDownloadError, URLError
        if os.environ.get("HX_TRACEBACK") == "1":
            raise
        print(f"hx {args.command}: error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
