"""Archive the finished runs of a runs folder into the committed layout of ``results/``, from which ``hx table``,
``scripts/error_analysis.py`` and ``scripts/report_tables.py`` rebuild every table (README, "Dựng lại bảng từ
``results/``").

Layout: ``<out>/<block>/<run_id>/`` for each run that a preset of ``scripts/run_matrix.py`` plans, ``<block>`` being the
first preset of ``run_matrix.PRESET_NAMES`` that plans it (the conditional presets come last there, so that the seed-42
three-class run of an arm at its lambda* stays in its grid's block, ``opt2_birnn`` or ``opt2_bert_lambda``), and
``<out>/r0/`` for the evaluation of the released checkpoint (``<runs>/r0``). The record of each choice of lambda*
(``selection.SELECTION_FILES``, at the root of the runs folder) goes beside its conditional block:
``<out>/opt2_birnn_best/lambda_selection.json``, ``<out>/opt2_bert_best/lambda_selection_bert_hatexplain.json``.

Per run, the files of ``kaggle_r2.RUN_FILES`` that it holds: a JSON file with LF line ends; any other file (the
per-post ``.jsonl`` files that the tables and the error analysis read, and the ``colab.log`` of a GPU run) with LF line
ends and gzipped as ``<name>.gz``, deterministically (``gz``: level 9, mtime 0, no file name), so that archiving the
same runs again gives the same bytes. No ``model.pt``, and no post text: the per-post files hold ids, labels,
probabilities and token positions.

Before anything is written, each of these is a problem, printed as ``PROBLEM ...``, and then nothing is written (exit
code 1): a planned run whose folder is there but which is not complete (``kaggle_r2._state``: a finished run's
``result.json`` and every file of ``kaggle_r2.expected_files``), a JSON file that does not parse, a conditional block
with runs but without the record of its choice, a preset that cannot be planned for another reason than an incomplete
lambda grid (``selection.GridIncomplete``: that preset waits, and its line says so). A planned run without a folder is
not archived; the line of its preset counts the runs it plans and those archived in its block. Nothing in the runs
folder is written.

``--check`` writes nothing and compares instead: every file that the archive would hold must be in ``<out>`` with the
same bytes, an archived run's folder must hold no other file, and no block's folder may hold a run that the archive
places in another block (a folder of a run that the runs folder does not hold, as a GPU run beside a CPU-only runs
folder, is left alone); each difference is a problem. The last line gives the runs and files of the archive and the
size it adds to ``<out>`` (with ``--check``, the size it holds).

Usage: ``python scripts/archive_runs.py <runs_dir> <out_dir> [--check]``, e.g. ``python scripts/archive_runs.py runs
results``.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import kaggle_r2  # the definition of a whole run (stdlib only), beside this script
import run_matrix  # this repository's presets, beside this script

from hxrepro import paths, selection
from hxrepro.cli import tolerant_console

RELEASED = "r0"  # the evaluation of the released checkpoint: <runs>/r0, archived as <out>/r0


def lf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def gz(data: bytes) -> bytes:
    """``data`` gzipped deterministically: compression level 9, mtime 0 and no file name in the header."""
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=buffer, mtime=0) as fh:
        fh.write(data)
    return buffer.getvalue()


def archived_files(run_dir: Path) -> dict[str, bytes]:
    """The files of the run in ``run_dir`` as the archive keeps them, by name (module docstring): each file of
    ``kaggle_r2.RUN_FILES`` that it holds, a JSON file with LF line ends, any other one gzipped as ``<name>.gz``.
    Raises ``ValueError`` naming a JSON file that does not parse."""
    files = {}
    for name in kaggle_r2.RUN_FILES:
        path = Path(run_dir) / name
        if not path.is_file():
            continue
        data = lf(path.read_bytes())
        if name.endswith(".json"):
            _check_json(path, data)
            files[name] = data
        else:
            files[f"{name}.gz"] = gz(data)
    return files


def _check_json(path: Path, data: bytes) -> None:
    try:
        json.loads(data)
    except ValueError as err:  # not UTF-8 JSON
        raise ValueError(f"{path} is no JSON file ({err})") from None


class Archive(NamedTuple):
    """What archiving a runs folder gives: the archive's files by path relative to its folder, the block of each run
    archived, one line per preset, and the problems that stop it."""

    files: dict[Path, bytes]
    blocks: dict[str, str]
    lines: list[str]
    problems: list[str]


def plan_archive(runs_dir: Path) -> Archive:
    """The archive of the runs in ``runs_dir`` (module docstring), nothing written."""
    runs_dir = Path(runs_dir)
    blocks: dict[str, str] = {}
    seen: set[str] = set()
    lines: list[str] = []
    problems: list[str] = []
    for preset in run_matrix.PRESET_NAMES:
        try:
            configs = run_matrix.plan(preset, runs_dir=runs_dir)
        except selection.GridIncomplete as err:  # a conditional block before its lambda grid is complete
            lines.append(f"{preset}: not planned yet ({err})")
            continue
        except ValueError as err:
            problems.append(f"{preset} cannot be planned from {runs_dir}: {err}")
            continue
        archived = 0
        for cfg in configs:
            run = runs_dir / cfg.run_id
            if cfg.run_id in seen or not run.is_dir():  # archived in an earlier block, or not run
                continue
            seen.add(cfg.run_id)
            state = kaggle_r2._state(run)
            if state != "complete":
                problems.append(f"{run}: {state} (planned by {preset}): finish the run, or move it out of {runs_dir}")
                continue
            blocks[cfg.run_id] = preset
            archived += 1
        lines.append(f"{preset}: {len(configs)} planned, {archived} archived here")
    files: dict[Path, bytes] = {}
    for run_id, block in blocks.items():
        try:
            files.update({Path(block, run_id, name): data
                          for name, data in archived_files(runs_dir / run_id).items()})
        except ValueError as err:
            problems.append(str(err))
    released = runs_dir / RELEASED
    if not released.is_dir():
        lines.append(f"{RELEASED}: not in {runs_dir}")
    elif not (released / kaggle_r2.RESULT_FILE).is_file():
        problems.append(f"{released}: no {kaggle_r2.RESULT_FILE} (run hx r0, then its Davidson evaluation)")
    else:
        try:
            files.update({Path(RELEASED, name): data for name, data in archived_files(released).items()})
        except ValueError as err:
            problems.append(str(err))
        lines.append(f"{RELEASED}: archived")
    for block, variant in run_matrix.BEST_LAMBDA_PRESETS.items():
        record = runs_dir / selection.SELECTION_FILES[variant]
        if record.is_file():
            data = lf(record.read_bytes())
            try:
                _check_json(record, data)
                files[Path(block, record.name)] = data
            except ValueError as err:
                problems.append(str(err))
        elif block in blocks.values():
            problems.append(f"{block}: {list(blocks.values()).count(block)} runs but no {record.name} in {runs_dir}: "
                            "the matrix that ran the block records its choice of lambda* there")
    return Archive(files, blocks, lines, problems)


def differences(archive: Archive, out_dir: Path) -> list[str]:
    """How ``out_dir`` differs from ``archive``: each file of the archive missing from it or holding other bytes, each
    other file or folder in the folder of an archived run, and each folder of a block that holds a run the archive
    places in another block (an earlier placement). A folder of a run that the runs folder does not hold (the GPU's,
    beside a CPU-only runs folder) is no difference."""
    out_dir = Path(out_dir)
    found = []
    for path, data in sorted(archive.files.items()):
        target = out_dir / path
        if not target.is_file():
            found.append(f"missing {target}")
        elif target.read_bytes() != data:
            found.append(f"differs {target}")
    # the folders of the runs: <block>/<run_id> and r0 (a record lies in its block's folder, among other runs)
    folders = {path.parent for path in archive.files if len(path.parts) == 3 or path.parts[0] == RELEASED}
    for folder in sorted(folders):
        if (out_dir / folder).is_dir():
            found += [f"extra {path}" for path in sorted((out_dir / folder).iterdir())
                      if folder / path.name not in archive.files]
    for block in run_matrix.PRESET_NAMES:
        if (out_dir / block).is_dir():
            found += [f"misplaced {path}: the archive places run {path.name} in {archive.blocks[path.name]}"
                      for path in sorted((out_dir / block).iterdir())
                      if path.is_dir() and archive.blocks.get(path.name, block) != block]
    return found


def write(archive: Archive, out_dir: Path) -> tuple[int, int]:
    """Write the files of ``archive`` into ``out_dir`` that it lacks or holds with other bytes, each atomically; the
    number of files written and the bytes they add to ``out_dir``."""
    written = added = 0
    for path, data in sorted(archive.files.items()):
        target = Path(out_dir) / path
        old = target.read_bytes() if target.is_file() else None
        if old == data:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.write_atomic(target, data)
        written += 1
        added += len(data) - (0 if old is None else len(old))
    return written, added


def _size(n: int) -> str:
    return f"{n:,} bytes ({n / 1e6:.1f} MB)"


def main(argv: Sequence[str] | None = None) -> int:
    tolerant_console()
    parser = argparse.ArgumentParser(description="Archive the finished runs of a runs folder into results/'s layout "
                                                 "(<block>/<run_id>/), or check an archive against them.")
    parser.add_argument("runs_dir", type=Path, help="the runs folder, e.g. runs")
    parser.add_argument("out_dir", type=Path, help="the archive folder, e.g. results")
    parser.add_argument("--check", action="store_true",
                        help="write nothing: compare the archive in out_dir with what archiving the runs gives")
    args = parser.parse_args(argv)
    if not args.runs_dir.is_dir():
        print(f"archive_runs.py: error: {args.runs_dir} is no directory of runs", file=sys.stderr)
        return 1
    archive = plan_archive(args.runs_dir)
    print("\n".join(archive.lines))
    problems = archive.problems + (differences(archive, args.out_dir) if args.check else [])
    for problem in problems:
        print(f"PROBLEM {problem}")
    total = sum(len(data) for data in archive.files.values())
    summary = f"{len(archive.blocks)} runs{' and r0' if Path(RELEASED, kaggle_r2.RESULT_FILE) in archive.files else ''}"
    if problems:
        print(f"{summary}: {len(problems)} problem{'' if len(problems) == 1 else 's'}; nothing written")
        return 1
    if args.check:
        print(f"{summary}, {len(archive.files)} files: {args.out_dir} holds each of them, {_size(total)}")
        return 0
    written, added = write(archive, args.out_dir)
    print(f"{summary}, {len(archive.files)} files, {written} written: the archive adds {_size(added)} to "
          f"{args.out_dir} and holds {_size(total)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
