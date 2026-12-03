"""Helpers of the Colab notebook that makes every GPU run of phase 2 (``notebooks/colab_gpu.ipynb``, phase 2 spec
section 5): the runs of its stages (``STAGES``), presets of ``scripts/run_matrix.py`` in order of priority, one matrix
per run (``--only``), each run saved to Google Drive as soon as it ends. A conditional stage (``CONDITIONAL_STAGES``,
the conditional block of BERT-HateXplain's lambda) is planned only when its turn comes, from the lambda grid that the
stages before it trained into the runs directory; while that grid lacks runs, the stage waits.

The notebook's kernel imports this module from the installed bundle, beside ``kaggle_r2``, whose helpers it reuses
(the bundle, the data, the preflight, the matrix and its plan, the files of a finished run and whether a run holds
them all, ``kaggle_r2.run_state``, as the Kaggle checklist says it). Like ``kaggle_r2``, it uses the standard library
only and never imports ``hxrepro`` (whatever needs it runs in a new Python process), and every function takes the
absolute paths of the notebook's first cell and keeps no state between cells.

The preflight adds to Kaggle's (``preflight``) a tiny run of every other GPU configuration of the stages, made by the
bundle's matrix in the preflight's smoke folder (``smoke_matrix``), never in the runs directory, never on Drive.

The session's disk (``/content``) is wiped when the session ends, so what must last goes to the Drive folder
``drive_dir``. Its parent is never created: while Drive is not mounted it is missing, and a step that writes the
folder raises instead of filling a local one. Each file there is written whole into a temporary file of a name of its
own beside it, ``<name>.<random>.part``, then renamed over it (``_replace``), so that a file on Drive is the one from
before or from after a write, whatever stops the session:

- ``gpu_results_<stage>.zip``: per run of the stage, its ``kaggle_r2.RUN_FILES`` (never ``model.pt``; its log
  ``colab.log`` included) as ``<run_id>/<file>``, and for a conditional stage the record of its choice of lambda at
  the zip's root. ``append_run`` writes it again, whole, after every run. A missing zip beside a whole ``.part`` of it
  (a save whose rename never happened) is that ``.part``, renamed (``_adopt_part``).
- ``gpu_failures.json``: per stage, the runs that failed in the latest pass of ``run_stages`` that ran it, with what
  went wrong, or (no run id) why a conditional stage could not be planned.
- ``.session.json``: the pass of ``run_stages`` that works on the folder, which stops once another session's pass
  has replaced it, so that two sessions never overwrite each other's results.
- ``gpu_preflight.log``: what the latest preflight printed.

``restore`` copies into the runs directory the runs that a zip holds whole (every file that ``kaggle_r2.expected_files``
names for the config of their ``result.json``), and never replaces a run that is there already. ``run_stages`` makes
every planned run that is not done, each after a ``.matrix.lock`` that a dead matrix left in the runs directory is
removed (``_clear_dead_lock``), with what the kernel printed meanwhile in the run's ``colab.log``; a run that Drive
could not take is saved again after every later save that works. ``summary`` says per stage which runs are done
(whole on Drive), failed or not run, or that the stage waits for its lambda grid or could not be planned. Both warn,
blocking nothing, about runs that another commit of the code made than the bundle's. ``sync_drive``, the last cell,
uploads what Drive still holds back, and unmounts it.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import socket
import sys
import tempfile
import time
import traceback
import zipfile
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import BinaryIO, Callable, Iterator, Sequence, TextIO

import kaggle_r2

RESULTS_ZIP = "gpu_results_{stage}.zip"  # in drive_dir, one per stage
FAILURES_FILE = "gpu_failures.json"  # in drive_dir
SESSION_FILE = ".session.json"  # in drive_dir: the pass of run_stages that works on it
PREFLIGHT_LOG = "gpu_preflight.log"  # in drive_dir: what the latest preflight printed
RUN_LOG = "colab.log"  # in a run folder (one of kaggle_r2.RUN_FILES): what the kernel printed while it made the run
# scripts/run_matrix.py's LOCK_FILE, in the runs directory while a matrix works there: "pid N, started ...".
MATRIX_LOCK = ".matrix.lock"
LOCK_PID = re.compile(r"pid (\d+)")
LOCK_POLL = 10  # seconds between two looks at a lock whose matrix still runs
PROC = Path("/proc")  # Linux's process file system: what tells whether the matrix of a lock still runs
FLUSH_TIMEOUT_MS = 30 * 60 * 1000  # how long the last cell lets Drive upload what it holds back (its default: a day)
# Why a run whole in the runs directory is not done, and what saves it: in its failure and in the banners.
NOT_SAVED = ("whole in RUNS, not on Drive: before this session ends, run drive.mount('/content/drive', "
             "force_remount=True), then cell 6 again: it is saved, not made again")
SYNCED = ("Drive synced and unmounted: download the gpu_results_<stage>.zip files from drive.google.com now; to run "
          "any cell again, use Run all (cell 1 mounts Drive)")
LOCKED = "another run matrix"  # in what run_matrix.py says when another matrix holds the runs directory
RULE = "=" * 100  # above and below a banner
# The stages of the notebook's first cell, in order of priority (phase 2 spec section 5): the 39 registered BERT runs,
# then BERT-HateXplain's lambda sensitivity and its conditional block (section 12.1).
STAGES = ("r2", "opt2_bert", "davidson_bert", "opt2_bert_2x2", "ablation_bert", "opt2_bert_lambda", "opt2_bert_best")
# The conditional presets of scripts/run_matrix.py (BEST_LAMBDA_PRESETS), planned from the lambda grid in the runs
# directory, each with the record of its choice of lambda that its executing matrix writes there
# (hxrepro.selection.SELECTION_FILES): saved in the stage's zip, outside any run folder.
CONDITIONAL_STAGES = {"opt2_birnn_best": "lambda_selection.json",
                      "opt2_bert_best": "lambda_selection_bert_hatexplain.json"}
# The preflight's matrix smoke: beside kaggle_r2's smoke run (BERT-HateXplain as_run, 3 classes, explained and
# cross-evaluated), a tiny run of each other GPU configuration of the stages, made by the bundle's matrix as the
# stages make theirs: per stage, the run of its plan whose configuration has these values. opt2_bert: ce and tau 0.2
# training, bias and the binary cross-evaluation (2 classes); opt2_bert_2x2: b2_only (the faithful loss at tau 0.2),
# explained with every head and the normal posts' attention, Davidson's per-tweet drops; ablation_bert: no attention
# supervision; davidson_bert: trained on Davidson; r2: plain BERT with bias (2 classes).
SMOKE_RUNS = (("opt2_bert", {"num_classes": 2}),
              ("opt2_bert_2x2", {"num_classes": 3, "att_loss": "auto", "tau": 0.2}),
              ("ablation_bert", {"num_classes": 3}),
              ("davidson_bert", {"dataset": "davidson"}),
              ("r2", {"variant": "bert", "num_classes": 2}))
SMOKE_SEEDS = (42,)
SMOKE_EPOCHS, SMOKE_LIMIT = 1, 64  # run_matrix.py --epochs 1 --limit 64: 1 epoch on 64 posts of every split
SMOKE_MATRIX = "matrix"  # the runs directory of the matrix smoke, inside the preflight's smoke folder
RUN_ID = re.compile(r"[\w.-]+")  # the folder name of a run, as a zip entry gives it: never a path
# Prints the CUDA device of a new Python process, as the runs see it.
GPU_NAME = "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
STATUSES = ("done", "failed", "not run")  # of a planned run, in the checklist
WAITING = "waiting for"  # in the checklist of a conditional stage whose lambda grid lacks runs: those runs
# A conditional stage whose plan fails for another reason than its lambda grid: in its failure (run id None) and in
# its checklist, with the last line that its plan printed.
UNPLANNED = "could not be planned"


def results_zip(drive_dir: Path, stage: str) -> Path:
    """Where the runs of ``stage`` are saved: ``drive_dir/gpu_results_<stage>.zip``."""
    return Path(drive_dir) / RESULTS_ZIP.format(stage=stage)


# --- data and preflight --------------------------------------------------------------------------------

def install_data(code_dir: Path, data_dir: Path) -> dict[str, str]:
    """``kaggle_r2.install_data``, the data step of Kaggle and Colab alike: the two pinned HateXplain files downloaded
    into ``data_dir``, the bundle's BERT caches of HateXplain and Davidson (with its ``divisions.json``) installed there
    and hash-checked. Returns the ``cache_sha256`` of both caches, ``{"hatexplain": ..., "davidson": ...}``."""
    return kaggle_r2.install_data(code_dir, data_dir)


def preflight(code_dir: Path, data_dir: Path, smoke_dir: Path, drive_dir: Path, *, require_cuda: bool = True) -> None:
    """``kaggle_r2.preflight`` (the library versions and the CUDA device, which must be there when ``require_cuda``;
    the unit tests shipped in the bundle; a short BERT-HateXplain run into ``smoke_dir`` and its explanations), then
    ``hx crosseval`` of that run, as every run here is cross-evaluated on Davidson, then a tiny run of each other GPU
    configuration of the stages (``smoke_matrix``), and last the GPU this session got. Raises when a step fails.

    What it prints also goes to ``drive_dir/gpu_preflight.log`` (LF line ends), written once it ends, also when a step
    fails, then with the traceback of that failure."""
    with _teed() as printed:
        try:
            kaggle_r2.preflight(code_dir, data_dir, smoke_dir, require_cuda=require_cuda)
            hx_explain = kaggle_r2.smoke_commands(code_dir, smoke_dir)[-1]  # hx explain --run <the smoke run>
            kaggle_r2.run([*hx_explain[:3], "crosseval", "--run", hx_explain[-1]], data_dir=data_dir)
            smoke_matrix(code_dir, data_dir, smoke_dir)
            kaggle_r2.run([sys.executable, "-c", GPU_NAME], label="python -c <the GPU of this session>")
        except BaseException:
            printed.append(traceback.format_exc())  # why it stopped, as the cell's error says it
            raise
        finally:
            _write_log(Path(drive_dir) / PREFLIGHT_LOG, printed)


def smoke_runs(code_dir: Path) -> list[tuple[str, str]]:
    """``(stage, run id)`` of each run of the matrix smoke (``SMOKE_RUNS``), in order: the one run of the stage's plan
    for ``SMOKE_SEEDS``, shortened by ``SMOKE_EPOCHS`` and ``SMOKE_LIMIT``, whose configuration has the entry's
    values, as the bundle's own plan gives it (``kaggle_r2.planned_runs``: the run ids of shortened runs say so).
    Raises ``RuntimeError`` naming the stage when its plan holds no such run, or several."""
    runs = []
    for stage, values in SMOKE_RUNS:
        run_ids = kaggle_r2.planned_runs(code_dir, SMOKE_SEEDS, preset=stage, epochs=SMOKE_EPOCHS, limit=SMOKE_LIMIT,
                                         where=values)
        if len(run_ids) != 1:
            raise RuntimeError(f"the plan of {stage} holds {len(run_ids)} runs with {values}, not one: "
                               f"{', '.join(run_ids) or 'none'}")
        runs.append((stage, run_ids[0]))
    return runs


def smoke_matrix(code_dir: Path, data_dir: Path, smoke_dir: Path) -> list[str]:
    """Make each run of ``smoke_runs`` as the stages make theirs (``_make``: the bundle's ``scripts/run_matrix.py
    --only``), shortened (``SMOKE_EPOCHS``, ``SMOKE_LIMIT``) and with ``--require-crosseval``, into
    ``smoke_dir/SMOKE_MATRIX``, which is emptied first, so that every preflight trains them again: never into the runs
    directory of the stages, never to Drive. Returns their run ids.

    Every run is made, then ``RuntimeError`` names each one whose matrix failed (a failed step, or a refused plan) or
    that is not complete by ``kaggle_r2.run_state``, so that one preflight names every configuration that fails.
    """
    runs_dir = Path(smoke_dir) / SMOKE_MATRIX
    if runs_dir.exists():  # an earlier preflight's runs, done or not: never taken for this one's
        shutil.rmtree(runs_dir)
    planned, failed = smoke_runs(code_dir), []
    for number, (stage, run_id) in enumerate(planned, 1):
        print(f"{'=' * 30} preflight smoke run [{number}/{len(planned)}] {stage} {run_id}", flush=True)
        problems = _make(code_dir, data_dir, runs_dir, stage, run_id, SMOKE_SEEDS, epochs=SMOKE_EPOCHS,
                         limit=SMOKE_LIMIT, require_crosseval=True)
        state = _dir_state(runs_dir / run_id)
        if not problems and state != "complete":
            problems.append(f"incomplete after a matrix without failed steps: {state}")
        if problems:
            failed.append(f"  {stage} {run_id}: {'; '.join(problems)}")
    if failed:
        raise RuntimeError("\n".join([f"{len(failed)} of the {len(planned)} smoke runs of the preflight failed (in "
                                      f"{runs_dir}):", *failed]))
    print(f"the {len(planned)} smoke runs of the preflight are complete (in {runs_dir})", flush=True)
    return [run_id for _, run_id in planned]


# --- Drive: files written whole, and the .part of a save never renamed ---------------------------------

_fsync_failed = False  # set by the first fsync that fails in this import of the module, which says so once


def _fsync(fh: BinaryIO, path: Path) -> None:
    """``os.fsync`` of ``fh``, the file written for ``path``. A mount that cannot sync (some FUSE file systems) still
    gets the bytes at close, so a failure only prints a note, the first time."""
    global _fsync_failed
    try:
        os.fsync(fh.fileno())
    except OSError as err:
        if not _fsync_failed:
            _fsync_failed = True
            print(f"note: fsync failed in {path.parent} ({err}): its files are written all the same, but it does not "
                  "confirm that they reached its disk; the last cell syncs Drive (this note is not repeated)",
                  flush=True)


def _replace(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Write ``path`` whole, or leave it as it was: ``write`` fills a new temporary file beside it, of a name of its
    own (``tempfile.mkstemp``: ``<name>.<random>.part``), flushed to disk (``_fsync``) and renamed over ``path``. If
    anything fails, the temporary file is removed. Two writers never share a temporary file, and one that a lost
    session left is never written again (``_adopt_part`` may take it as a stage's zip)."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".part")
    try:
        with open(fd, "wb") as fh:
            write(fh)
            fh.flush()
            _fsync(fh, path)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _lf(chunks: Sequence[str]) -> str:
    """The text of ``chunks``, with LF line ends, ending with one (empty for no text)."""
    text = "".join(chunks).replace("\r\n", "\n").replace("\r", "\n")
    return text if not text or text.endswith("\n") else text + "\n"


def _write_log(path: Path, chunks: Sequence[str]) -> None:
    """Write the text of ``chunks`` (``_lf``) to the Drive file ``path``, whole (``_replace``). If it cannot be
    written, say so: never in place of the error of the step whose log it is."""
    data = _lf(chunks).encode("utf8", errors="replace")
    try:
        _replace(path, lambda fh: fh.write(data))
    except OSError as err:
        print(f"could not write {path}: {err}", flush=True)


def _parts(archive: Path) -> list[Path]:
    """The temporary files of the saves of the zip ``archive`` left beside it: ``<zip>.<random>.part``
    (``_replace``) and ``<zip>.part`` (the one name of the saves of earlier versions of this module)."""
    return [path for path in archive.parent.glob(f"{archive.name}.*")
            if path.name.endswith(".part") and path.is_file()]


def _whole(path: Path) -> bool:
    """Whether ``path`` is a zip that reads whole: its directory, and every entry of the CRC that it records."""
    try:
        with zipfile.ZipFile(path) as zf:
            return zf.testzip() is None
    except Exception:  # cut short or damaged in any way (BadZipFile, EOFError, zlib.error, ...): not whole
        return False


def _adopt_part(archive: Path) -> None:
    """When the stage zip ``archive`` is missing but a save left a whole temporary file of it (``_parts``), rename the
    newest whole one to ``archive``, with a notice, so that its runs count: on Drive, a rename over a file is no
    single operation, and a session lost meanwhile can leave the ``.part`` alone, whose runs would otherwise be made
    again, and dropped by the next save. A ``.part`` that is not whole is never taken, and none is ever removed."""
    if archive.exists():
        return
    whole = [part for part in _parts(archive) if _whole(part)]
    if not whole:
        return
    newest = max(whole, key=lambda part: part.stat().st_mtime)
    os.replace(newest, archive)
    print(f"{archive} was missing: took {newest.name}, a whole zip that a save left without renaming it", flush=True)


# --- the runs in a results zip, and in a run folder ----------------------------------------------------

def _dir_state(run_dir: Path) -> str:
    """The state of the run folder ``run_dir`` as the checklist of ``kaggle_r2.pack_results`` gives it: ``not
    started`` when there is none, else ``kaggle_r2.run_state`` of its files (``complete``, or what the run lacks)."""
    return kaggle_r2._state(Path(run_dir))


def _open(archive: Path) -> zipfile.ZipFile:
    """The results zip ``archive``, open for reading; ``zipfile.BadZipFile`` naming it when it is no readable zip."""
    try:
        return zipfile.ZipFile(archive)
    except zipfile.BadZipFile as err:
        raise zipfile.BadZipFile(f"{archive} is no readable zip ({err}): move it out of {archive.parent}, and its runs "
                                 "are made again") from err


def _zip_runs(zf: zipfile.ZipFile) -> dict[str, dict[str, zipfile.ZipInfo]]:
    """The runs a results zip holds, ``{run_id: {file: entry}}``, read from its entries ``<run_id>/<file>`` whose file
    is one of ``kaggle_r2.RUN_FILES`` and whose run id is a folder name (``RUN_ID``); any other entry is ignored."""
    runs: dict[str, dict[str, zipfile.ZipInfo]] = {}
    for info in zf.infolist():
        parts = info.filename.split("/")
        if (len(parts) == 2 and parts[1] in kaggle_r2.RUN_FILES and RUN_ID.fullmatch(parts[0])
                and parts[0] not in (".", "..")):
            runs.setdefault(parts[0], {})[parts[1]] = info
    return runs


def _zip_state(zf: zipfile.ZipFile, entries: dict[str, zipfile.ZipInfo]) -> str:
    """``kaggle_r2.run_state`` of a run whose files in ``zf`` are ``entries`` (``_zip_runs``)."""
    result_json = zf.read(entries[kaggle_r2.RESULT_FILE]) if kaggle_r2.RESULT_FILE in entries else None
    return kaggle_r2.run_state(result_json, entries)


def _zip_commit(zf: zipfile.ZipFile, entries: dict[str, zipfile.ZipInfo]) -> str | None:
    """The git commit of the code that made the run whose files in ``zf`` are ``entries``: ``env.code.git_commit`` of
    its ``result.json``, as training records it; None when it records none."""
    result_json = zf.read(entries[kaggle_r2.RESULT_FILE]) if kaggle_r2.RESULT_FILE in entries else None
    env = (kaggle_r2.finished(result_json) or {}).get("env")
    code = env.get("code") if isinstance(env, dict) else None
    commit = code.get("git_commit") if isinstance(code, dict) else None
    return commit if isinstance(commit, str) else None


def _saved(drive_dir: Path, stage: str) -> dict[str, tuple[str, str | None]]:
    """``{run_id: (state, commit)}`` of the runs that ``results_zip(drive_dir, stage)`` holds, by run id: their
    ``_zip_state`` and ``_zip_commit``; empty when there is no such zip (a missing zip being first the whole ``.part``
    of it that a save may have left, ``_adopt_part``)."""
    archive = results_zip(drive_dir, stage)
    _adopt_part(archive)
    if not archive.is_file():
        return {}
    with _open(archive) as zf:
        return {run_id: (_zip_state(zf, entries), _zip_commit(zf, entries))
                for run_id, entries in sorted(_zip_runs(zf).items())}


def saved_runs(drive_dir: Path, stage: str) -> dict[str, str]:
    """``{run_id: state}`` of the runs that ``results_zip(drive_dir, stage)`` holds, by run id
    (``kaggle_r2.run_state``: ``complete``, or what the run lacks); empty when there is no such zip (``_saved``)."""
    return {run_id: state for run_id, (state, _) in _saved(drive_dir, stage).items()}


def _bundle_commit(code_dir: Path) -> str | None:
    """The git commit of the bundle installed in ``code_dir`` (its ``BUNDLE_INFO.json``); None when it has none."""
    try:
        commit = json.loads((Path(code_dir) / kaggle_r2.BUNDLE_INFO).read_text(encoding="utf8"))["git_commit"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return commit if isinstance(commit, str) else None


def _other_code(commits: dict[str, str | None], bundle: str | None) -> list[str]:
    """The warning, one line (none when there is nothing to say), about the runs of ``commits`` (``{run_id: commit}``,
    the commit None when the run records none) that another commit of the code made than the bundle's (``bundle``;
    None: nothing to compare with). It blocks nothing: such a run counts as done all the same."""
    others = {run_id: commit for run_id, commit in commits.items() if commit != bundle}
    if bundle is None or not others:
        return []
    listed = ", ".join(f"{run_id} ({f'commit {commit[:7]}' if commit else 'no commit recorded'})"
                       for run_id, commit in others.items())
    return [f"warning: runs made with other code than this bundle's (commit {bundle[:7]}): {listed}; they count as "
            "done all the same"]


# --- Drive: restore and save ---------------------------------------------------------------------------

def restore(drive_dir: Path, runs_dir: Path, code_dir: Path | None = None) -> list[str]:
    """Copy into ``runs_dir`` every run that a ``gpu_results_<stage>.zip`` of ``drive_dir`` holds whole, and return
    their run ids: zip by zip in name order, each zip's by run id.

    A run is whole when the zip holds every file of ``kaggle_r2.expected_files`` for the config of the run's own
    ``result.json`` (its number of classes and its dataset). A run that is not is left out, and the matrix makes it
    again. A run folder that ``runs_dir`` holds already is never replaced. A run is copied into a temporary folder of
    ``runs_dir``, renamed to the run's folder once every file is there, so that an interrupted restore leaves no part
    of a run. Only the files of ``kaggle_r2.RUN_FILES`` in ``<run_id>/<file>`` entries are read, and never a ``.part``
    file (a save that never finished), but for the whole ``.part`` of a missing zip, which is first taken as the zip
    (``_adopt_part``). With ``code_dir``, the bundle installed there, the whole runs that another commit of the code
    made than the bundle's are named in a warning (``_other_code``), which blocks nothing.
    """
    drive_dir, runs_dir = Path(drive_dir), Path(runs_dir)
    for part in sorted(drive_dir.glob(f"{RESULTS_ZIP.format(stage='*')}.*")):  # left by saves never renamed
        if part.name.endswith(".part"):
            _adopt_part(part.with_name(part.name.split(".zip.")[0] + ".zip"))
    archives = sorted(drive_dir.glob(RESULTS_ZIP.format(stage="*")))
    if not archives:
        print(f"no {RESULTS_ZIP.format(stage='<stage>')} in {drive_dir}: nothing to restore", flush=True)
        return []
    restored: list[str] = []
    commits: dict[str, str | None] = {}  # of the whole runs, restored or kept
    for archive in archives:
        new, kept, partial = [], [], []
        with _open(archive) as zf:
            for run_id, entries in sorted(_zip_runs(zf).items()):
                state = _zip_state(zf, entries)
                if state != "complete":
                    partial.append(f"{run_id} ({state})")
                    continue
                commits[run_id] = _zip_commit(zf, entries)
                if (runs_dir / run_id).exists():
                    kept.append(run_id)
                else:
                    _extract(zf, entries, runs_dir / run_id)
                    new.append(run_id)
        print(f"{archive}: {len(new)} runs restored, {len(kept)} kept as they are in {runs_dir}, {len(partial)} "
              "saved with files missing (made again)", flush=True)
        for label, runs in (("restored", new), ("kept", kept), ("made again", partial)):
            if runs:
                print(f"  {label}: {', '.join(runs)}", flush=True)
        restored += new
    print(f"{len(restored)} runs restored into {runs_dir}", flush=True)
    for line in _other_code(commits, None if code_dir is None else _bundle_commit(code_dir)):
        print(line, flush=True)
    return restored


def _extract(zf: zipfile.ZipFile, entries: dict[str, zipfile.ZipInfo], target: Path) -> None:
    """Write the files ``entries`` of ``zf`` into the new run folder ``target``, through a temporary folder beside it
    renamed once every file is written (removed if anything fails)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{target.name}.", suffix=".part", dir=target.parent))
    try:
        for name, info in entries.items():
            (tmp / name).write_bytes(zf.read(info))
        os.rename(tmp, target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def append_run(drive_dir: Path, stage: str, run_dir: Path, extras: Sequence[Path] = ()) -> list[str]:
    """Save the run in ``run_dir`` into ``results_zip(drive_dir, stage)`` and return the files saved: its
    ``kaggle_r2.RUN_FILES`` as ``<run_id>/<file>``, in place of what the zip held of that run, then the files of
    ``extras`` that exist (e.g. the record of a conditional stage's choice of lambda) under their own names at the
    zip's root, outside any run folder, where ``restore`` never looks, each in place of the zip's entry of that name.
    The zip's other entries are kept as they are.

    The zip is written whole (``_replace``: a temporary file of its own beside it, flushed, renamed over the zip), so
    that it is never partly written; if anything fails, the zip stays as it was. A missing zip is first the whole
    ``.part`` of it that a save may have left (``_adopt_part``), whose runs are then kept. A run folder that holds none
    of these files (or none at all) leaves the zip as it is. The parent of ``drive_dir`` is never created: with Drive
    unmounted, the save raises.
    """
    drive_dir, run_dir = Path(drive_dir), Path(run_dir)
    run_id = run_dir.name
    names = [name for name in kaggle_r2.RUN_FILES if (run_dir / name).is_file()]
    extra = {Path(path).name: Path(path) for path in extras if Path(path).is_file()}
    archive = results_zip(drive_dir, stage)
    if not names:
        print(f"{run_id}: no file to save to {archive}", flush=True)
        return []
    drive_dir.mkdir(exist_ok=True)  # never its parents: with Drive unmounted, this raises instead of filling /content
    _adopt_part(archive)

    def write(fh: BinaryIO) -> None:
        with zipfile.ZipFile(fh, "w", zipfile.ZIP_DEFLATED) as out:
            if archive.is_file():
                with _open(archive) as old:
                    for info in old.infolist():
                        if info.filename.split("/", 1)[0] != run_id and info.filename not in extra:
                            entry = zipfile.ZipInfo(info.filename, info.date_time)
                            entry.compress_type, entry.external_attr = zipfile.ZIP_DEFLATED, info.external_attr
                            out.writestr(entry, old.read(info))
            for name in names:
                out.write(run_dir / name, f"{run_id}/{name}")
            for name, path in extra.items():
                out.write(path, name)

    _replace(archive, write)
    print(f"{run_id}: saved to {archive} ({_dir_state(run_dir)}): {', '.join([*names, *extra])}", flush=True)
    return [*names, *extra]


# --- one session per Drive folder ----------------------------------------------------------------------

class OtherSession(RuntimeError):
    """Another Colab session's pass of ``run_stages`` now works on the Drive folder: ``marker``, what its
    ``.session.json`` holds (``session``, ``host``, ``started``)."""

    def __init__(self, drive_dir: Path, marker: dict):
        self.marker = marker
        super().__init__(f"another Colab session (host {marker.get('host')}, started {marker.get('started')}) now "
                         f"works on this Drive folder ({drive_dir}), so this one stops to keep the two from "
                         "overwriting each other's results")


def _claim(drive_dir: Path) -> dict[str, str]:
    """Write ``drive_dir/.session.json`` for a new pass of ``run_stages``, and return it: a random token of its own
    (``session``), the host's name and the start time, in UTC."""
    session = {"session": secrets.token_hex(16), "host": socket.gethostname(),
               "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    data = (json.dumps(session, indent=2) + "\n").encode("utf8")
    _replace(Path(drive_dir) / SESSION_FILE, lambda fh: fh.write(data))
    return session


def _check(drive_dir: Path, session: dict[str, str]) -> None:
    """Raise ``OtherSession`` when ``drive_dir/.session.json`` holds another token than ``session``'s (``_claim``):
    another session's pass has claimed the folder since. A file that cannot be read (e.g. the mount of Drive lost)
    tells of no other session."""
    try:
        marker = json.loads((Path(drive_dir) / SESSION_FILE).read_text(encoding="utf8"))
    except (OSError, ValueError):
        return
    token = marker.get("session") if isinstance(marker, dict) else None
    if isinstance(token, str) and token != session["session"]:
        raise OtherSession(Path(drive_dir), marker)


# --- a lock that a dead matrix left --------------------------------------------------------------------

def _matrix_alive(pid: int | None) -> bool | None:
    """Whether the process ``pid`` is a run matrix that still runs, as Linux's ``/proc`` (``PROC``) tells it: True
    when ``/proc/<pid>/stat`` gives a state other than Z (a zombie: dead, not reaped yet) and ``/proc/<pid>/cmdline``
    holds ``run_matrix.py``; False otherwise (no such process, a zombie, another program on a pid used again, or no
    pid at all); None without a ``/proc`` file system (e.g. Windows), where nothing tells: never ``os.kill(pid, 0)``,
    which on Windows sends CTRL_C_EVENT."""
    if not (PROC / "self" / "stat").is_file():
        return None
    if pid is None:
        return False
    try:
        stat = (PROC / str(pid) / "stat").read_text(encoding="utf8", errors="replace")
        cmdline = (PROC / str(pid) / "cmdline").read_bytes()
    except OSError:  # no such process
        return False
    state = stat.rpartition(")")[2].split()[:1]  # after "<pid> (<command name>)", a name that may hold anything
    return state != ["Z"] and b"run_matrix.py" in cmdline


def _clear_dead_lock(runs_dir: Path) -> None:
    """Remove the ``.matrix.lock`` of ``runs_dir`` when the matrix that wrote it no longer runs, as a matrix killed hard
    leaves it (the out-of-memory killer, a kernel restarted while it trained), which would stop every later matrix
    there at once (exit code 2); wait while that matrix still runs.

    The lock names its matrix (``pid N, started ...``), which ``_matrix_alive`` looks at. One that still runs is the
    orphan of an earlier kernel of this session, which ends after its one ``--only`` run: a notice, then a look every
    ``LOCK_POLL`` seconds until its lock is gone. Any other (gone, a zombie, another program, or no pid in the file)
    is removed, with a notice: on Colab, only this notebook runs matrices in ``runs_dir``, one at a time, each reaped
    before the next starts. Without a ``/proc`` file system, nothing is done."""
    lock = Path(runs_dir) / MATRIX_LOCK
    waited = None  # when the wait for a matrix that still runs began
    while True:
        try:
            text = lock.read_text(encoding="utf8", errors="replace")
        except FileNotFoundError:
            if waited is not None:
                print(f"{lock} is gone after {_duration(time.monotonic() - waited)}: its matrix ended", flush=True)
            return
        match = LOCK_PID.search(text)
        pid = int(match[1]) if match else None
        alive = _matrix_alive(pid)
        if alive is None:
            return
        if not alive:
            lock.unlink(missing_ok=True)
            left = "which names no matrix pid" if pid is None else f"left by matrix pid {pid} that is no longer running"
            print(f"removed {lock}, {left}", flush=True)
            return
        if waited is None:
            waited = time.monotonic()
            print(f"{lock} is held by matrix pid {pid}, which still runs (left by an earlier kernel of this session): "
                  f"waiting for it to end, after its one run, looking every {LOCK_POLL} s", flush=True)
        time.sleep(LOCK_POLL)


# --- what the kernel prints while it makes a run -------------------------------------------------------

class _Tee:
    """A text stream that writes to ``stream`` and keeps what it writes (``chunks``)."""

    def __init__(self, stream: TextIO):
        self.stream = stream
        self.chunks: list[str] = []

    def write(self, text: str) -> int:
        self.chunks.append(text)
        return self.stream.write(text)

    def flush(self) -> None:
        self.stream.flush()

    def __getattr__(self, name: str):  # the rest (encoding, isatty, ...) as the stream has it
        return getattr(self.stream, name)


@contextmanager
def _teed() -> Iterator[list[str]]:
    """Meanwhile, what is printed shows as before and is kept, as text, in the list that this yields
    (``contextlib.redirect_stdout``): the output of every shell step too, which ``kaggle_r2.run`` prints line by
    line."""
    tee = _Tee(sys.stdout)
    with redirect_stdout(tee):
        yield tee.chunks


def _append_log(run_dir: Path, chunks: Sequence[str], seconds: float) -> None:
    """Add to ``run_dir/colab.log`` (LF line ends) what the kernel printed while it made the run (``chunks``), then
    ``colab: <run_id> took <seconds> s (train and post-processing)``: a block per time the run is made, until it is
    trained again, which removes the log of its earlier model (``hxrepro.train.DERIVED_FILES``). A log that cannot be
    written only says so: the run's results do not depend on it."""
    path = Path(run_dir) / RUN_LOG
    took = f"colab: {path.parent.name} took {seconds:.1f} s (train and post-processing)\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "ab") as fh:
            fh.write((_lf(chunks) + took).encode("utf8", errors="replace"))
    except OSError as err:
        print(f"could not write {path}: {err}", flush=True)


# --- the stages, run by run ----------------------------------------------------------------------------

def _write_failures(drive_dir: Path, failures: Sequence[dict[str, str | None]]) -> None:
    """Write ``failures`` to ``drive_dir/gpu_failures.json`` (LF line ends), whole (``_replace``)."""
    data = (json.dumps(list(failures), indent=2) + "\n").encode("utf8")
    _replace(Path(drive_dir) / FAILURES_FILE, lambda fh: fh.write(data))


def _read_failures(drive_dir: Path) -> list[dict]:
    """The failures that ``gpu_failures.json`` lists: per stage, those of the latest pass of ``run_stages`` that ran
    it; [] when there are none or no pass wrote any."""
    try:
        failures = json.loads((Path(drive_dir) / FAILURES_FILE).read_text(encoding="utf8"))
    except (OSError, ValueError):
        return []
    return [failure for failure in failures if isinstance(failure, dict)] if isinstance(failures, list) else []


def _duration(seconds: float) -> str:
    """``seconds`` as ``<h>h <mm>m``, or ``<m>m <ss>s`` under an hour."""
    minutes, secs = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {secs:02d}s"


def _estimate(durations: Sequence[float], left: int) -> str:
    """The time ``left`` runs take at the mean of ``durations`` (the runs done in this pass), as the end of the line
    that follows a run: empty when no run is left."""
    if not left:
        return ""
    if not durations:
        return " (no estimate before a run is done)"
    return f", about {_duration(sum(durations) / len(durations) * left)}"


def _make(code_dir: Path, data_dir: Path, runs_dir: Path, stage: str, run_id: str, seeds: Sequence[int],
          **options) -> list[str]:
    """Make the run ``run_id`` of ``stage`` (``kaggle_r2.run_matrix`` with ``only`` and ``options``, those of
    ``kaggle_r2.matrix_command``), once a lock that a dead matrix left in ``runs_dir`` is removed
    (``_clear_dead_lock``); return what failed, a line per failed step of the matrix's summary or why the matrix
    stopped, [] when nothing failed. An error of the kernel's own (e.g. the matrix could not be started) prints its
    traceback."""
    try:
        _clear_dead_lock(runs_dir)
        summary = kaggle_r2.run_matrix(code_dir, data_dir, runs_dir, seeds, preset=stage, only=[run_id], **options)
    # the matrix stopped: exit code 2 (e.g. another matrix holds the runs directory), or 1 before its runs
    except kaggle_r2.CommandFailed as err:
        if err.returncode < 0:  # ended by a signal (POSIX): e.g. the SIGKILL of the out-of-memory killer
            return [f"run_matrix.py killed by signal {-err.returncode} (e.g. out of memory)"]
        last = err.tail[-1].strip() if err.tail else "no output"
        return [f"run_matrix.py stopped with exit code {err.returncode}: {last}"]
    except Exception as err:  # e.g. the matrix could not be started
        print(traceback.format_exc(), end="", flush=True)
        return [f"{type(err).__name__}: {err}"]
    # after "<n> runs, <k> failed steps", "  <run_id>  <step>  <error type>: <message>" per failed step
    lines = (" ".join(line.split()) for line in summary[1:])
    return [line.removeprefix(f"{run_id} ") for line in lines if line]


def _plan(code_dir: Path, runs_dir: Path, stage: str,
          seeds: Sequence[int]) -> tuple[list[str], tuple[str, ...], str | None]:
    """The run ids that ``stage`` plans for ``seeds`` (``kaggle_r2.planned_runs``), the runs it waits for, and what
    stopped its plan (None when nothing did). A conditional stage (``CONDITIONAL_STAGES``) is planned from the lambda
    grid in ``runs_dir``, as its matrix plans it: while that grid lacks runs, it plans none and waits for those
    (``kaggle_r2.GridNotReady``); when its plan fails otherwise (``kaggle_r2.CommandFailed``, e.g. a run of the grid
    whose ``result.json`` holds another configuration), it plans none, and the last line that its plan printed says
    why. Any other stage waits for nothing, and a failure of its plan raises."""
    if stage not in CONDITIONAL_STAGES:
        return kaggle_r2.planned_runs(code_dir, seeds, preset=stage), (), None
    try:
        return kaggle_r2.planned_runs(code_dir, seeds, preset=stage, runs_dir=runs_dir), (), None
    except kaggle_r2.GridNotReady as err:
        return [], err.missing, None
    except kaggle_r2.CommandFailed as err:  # the plan's own failure only: any other error raises
        return [], (), err.tail[-1].strip() if err.tail else "no output"


def _todo(drive_dir: Path, runs_dir: Path, stage: str, run_ids: Sequence[str]) -> list[tuple[str, bool]]:
    """The runs of ``run_ids`` that are not done (whole in the stage's zip on Drive, ``saved_runs``), in order, each
    with whether ``runs_dir`` holds it whole."""
    on_drive = saved_runs(drive_dir, stage)
    return [(run_id, _dir_state(runs_dir / run_id) == "complete") for run_id in run_ids
            if on_drive.get(run_id) != "complete"]


def _counts(planned: int, todo: Sequence[tuple[str, bool]]) -> str:
    """How many of ``planned`` runs are done, to make, and to save only (those of ``todo`` whole here)."""
    to_make = sum(not here for _, here in todo)
    to_save = f", {len(todo) - to_make} to save" if len(todo) > to_make else ""
    return f"{planned - len(todo)} done (whole on Drive), {to_make} to make{to_save}"


def run_stages(code_dir: Path, data_dir: Path, runs_dir: Path, drive_dir: Path, stages: Sequence[str],
               seeds: Sequence[int]) -> list[dict[str, str | None]]:
    """Make every run of ``stages`` for ``seeds`` that is not done: stage by stage in order, then run by run in plan
    order (``kaggle_r2.planned_runs``). Returns the failures, ``{"stage", "run_id", "reason"}`` per failed run, and
    per conditional stage that could not be planned (``run_id`` None).

    The pass first claims ``drive_dir`` (made if need be, never its parent: with Drive unmounted, this raises before
    anything is written): its ``.session.json`` gets a token of the pass's own (``_claim``). Before each run, each
    save and each record of its failures, the pass reads that file back (``_check``): once another session's pass has
    claimed the folder, it stops with a banner, raising ``OtherSession``, so that the two never overwrite each other's
    results.

    The stages other than conditional ones are planned before any run, for the counts and the estimate. A conditional
    stage (``CONDITIONAL_STAGES``) is planned when its turn comes, from the lambda grid that the stages before it
    trained into ``runs_dir`` (``_plan``): while that grid lacks runs, a line names them and the next stage starts (the
    stage waits, it does not fail); a stage of no run says that both arms keep lambda 100. One whose plan fails
    otherwise (e.g. a run of its grid holds another configuration) fails as a stage: a line says why, its failure
    (``run_id`` None, ``reason`` ``could not be planned: <the last line its plan printed>``) is recorded as a run's
    is, and the next stage starts.

    A run whole in its stage's zip on Drive (``saved_runs``) is done. One whole in ``runs_dir`` (restored, or made
    earlier in this session) is saved to that zip if the zip lacks it, not made again. Any other run is made by its
    own matrix (``_make``: ``run_matrix.py --preset <stage> --only <run_id>``, training unless the run is trained
    already, then the post-processing it lacks, once a lock that a dead matrix left is removed), what the kernel prints
    meanwhile added to the run's ``colab.log`` (``_append_log``), and saved by ``append_run`` right after, whatever
    happened, with, for a conditional stage, the record of its choice of lambda that its matrix wrote into
    ``runs_dir``. After each run made, prints the time it took and an estimate of the time left: the mean time of the
    runs done in this pass, times the runs left.

    A run whole in ``runs_dir`` whose save raises (e.g. the mount of Drive lost) is saved again after every later save
    that works, and once at the end of the pass; when that works, its failure is dropped. Until then its reason says
    how to save it before the session ends (``NOT_SAVED``), as a banner does at the first such failure of the pass;
    the pass never stops for it.

    A run fails when its matrix reports failed steps or stops, when the run cannot be saved, or when it lacks some of
    its expected files after a matrix that reported no failed step. Its failure goes to ``drive_dir/gpu_failures.json``,
    where a pass replaces the failures of its own stages only, and to a banner at the end, and the next run starts.
    Raises ``kaggle_r2.CommandFailed`` when a stage other than a conditional one cannot be planned, before any run.
    """
    code_dir, data_dir, runs_dir, drive_dir = (Path(path) for path in (code_dir, data_dir, runs_dir, drive_dir))
    drive_dir.mkdir(exist_ok=True)  # never its parents: with Drive unmounted, this raises instead of filling /content
    session = _claim(drive_dir)  # from now on, this pass works on drive_dir
    static = [stage for stage in stages if stage not in CONDITIONAL_STAGES]
    plans = {stage: kaggle_r2.planned_runs(code_dir, seeds, preset=stage) for stage in static}
    kept = [failure for failure in _read_failures(drive_dir) if failure.get("stage") not in stages]
    failures: list[dict[str, str | None]] = []
    _write_failures(drive_dir, kept)  # from now on, the failures of this pass for its stages, beside the others'
    unsaved: dict[tuple[str, str], list[Path]] = {}  # (stage, run id) of a run whole in runs_dir whose save raised

    def record() -> None:
        _check(drive_dir, session)  # never over the failures that another session's pass records there now
        try:
            _write_failures(drive_dir, [*kept, *failures])
        except OSError as err:  # the banner still names them
            print(f"could not record the failures in {drive_dir / FAILURES_FILE}: {err}", flush=True)

    def retry() -> None:  # once a save works: those that raised before
        for (stage, run_id), extras in list(unsaved.items()):
            _check(drive_dir, session)
            print(f"{stage} {run_id}: whole in {runs_dir} but not on Drive: saving it again", flush=True)
            try:
                append_run(drive_dir, stage, runs_dir / run_id, extras=extras)
            except Exception as err:
                print(f"{stage} {run_id}: still not on Drive ({type(err).__name__}: {err})", flush=True)
                continue
            del unsaved[stage, run_id]
            failures[:] = [failure for failure in failures if (failure["stage"], failure["run_id"]) != (stage, run_id)]
            record()

    todo = {stage: _todo(drive_dir, runs_dir, stage, plans[stage]) for stage in static}
    planned = sum(map(len, plans.values()))
    later = [stage for stage in stages if stage in CONDITIONAL_STAGES]
    then = f"; then {', '.join(later)}, planned from its lambda grid when its turn comes" if later else ""
    print(f"{planned} runs planned in {len(static)} stages for seeds {' '.join(map(str, seeds))}: "
          f"{_counts(planned, [item for runs in todo.values() for item in runs])}{then}", flush=True)
    to_make = sum(not here for runs in todo.values() for _, here in runs)
    durations: list[float] = []
    made, warned, pending = 0, False, None  # pending: a run made or whole here, not saved yet
    try:
        for stage in stages:
            if stage in CONDITIONAL_STAGES:
                run_ids, missing, unplanned = _plan(code_dir, runs_dir, stage, seeds)
                if unplanned is not None:  # none of its runs can be made: a failure of the stage, then the next one
                    print(f"stage {stage}: {UNPLANNED}: {unplanned}", flush=True)
                    failures.append({"stage": stage, "run_id": None, "reason": f"{UNPLANNED}: {unplanned}"})
                    record()
                    continue
                if missing:
                    print(f"stage {stage}: waiting for its lambda grid (missing: {', '.join(missing)})", flush=True)
                    continue
                if not run_ids:
                    print(f"stage {stage}: 0 runs: both arms keep lambda 100", flush=True)
                    continue
                todo[stage] = _todo(drive_dir, runs_dir, stage, run_ids)
                to_make += sum(not here for _, here in todo[stage])
                print(f"stage {stage}: {len(run_ids)} runs planned from its lambda grid: "
                      f"{_counts(len(run_ids), todo[stage])}", flush=True)
            records = [runs_dir / CONDITIONAL_STAGES[stage]] if stage in CONDITIONAL_STAGES else []
            for run_id, here in todo[stage]:
                _check(drive_dir, session)
                start, problems, pending = time.monotonic(), [], run_id
                if here:  # e.g. Drive could not be written when the run ended
                    print(f"{stage} {run_id}: whole in {runs_dir} but not on Drive: saving it, not making it again",
                          flush=True)
                else:
                    made += 1
                    with _teed() as printed:
                        print(f"{'=' * 30} [{made}/{to_make}] {stage} {run_id}", flush=True)
                        problems += _make(code_dir, data_dir, runs_dir, stage, run_id, seeds)
                    _append_log(runs_dir / run_id, printed, time.monotonic() - start)
                matrix_failed = bool(problems)
                _check(drive_dir, session)
                try:
                    append_run(drive_dir, stage, runs_dir / run_id, extras=records)
                except Exception as err:  # e.g. Drive is full, or its mount lost: the run stays in runs_dir
                    pending, problem = None, f"not saved to Drive: {type(err).__name__}: {err}"
                    if _dir_state(runs_dir / run_id) == "complete":  # saved again after the next save that works
                        unsaved[stage, run_id], problem = records, f"{problem}; {NOT_SAVED}"
                        if not warned:
                            _announce_unsaved(stage, run_id, err)
                            warned = True
                    problems.append(problem)
                else:
                    pending = None
                    retry()
                state = _dir_state(runs_dir / run_id)
                if state != "complete" and not matrix_failed:
                    problems.append(f"incomplete after a matrix without failed steps: {state}")
                if not here:
                    elapsed, left = time.monotonic() - start, to_make - made
                    if problems:
                        verdict = f"FAILED after {_duration(elapsed)} ({'; '.join(problems)})"
                    else:
                        verdict = f"done in {_duration(elapsed)}"
                        durations.append(elapsed)
                    print(f"[{made}/{to_make}] {stage} {run_id}: {verdict}; {left} runs left"
                          f"{_estimate(durations, left)}", flush=True)
                if problems:
                    failures.append({"stage": stage, "run_id": run_id, "reason": "; ".join(problems)})
                    record()
        retry()
    except OtherSession as other:
        held = [run for run in dict.fromkeys([*([pending] if pending else []), *(run for _, run in unsaved)])
                if _dir_state(runs_dir / run) == "complete"]
        _announce_other_session(other, runs_dir, held)
        raise
    _announce(failures, drive_dir, runs_dir)
    return failures


def _banner(lines: Sequence[str]) -> None:
    for line in (RULE, *lines, RULE):
        print(line, flush=True)


def _announce(failures: Sequence[dict[str, str | None]], drive_dir: Path, runs_dir: Path) -> None:
    """The banner at the end of ``run_stages``: the failed runs, each with its stage and what went wrong, and the
    conditional stages that could not be planned (run id None: the runs of the stage), each with why, then what to
    do. Running the cell again makes the failed runs again, and saves those whole in ``runs_dir`` (``NOT_SAVED``),
    unless a lock of another matrix stopped a run: then, if no matrix runs, that lock is to be deleted first."""
    if not failures:
        print("no run failed in this pass", flush=True)
        return
    if any(LOCKED in failure["reason"] for failure in failures):
        then = (f"Another run matrix held {Path(runs_dir) / MATRIX_LOCK}: if no run matrix is running, delete that "
                "file, then run the cell again: it makes the failed runs again (and never a run that is done).")
    else:
        then = ("Running the cell again makes the failed runs again (and never a run that is done); those whole in "
                "RUNS are saved, not made again.")
    named, detailed = [], []
    for failure in failures:
        stage, run_id, reason = failure["stage"], failure["run_id"], failure["reason"]
        named.append(f"the runs of {stage}" if run_id is None else run_id)
        detailed.append(f"  {stage}: {reason}" if run_id is None else f"  {stage}  {run_id}: {reason}")
    _banner([f"FAILED RUNS: {', '.join(named)}", *detailed,
             f"Listed in {Path(drive_dir) / FAILURES_FILE}; the checklist of the next cell lists every run.", then])


def _announce_unsaved(stage: str, run_id: str, error: Exception) -> None:
    """The banner at the first run of a pass, whole in the runs directory, whose save raised: how to save it."""
    _banner([f"NOT SAVED TO DRIVE: {stage} {run_id} ({type(error).__name__}: {error}): {NOT_SAVED}",
             "The pass goes on, and saves it again after each later save that works, and at its end."])


def _announce_other_session(other: OtherSession, runs_dir: Path, held: Sequence[str]) -> None:
    """The banner of a pass that another session's pass stopped: why, and the runs whole in ``runs_dir`` that this
    session did not save (``held``)."""
    _banner([f"STOPPED: {other}",
             *([f"Whole in {runs_dir} and not saved by this session: {', '.join(held)}"] if held else [])])


def summary(code_dir: Path, runs_dir: Path, drive_dir: Path, stages: Sequence[str],
            seeds: Sequence[int]) -> dict[str, dict[str, list[str]]]:
    """Print and return the checklist of the planned runs of ``stages`` for ``seeds`` (``_plan``: a conditional stage
    from the lambda grid in ``runs_dir``): per stage, ``{"done": [...], "failed": [...], "not run": [...]}``, run ids
    in plan order, and for a conditional stage whose lambda grid lacks runs, ``"waiting for"`` (``WAITING``) and those
    runs; for one whose plan fails otherwise, ``"could not be planned"`` (``UNPLANNED``) and the last line that its plan
    printed.

    ``done``: whole in the stage's zip on Drive. ``failed``: listed in ``gpu_failures.json``, by the latest pass of
    ``run_stages`` that ran the stage. ``not run``: any other, its line saying what this session's ``runs_dir`` or
    Drive holds of it. The printed checklist has a line per stage with its counts, a line per run (a conditional stage
    that waits for its grid, plans no run because both arms keep lambda 100, or could not be planned, says so
    instead), then the totals, where the results are (to download once the next cell has synced Drive), and a warning,
    which blocks nothing, about the runs done that another commit of the code made than the bundle's in ``code_dir``.
    """
    failures = {(failure.get("stage"), failure.get("run_id")): failure.get("reason")
                for failure in _read_failures(drive_dir)}
    checklist: dict[str, dict[str, list[str]]] = {}
    lines = []
    commits: dict[str, str | None] = {}  # of the runs done
    for stage in stages:
        run_ids, missing, unplanned = _plan(code_dir, runs_dir, stage, seeds)
        status: dict[str, list[str]] = {name: [] for name in STATUSES}
        checklist[stage] = status
        if unplanned is not None:
            status[UNPLANNED] = [unplanned]
            lines.append(f"{stage}: {UNPLANNED}: {unplanned}")
            continue
        if missing:
            status[WAITING] = list(missing)
            lines.append(f"{stage}: waiting for its lambda grid (missing: {', '.join(missing)})")
            continue
        if stage in CONDITIONAL_STAGES and not run_ids:
            lines.append(f"{stage}: 0 runs: both arms keep lambda 100")
            continue
        saved = _saved(drive_dir, stage)
        on_drive = {run_id: state for run_id, (state, _) in saved.items()}
        rows = []
        for run_id in run_ids:
            if on_drive.get(run_id) == "complete":
                status["done"].append(run_id)
                commits[run_id] = saved[run_id][1]
                rows.append(f"  {run_id}: done")
            elif (stage, run_id) in failures:
                status["failed"].append(run_id)
                rows.append(f"  {run_id}: failed: {failures[stage, run_id]}")
            else:
                status["not run"].append(run_id)
                there = _what_is_there(_dir_state(Path(runs_dir) / run_id), on_drive.get(run_id))
                rows.append(f"  {run_id}: not run{there}")
        lines += [f"{stage}: {sum(len(status[name]) for name in STATUSES)} runs: "
                  + ", ".join(f"{len(status[name])} {name}" for name in STATUSES), *rows]
    totals = {name: sum(len(status[name]) for status in checklist.values()) for name in STATUSES}
    lines.append(f"total: {sum(totals.values())} runs: " + ", ".join(f"{totals[name]} {name}" for name in STATUSES))
    lines.append(f"The results are in {drive_dir}: the gpu_results_<stage>.zip files"
                 + (f", and {FAILURES_FILE} lists the failed runs" if totals["failed"] else "")
                 + "; download them once the next cell has synced Drive")
    lines += _other_code(commits, _bundle_commit(code_dir))
    for line in lines:
        print(line, flush=True)
    return checklist


def _what_is_there(here: str, on_drive: str | None) -> str:
    """What the checklist says of a run not done: the ``_dir_state`` of its folder in this session (``here``), else
    the state of what its zip holds of it (``on_drive``, None for nothing); empty when there is nothing of it."""
    if here == "complete":
        return " (whole in this session, not on Drive: run cell 6 again to save it)"
    if here != "not started":
        return f" (started in this session: {here})"
    return f" (on Drive: {on_drive})" if on_drive else ""


# --- the last cell: Drive synced -----------------------------------------------------------------------

def sync_drive() -> None:
    """Upload to the cloud what Drive still holds back of the files written into it (``drive.flush_and_unmount`` of
    Colab, allowed ``FLUSH_TIMEOUT_MS``, not its default of a day, which would keep a paid VM busy), unmount Drive, and
    say so: the zips on drive.google.com are then those the checklist lists. Afterwards, the Drive folder is gone from
    this session, and every step that writes it raises (none creates its parent): Run all again, whose cell 1 mounts
    Drive. ``google.colab``, Colab's own module, is imported here only, so that this module stays stdlib-only
    elsewhere."""
    from google.colab import drive

    try:
        drive.flush_and_unmount(timeout_ms=FLUSH_TIMEOUT_MS)
    except TypeError:  # a google.colab whose flush_and_unmount takes no timeout
        drive.flush_and_unmount()
    print(SYNCED, flush=True)
