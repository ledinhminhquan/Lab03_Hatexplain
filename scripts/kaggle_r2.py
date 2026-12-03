"""Helpers of the Kaggle R2 notebook (``notebooks/kaggle_r2.ipynb``), which the Colab notebook of phase 2 reuses
(``scripts/colab_gpu.py``): install the code bundle and the data (the pinned HateXplain files, and the BERT caches of
HateXplain and Davidson that the bundle ships), run the preflight and the run matrix of a preset (``r2`` unless told
otherwise, and ``only`` some of its runs when asked), list the runs a preset plans (``planned_runs``; a conditional
preset waits for its lambda grid, ``GridNotReady``), pack the results with a checklist of the files every run must
hold (``expected_files``).

The notebook imports this module from the attached Dataset before anything is installed (from inside
``hxrepro_kaggle.zip``, or from the folder Kaggle unpacked it to), so it uses the standard library only, and it
never imports ``hxrepro`` into the notebook's kernel: pip writes the editable install's ``.pth`` after that kernel
started, so the installed package is not importable there, while the working directory ``/kaggle/working`` is on
``sys.path`` and holds CODE, a folder named ``hxrepro`` without ``__init__.py`` (``import hxrepro`` would give a
namespace package for CODE, without any of the package's modules). Whatever needs ``hxrepro`` runs in a new
Python process. Every function takes the absolute paths of the notebook's first cell and keeps no state between
cells. Every shell step goes through ``run``, which raises ``CommandFailed`` on a non-zero exit, so a failure stops
"Save & Run All". One exit code does not: when ``scripts/run_matrix.py`` exits with 1 after its summary, some runs
failed and the matrix did the others; ``run_matrix`` records them in ``FAILED_RUNS.txt``, ``pack_results`` packs that
file and prints a banner naming them, and the version goes on, so that it keeps its Output.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Iterable, Mapping, Sequence

BUNDLE_ZIP = "hxrepro_kaggle.zip"
BUNDLE_INFO = "BUNDLE_INFO.json"  # at the bundle's root, written by scripts/package_for_kaggle.py
SHIPPED_CACHE = "data/cache"  # the bundle's aligned BERT cache, relative to its root
# Davidson's files that the bundle ships under its data/ folder (beside HateXplain's cache, SHIPPED_CACHE), laid out as
# `hx data --davidson` writes them under the data directory; in the order they are installed: the report, which tells
# the cache is there, last.
DAVIDSON_FILES = ("cache/davidson_bert.jsonl.gz", "davidson/divisions.json", "cache/davidson_bert.report.json")
CACHE_MODE = "bert"
PRESET = "r2"
RESULT_FILE = "result.json"
PREDICTIONS_FILE = "test_predictions.jsonl"
# What hx crosseval writes into every run (the evaluation on Davidson's test split, then its predictions).
CROSS_DATASET_FILES = ("davidson_eval.json", "test_predictions_davidson.jsonl")
# The files of a finished run beyond result.json and test_predictions.jsonl, by the dataset its config trains on and
# its number of classes (``expected_files``): its [Attn] explanations and their ERASER scores (3 classes) or its bias
# scores (2 classes) on HateXplain, none for a run trained on Davidson, then for every run its cross-dataset evaluation.
POST_PROCESSING = {
    ("hatexplain", 3): ("explanations_top5.jsonl", "eraser_scores.json", *CROSS_DATASET_FILES),
    ("hatexplain", 2): ("bias_scores.json", *CROSS_DATASET_FILES),
    ("davidson", 3): CROSS_DATASET_FILES,
    ("davidson", 2): CROSS_DATASET_FILES,
}
# What the results zip keeps of every run (model.pt, about 440 MB each, stays behind). attention_normal.jsonl, the
# attention on the normal test posts that hx explain writes since the pre-run fixes, and colab.log, what the Colab
# notebook's kernel printed while it made the run (scripts/colab_gpu.py), are kept when there but are none of the
# POST_PROCESSING files: a run made before them (R0, R1) or elsewhere than on Colab stays whole.
RUN_FILES = (RESULT_FILE, PREDICTIONS_FILE, "explanations_top5.jsonl", "attention_normal.jsonl", "eraser_scores.json",
             "bias_scores.json", *CROSS_DATASET_FILES, "colab.log")
# In the runs directory after a matrix whose steps partly failed: these lines, then the summary run_matrix.py
# printed last (``<n> runs, <k> failed steps``, then per failed step its run id, step, error type and message).
FAILED_RUNS = "FAILED_RUNS.txt"
FAILED_RUNS_HEADER = (
    "scripts/run_matrix.py exited with code 1: the steps below failed, and the matrix went on with the other runs.",
    "One line per failed step: run id, step, error type and message. The tracebacks are in the notebook's log.",
)
SUMMARY = re.compile(r"\d+ runs, [1-9]\d* failed steps")
FAILED_STEP = re.compile(r"  (\S+)  (?:train|explain|bias|crosseval)  ")
SMOKE_CONFIG = "configs/bert_hatexplain.yaml"
VERSIONS = """\
import platform, sys
from importlib.metadata import version
import torch
print("python", platform.python_version())
for name in ("torch", "transformers", "tokenizers", "numpy", "scipy", "pandas", "scikit-learn"):
    print(name, version(name))
print("torch cuda", torch.version.cuda)
cuda = torch.cuda.is_available()
print("cuda device:", torch.cuda.get_device_name(0) if cuda else "none")
if sys.argv[1] == "require-cuda" and not cuda:
    sys.exit("no CUDA device: choose a GPU accelerator in the notebook settings and run the notebook again")
"""
# Prints the run ids that the bundle in argv[1] plans for preset argv[2] and seeds argv[4:], with the bundle's own
# scripts/run_matrix.py and hxrepro (src/ first on the path). argv[3] is a JSON object: the keyword arguments of the
# plan that are set (only, epochs, limit, runs_dir), and "where", the values a planned run's configuration must have
# to be listed. A conditional preset whose lambda grid lacks runs prints GRID_NOT_READY and their run ids instead.
PLAN = """\
import importlib.util, json, sys
from pathlib import Path
code = Path(sys.argv[1])
sys.path.insert(0, str(code / "src"))
spec = importlib.util.spec_from_file_location("run_matrix", code / "scripts" / "run_matrix.py")
matrix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matrix)
from hxrepro.selection import GridIncomplete
options = json.loads(sys.argv[3])
where = options.pop("where")
if "runs_dir" in options:
    options["runs_dir"] = Path(options["runs_dir"])
try:
    configs = matrix.plan(sys.argv[2], [int(seed) for seed in sys.argv[4:]], code / "configs", **options)
except GridIncomplete as err:
    print("lambda grid not ready, missing runs:", json.dumps(list(err.missing)))
else:
    configs = [cfg for cfg in configs if all(getattr(cfg, name) == value for name, value in where.items())]
    print("planned runs:", json.dumps([cfg.run_id for cfg in configs]))
"""
PLANNED = "planned runs: "
GRID_NOT_READY = "lambda grid not ready, missing runs: "


class CommandFailed(RuntimeError):
    """A shell step exited with a non-zero code: ``returncode``, its ``output`` lines and the last of them
    (``tail``), which the message shows."""

    def __init__(self, label: str, returncode: int, output: list[str], tail_lines: int = 40):
        self.returncode = returncode
        self.output = output
        self.tail = output[-tail_lines:] if tail_lines > 0 else []
        super().__init__(f"exit code {returncode} from: {label}\nlast lines of its output:\n" + "\n".join(self.tail))


class GridNotReady(RuntimeError):
    """A conditional preset (``scripts/run_matrix.py``, ``BEST_LAMBDA_PRESETS``) that cannot be planned yet: the runs
    directory lacks runs of its lambda grid (``hxrepro.selection.GridIncomplete`` in the plan's process), so that its
    lambda cannot be chosen. ``missing`` holds their run ids, in grid order."""

    def __init__(self, preset: str, missing: Sequence[str]):
        self.preset = preset
        self.missing = tuple(missing)
        super().__init__(f"preset {preset} waits for its lambda grid: the runs {', '.join(self.missing)} are missing")


def run(args: Sequence[object], *, cwd: Path | None = None, data_dir: Path | None = None, label: str | None = None,
        tail_lines: int = 40) -> list[str]:
    """Run ``args`` (no shell), show its output, stdout and stderr, line by line as it comes, and return its lines.

    ``data_dir`` sets ``HX_DATA_DIR`` for the step; Python steps run unbuffered, with UTF-8 output. Raises
    ``CommandFailed`` with the exit code and the output, whose last ``tail_lines`` lines its message shows, when the
    step fails.
    """
    args = [str(arg) for arg in args]
    label = label or " ".join(args)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    if data_dir is not None:
        env["HX_DATA_DIR"] = str(data_dir)
    output: list[str] = []
    print(f"$ {label}", flush=True)
    with subprocess.Popen(args, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            output.append(line.rstrip("\n"))
    if process.returncode != 0:
        raise CommandFailed(label, process.returncode, output, tail_lines)
    return output


# --- the code bundle ---------------------------------------------------------------------------------

def _holds_info(archive: Path) -> bool:
    try:
        with zipfile.ZipFile(archive) as zf:
            return BUNDLE_INFO in zf.namelist()
    except zipfile.BadZipFile:
        return False


def locate_bundle(input_root: Path, *, exclude: Sequence[Path] = ()) -> Path:
    """The code bundle under ``input_root``: a ``hxrepro_kaggle.zip`` holding ``BUNDLE_INFO.json``, or a folder
    holding ``BUNDLE_INFO.json`` (the zip as Kaggle unpacks a Dataset made from it). A bundle inside a folder of
    ``exclude`` (the code folder an earlier install copied it to) is ignored. Raises ``FileNotFoundError``
    naming both layouts when there is none, ``RuntimeError`` listing them when there are several."""
    root = Path(input_root)
    skipped = [Path(folder).resolve() for folder in exclude]

    def outside(path: Path) -> bool:
        return not any(folder == path.resolve() or folder in path.resolve().parents for folder in skipped)

    archives = sorted(path for path in root.rglob(BUNDLE_ZIP) if path.is_file() and outside(path))
    found = [path for path in archives if _holds_info(path)]
    found += sorted(path.parent for path in root.rglob(BUNDLE_INFO) if path.is_file() and outside(path.parent))
    if len(found) > 1:
        raise RuntimeError(f"{len(found)} code bundles under {root}: {', '.join(map(str, found))}; attach one only")
    if not found:
        stale = ", ".join(str(path) for path in archives)
        hint = f" ({stale} has no {BUNDLE_INFO}: rebuild it with scripts/package_for_kaggle.py)" if stale else ""
        raise FileNotFoundError(f"no code bundle under {root}{hint}: attach the Dataset made from {BUNDLE_ZIP}, which "
                                f"Kaggle shows either as that zip or unpacked into a folder holding {BUNDLE_INFO}")
    return found[0]


def copy_bundle(bundle: Path, code_dir: Path) -> dict:
    """Unzip (a zip) or copy (a folder) ``bundle`` into ``code_dir`` and return its ``BUNDLE_INFO.json``.

    An earlier copy in ``code_dir`` is replaced; any other non-empty folder there is left alone (``RuntimeError``).
    Copied files are writable whatever the permissions of the read-only input.
    """
    bundle, code_dir = Path(bundle), Path(code_dir)
    if code_dir.exists():
        if not (code_dir / BUNDLE_INFO).is_file() and any(code_dir.iterdir()):
            raise RuntimeError(f"{code_dir} holds files but no copy of the bundle (no {BUNDLE_INFO}); move it away")
        shutil.rmtree(code_dir)
    if bundle.is_file():
        with zipfile.ZipFile(bundle) as zf:
            zf.extractall(code_dir)
    else:
        for path in sorted(bundle.rglob("*")):
            target = code_dir / path.relative_to(bundle)
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
    info = json.loads((code_dir / BUNDLE_INFO).read_text(encoding="utf8"))
    print(f"code bundle {bundle} -> {code_dir}: commit {info['git_commit']}{' (dirty)' if info['dirty'] else ''}, "
          f"built {info['built_at']}", flush=True)
    return info


def install_bundle(input_root: Path, code_dir: Path) -> dict:
    """Copy the bundle under ``input_root`` into ``code_dir`` and pip-install it, editable, with its Kaggle
    requirements and the ``dev`` extra (pytest); returns its ``BUNDLE_INFO.json``."""
    info = copy_bundle(locate_bundle(input_root, exclude=(Path(code_dir),)), code_dir)
    code = Path(code_dir)
    run([sys.executable, "-m", "pip", "install", "-r", code / "requirements-kaggle.txt"])
    run([sys.executable, "-m", "pip", "install", "-e", f"{code}[dev]"])
    return info


# --- data ----------------------------------------------------------------------------------------------

def check_cache(code_dir: Path, data_dir: Path) -> str:
    """The ``cache_sha256`` of the BERT cache installed in ``data_dir``; raises ``ValueError`` unless its content
    and its report give the value recorded in the bundle's ``BUNDLE_INFO.json``."""
    expected = json.loads((Path(code_dir) / BUNDLE_INFO).read_text(encoding="utf8"))["cache_sha256"][CACHE_MODE]
    cache = Path(data_dir) / "cache"
    reported = json.loads((cache / f"aligned_{CACHE_MODE}.report.json").read_text(encoding="utf8"))["cache_sha256"]
    content = hashlib.sha256(gzip.decompress((cache / f"aligned_{CACHE_MODE}.jsonl.gz").read_bytes())).hexdigest()
    if content != expected or reported != expected:
        raise ValueError(f"the {CACHE_MODE} cache in {cache} (content {content}, report {reported}) is not the one the "
                         f"bundle was built with ({expected}, {BUNDLE_INFO})")
    print(f"{CACHE_MODE} cache: cache_sha256 {content}, as in {BUNDLE_INFO}", flush=True)
    return content


def install_davidson(code_dir: Path, data_dir: Path) -> str:
    """Install the Davidson BERT cache, its report and its ``divisions.json`` that the bundle in ``code_dir`` ships
    (``DAVIDSON_FILES`` under its ``data/``) into ``data_dir``, where ``hx data --davidson`` writes them; return the
    cache's ``cache_sha256``.

    Raises ``ValueError``, installing nothing, unless the report is the one of a BERT cache and the SHA-256 of the
    cache's content (its uncompressed JSON lines) and of ``divisions.json`` are its ``cache_sha256`` and
    ``divisions_sha256``. Each file goes through a temporary file renamed once written.
    """
    shipped, data_dir = (Path(code_dir) / SHIPPED_CACHE).parent, Path(data_dir)
    cache, divisions, report_file = (shipped / name for name in DAVIDSON_FILES)
    report = json.loads(report_file.read_text(encoding="utf8"))
    content = hashlib.sha256(gzip.decompress(cache.read_bytes())).hexdigest()
    split = hashlib.sha256(divisions.read_bytes()).hexdigest()
    wrong = [f"{field} {report.get(field)!r}, not {want!r} ({what})"
             for field, want, what in (("mode", "bert", "the cache shipped"), ("cache_sha256", content, "its content"),
                                       ("divisions_sha256", split, "divisions.json")) if report.get(field) != want]
    if wrong:
        raise ValueError(f"{report_file} does not describe the files shipped beside it: {'; '.join(wrong)}; rebuild "
                         "the bundle with scripts/package_for_kaggle.py")
    for name in DAVIDSON_FILES:
        target = data_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        shutil.copyfile(shipped / name, tmp)
        os.replace(tmp, target)
    print(f"davidson bert cache: installed from {shipped}, cache_sha256 {content}; divisions.json, divisions_sha256 "
          f"{split}", flush=True)
    return content


def install_data(code_dir: Path, data_dir: Path) -> dict[str, str]:
    """Download the two pinned HateXplain files into ``data_dir`` and install the bundle's HateXplain BERT cache there
    instead of building it (``hx data --cache-from``), checked against its ``BUNDLE_INFO.json`` (``check_cache``), then
    Davidson's BERT cache and split, which every run's cross-dataset evaluation reads (``install_davidson``). Returns
    the ``cache_sha256`` of both caches, ``{"hatexplain": ..., "davidson": ...}``."""
    run([sys.executable, "-m", "hxrepro.cli", "data", "--cache-from", Path(code_dir) / SHIPPED_CACHE],
        data_dir=data_dir)
    return {"hatexplain": check_cache(code_dir, data_dir), "davidson": install_davidson(code_dir, data_dir)}


# --- preflight and the matrix --------------------------------------------------------------------------

def print_versions(*, require_cuda: bool = True) -> None:
    """Print the versions of Python, torch, transformers, tokenizers, numpy, scipy, pandas and scikit-learn, the CUDA
    version torch was built with and the CUDA device, as the runs will see them (a new Python process); fail without a
    CUDA device when ``require_cuda``."""
    run([sys.executable, "-c", VERSIONS, "require-cuda" if require_cuda else "any-device"],
        label="python -c <library versions and CUDA device>")


def smoke_commands(code_dir: Path, smoke_dir: Path) -> list[list[str]]:
    """``hx train`` of BERT-HateXplain on 32 posts for 1 epoch into ``smoke_dir`` (again if it holds a finished
    run), then ``hx explain`` of that run."""
    out = Path(smoke_dir) / "bert_hatexplain"
    hx = [sys.executable, "-m", "hxrepro.cli"]
    return [[*hx, "train", "--config", str(Path(code_dir) / SMOKE_CONFIG), "--limit", "32", "--epochs", "1",
             "--out", str(out), "--force"],
            [*hx, "explain", "--run", str(out)]]


def preflight(code_dir: Path, data_dir: Path, smoke_dir: Path, *, require_cuda: bool = True) -> None:
    """Before the long runs: the library versions and the GPU (``print_versions``), the unit tests shipped in the
    bundle, then a GPU smoke run with its explanations (``smoke_commands``). Raises on the first failure."""
    print_versions(require_cuda=require_cuda)
    run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"], cwd=code_dir, data_dir=data_dir)
    for command in smoke_commands(code_dir, smoke_dir):
        run(command, data_dir=data_dir)


def matrix_command(code_dir: Path, runs_dir: Path, seeds: Iterable[int], *, preset: str = PRESET,
                   only: Sequence[str] | None = None, epochs: int | None = None, limit: int | None = None,
                   require_crosseval: bool = False) -> list[str]:
    """``scripts/run_matrix.py --preset <preset> --seeds ... --runs-dir runs_dir`` of the bundle; then ``--epochs``
    and ``--limit`` when given (shortened runs, as the preflight's smoke runs are), ``--require-crosseval`` when asked
    (the matrix refuses its plan while a Davidson cache that its runs read is missing), and ``--only`` and the run ids
    of ``only`` unless it is None."""
    command = [sys.executable, str(Path(code_dir) / "scripts" / "run_matrix.py"), "--preset", preset,
               "--seeds", *(str(seed) for seed in seeds), "--runs-dir", str(runs_dir)]
    for flag, value in (("--epochs", epochs), ("--limit", limit)):
        command += [] if value is None else [flag, str(value)]
    command += ["--require-crosseval"] if require_crosseval else []
    return command if only is None else [*command, "--only", *only]


def run_matrix(code_dir: Path, data_dir: Path, runs_dir: Path, seeds: Iterable[int], *, preset: str = PRESET,
               only: Sequence[str] | None = None, epochs: int | None = None, limit: int | None = None,
               require_crosseval: bool = False) -> list[str]:
    """Train and post-process the runs of ``preset`` for ``seeds`` (those of ``only`` when given) into ``runs_dir``
    (finished runs are kept), with the options of ``matrix_command``. Returns the matrix's summary of its failed steps,
    [] when none failed.

    Exit code 1 after that summary (some steps failed, the matrix did the other runs) raises nothing: the summary
    goes to ``runs_dir/FAILED_RUNS.txt``, which ``pack_results`` packs and announces. Any other failure raises
    ``CommandFailed``: exit code 2 when the matrix refused its plan (a run id of ``only`` that the preset does not
    plan) or the runs directory is locked by another matrix, or by one that was killed (delete
    ``runs_dir/.matrix.lock``), exit code 1 without a summary when the matrix stopped before its runs.
    """
    failed = Path(runs_dir) / FAILED_RUNS
    failed.unlink(missing_ok=True)  # it describes an earlier matrix
    try:
        run(matrix_command(code_dir, runs_dir, seeds, preset=preset, only=only, epochs=epochs, limit=limit,
                           require_crosseval=require_crosseval), data_dir=data_dir)
    except CommandFailed as err:
        summary = _failure_summary(err.output) if err.returncode == 1 else []
        if not summary:
            raise
        failed.write_bytes(("\n".join([*FAILED_RUNS_HEADER, *summary]) + "\n").encode("utf8"))
        return summary
    return []


def _failure_summary(output: Sequence[str]) -> list[str]:
    """The last ``<n> runs, <k> failed steps`` line of ``output`` (k > 0) and every line after it, or []."""
    starts = [i for i, line in enumerate(output) if SUMMARY.fullmatch(line)]
    return list(output[starts[-1]:]) if starts else []


# --- results -------------------------------------------------------------------------------------------

def planned_runs(code_dir: Path, seeds: Iterable[int], *, preset: str = PRESET, only: Sequence[str] | None = None,
                 epochs: int | None = None, limit: int | None = None, runs_dir: Path | None = None,
                 where: Mapping[str, object] | None = None) -> list[str]:
    """The run ids of ``preset`` for ``seeds``, in plan order, as the bundle's ``scripts/run_matrix.py`` plans them,
    computed in a new Python process (``PLAN``) so that this kernel never imports ``hxrepro``: those of ``only`` when
    given; shortened by ``epochs`` and ``limit`` when given (their run ids say so); for a conditional preset, planned
    from the lambda grid in ``runs_dir``, which it needs; only the runs whose configuration has the values of
    ``where`` (field -> value) when given.

    Raises ``GridNotReady`` naming the runs that a conditional preset's grid lacks in ``runs_dir``, and
    ``CommandFailed`` when the plan fails otherwise, e.g. for a run id of ``only`` outside the preset."""
    seeds = [str(seed) for seed in seeds]
    options = {"only": None if only is None else list(only), "epochs": epochs, "limit": limit,
               "runs_dir": None if runs_dir is None else str(runs_dir)}
    options = {name: value for name, value in options.items() if value is not None}
    details = [f"only {' '.join(only)}"] if only is not None else []
    details += [f"{name} {value}" for name, value in (("epochs", epochs), ("limit", limit)) if value is not None]
    details += [f"planned from {runs_dir}"] if runs_dir is not None else []
    details += [f"with {', '.join(f'{name} {value!r}' for name, value in where.items())}"] if where else []
    output = run([sys.executable, "-c", PLAN, code_dir, preset, json.dumps({**options, "where": dict(where or {})}),
                  *seeds], label=f"python -c <the {preset} runs of seeds {' '.join(seeds)}"
                                 f"{''.join(f', {detail}' for detail in details)}>")
    waiting = [line[len(GRID_NOT_READY):] for line in output if line.startswith(GRID_NOT_READY)]
    if waiting:
        raise GridNotReady(preset, json.loads(waiting[-1]))
    planned = [line[len(PLANNED):] for line in output if line.startswith(PLANNED)]
    return json.loads(planned[-1])


def expected_files(result: dict) -> tuple[str, ...]:
    """Every file a finished run holds once its post-processing is done, from its ``result.json`` (``result``):
    ``result.json``, ``test_predictions.jsonl``, then the ``POST_PROCESSING`` of the dataset and number of classes of
    its config (a config written before the ``dataset`` field existed trains on ``hatexplain``). Raises ``KeyError``
    when ``result`` holds no config, or one that no post-processing covers."""
    config = result["config"]
    return (RESULT_FILE, PREDICTIONS_FILE, *POST_PROCESSING[config.get("dataset", "hatexplain"), config["num_classes"]])


def finished(raw: bytes | None) -> dict | None:
    """The ``result.json`` whose content is ``raw`` (None: no such file), parsed, when it is a finished run's: a JSON
    object with ``test`` and a ``config`` object, as training writes it last. Else None, also for content that is no
    UTF-8 JSON text (another encoding, a byte-order mark), which ``hx`` cannot read either."""
    if raw is None:
        return None
    try:
        result = json.loads(raw.decode("utf8"))
    except ValueError:  # not UTF-8 (UnicodeDecodeError), or not JSON
        return None
    return result if isinstance(result, dict) and "test" in result and isinstance(result.get("config"), dict) else None


def run_state(result_json: bytes | None, names: Iterable[str]) -> str:
    """The state of a run from the content of its ``result.json`` (``result_json``, None when it has none) and the
    names of its files: ``complete`` when they include every ``expected_files``, else ``missing`` and the files it
    lacks (``result.json`` alone while it holds no finished run's). Never raises: a config of no known kind says so.

    The one definition of a whole run, for a run folder (``_state``, the checklist of ``write_results``) and for a run
    saved in a zip (``scripts/colab_gpu.py``: what it restores, makes again and lists as done).
    """
    result = finished(result_json)
    if result is None:
        return f"missing {RESULT_FILE}"
    try:
        expected = expected_files(result)
    except (KeyError, TypeError):  # a dataset or a number of classes that no post-processing covers
        return "no post-processing known for its config"
    present = set(names)
    missing = [name for name in expected if name not in present]
    return f"missing {', '.join(missing)}" if missing else "complete"


def _state(run: Path) -> str:
    """``not started`` (no folder), else ``run_state`` of the run folder ``run``: ``complete``, or ``missing`` and the
    ``expected_files`` it lacks. Never raises: a folder of no known kind says so, and the zip is written all the
    same."""
    if not run.is_dir():
        return "not started"
    try:
        result_json = (run / RESULT_FILE).read_bytes()
    except OSError:  # no result.json
        result_json = None
    # every name expected_files can give is one of RUN_FILES
    return run_state(result_json, [name for name in RUN_FILES if (run / name).is_file()])


def write_results(runs_dir: Path, out_zip: Path, planned: Sequence[str], extras: Sequence[Path]) -> list[str]:
    """Write ``out_zip`` (whole, or not at all): ``RUN_FILES`` of every run folder in ``runs_dir`` as
    ``<run_id>/<file>``, and the ``extras`` in a folder named like the zip. Prints and returns a checklist: the
    planned runs, in plan order, then the other runs found, each complete or the ``expected_files`` it lacks, then
    the extras."""
    runs_dir, out_zip = Path(runs_dir), Path(out_zip)
    found = sorted(path.name for path in runs_dir.iterdir() if path.is_dir()) if runs_dir.is_dir() else []
    order = [*planned, *(name for name in found if name not in planned)]
    lines = []
    tmp = out_zip.with_name(out_zip.name + ".part")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            for run_id in order:
                for name in RUN_FILES:
                    if (runs_dir / run_id / name).is_file():
                        zf.write(runs_dir / run_id / name, f"{run_id}/{name}")
                lines.append(f"  {run_id}: {_state(runs_dir / run_id)}{'' if run_id in planned else ' (not planned)'}")
            for extra in map(Path, extras):
                name = f"{out_zip.stem}/{extra.name}"
                if extra.is_file():
                    zf.write(extra, name)
                lines.append(f"  {name}: {'packed' if extra.is_file() else 'missing'}")
        os.replace(tmp, out_zip)
    finally:
        tmp.unlink(missing_ok=True)
    complete = sum(_state(runs_dir / run_id) == "complete" for run_id in planned)
    lines.insert(0, f"{out_zip}: {complete} of {len(planned)} planned runs complete")
    for line in lines:
        print(line, flush=True)
    return lines


def pack_results(code_dir: Path, data_dir: Path, runs_dir: Path, seeds: Iterable[int], out_zip: Path, *,
                 preset: str = PRESET, only: Sequence[str] | None = None) -> list[str]:
    """``write_results`` of the runs of ``preset`` for ``seeds`` (those of ``only`` when given) as the planned runs,
    with the bundle's ``BUNDLE_INFO.json``, the installed cache's report and, after a matrix whose steps partly failed,
    ``FAILED_RUNS.txt`` as extras; then a banner naming the failed runs.

    When the planned run ids cannot be computed, the zip still holds every run folder found, and the error is raised
    once it is written.
    """
    failed = Path(runs_dir) / FAILED_RUNS
    extras = [Path(code_dir) / BUNDLE_INFO, Path(data_dir) / "cache" / f"aligned_{CACHE_MODE}.report.json"]
    extras += [failed] if failed.is_file() else []
    try:
        planned, error = planned_runs(code_dir, seeds, preset=preset, only=only), None
    except Exception as err:  # the runs found go into the zip all the same
        planned, error = [], err
    lines = write_results(runs_dir, out_zip, planned, extras)
    if failed.is_file():
        _announce_failures(failed, Path(out_zip))
    if error is not None:
        print("the planned runs could not be computed: the zip holds every run folder found", flush=True)
        raise error
    return lines


def _announce_failures(failed: Path, out_zip: Path) -> None:
    """The banner after the checklist: the failed runs, the content of ``failed`` and where the zip holds it."""
    text = failed.read_text(encoding="utf8").splitlines()
    rule = "=" * 100
    for line in (rule, f"FAILED RUNS: {', '.join(m[1] for m in map(FAILED_STEP.match, text) if m)}", *text,
                 f"Packed as {out_zip.stem}/{FAILED_RUNS} in {out_zip}: download the zip all the same. "
                 "README.md, section R2, says how to redo these runs.", rule):
        print(line, flush=True)
