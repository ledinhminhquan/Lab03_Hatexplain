"""The Colab notebook of every GPU run (notebooks/colab_gpu.ipynb) and its helpers (scripts/colab_gpu.py): the cells,
the runs saved to Drive and restored from it, the data, the preflight, the stages run by run, the locks of dead
matrices, the logs, the saves retried, one session per Drive folder, the checklist and the last sync of Drive."""
import ast
import builtins
import codecs
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest

from hxrepro import paths, selection, train
from hxrepro.cli import build_parser
from hxrepro.data.download import SHA256

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "colab_gpu.ipynb"


def _load(name, **imports):
    """scripts/<name>.py as a module; ``imports``, the modules it imports by name, are in sys.modules only while it
    loads (colab_gpu imports kaggle_r2, as the notebook's kernel does from CODE/scripts)."""
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        for imported, value in imports.items():
            patch.setitem(sys.modules, imported, value)
        spec.loader.exec_module(module)
    return module


k = _load("kaggle_r2")
c = _load("colab_gpu", kaggle_r2=k)
matrix = _load("run_matrix")


def test_the_helpers_are_loaded_without_staying_in_sys_modules():
    assert c.kaggle_r2 is k and sys.modules.get("kaggle_r2") is not k


CROSS = ["davidson_eval.json", "test_predictions_davidson.jsonl"]
TRAINED = ["result.json", "test_predictions.jsonl"]
THREE_CLASS = [*TRAINED, "explanations_top5.jsonl", "eraser_scores.json", *CROSS]
TWO_CLASS = [*TRAINED, "bias_scores.json", *CROSS]
DAVIDSON = [*TRAINED, *CROSS]  # trained on Davidson: neither rationales nor communities to be scored on


# --- the notebook --------------------------------------------------------------------------------------

PARAMETERS = ("DRIVE_DIR", "STAGES", "SEEDS", "WORK", "CODE", "DATA", "RUNS", "SMOKE")


def _notebook():
    """The notebook: nbformat 4.5, opened on a GPU, every cell with an id; a markdown cell for the user, then the
    code cells."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf8"))
    assert (nb["nbformat"], nb["nbformat_minor"]) == (4, 5) and nb["metadata"]["accelerator"] == "GPU"
    assert all(cell["id"] for cell in nb["cells"])
    assert [cell["cell_type"] for cell in nb["cells"]] == ["markdown", *["code"] * (len(nb["cells"]) - 1)]
    return nb


def _cells():
    """The source of every code cell of the notebook, in order (cell 1 is the first code cell)."""
    return ["".join(cell["source"]) for cell in _notebook()["cells"] if cell["cell_type"] == "code"]


def _colab(monkeypatch, **drive):
    """A stand-in for Colab's ``google.colab``, in sys.modules for the test: its ``drive`` has the functions
    ``drive``."""
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(**drive)
    google = types.ModuleType("google")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)


def _first_cell(monkeypatch):
    """Cell 1 run with a stand-in for ``google.colab.drive``: its parameters and the mount points it asked for."""
    mounted = []
    _colab(monkeypatch, mount=lambda mountpoint, **options: mounted.append(mountpoint))
    namespace = {}
    exec(_cells()[0], namespace)
    return {name: value for name, value in namespace.items() if name not in ("__builtins__", "drive")}, mounted


def test_the_first_cell_mounts_drive_and_holds_the_parameters(monkeypatch):
    parameters, mounted = _first_cell(monkeypatch)
    assert set(parameters) == set(PARAMETERS)
    assert parameters["DRIVE_DIR"] == "/content/drive/MyDrive/hxrepro" and mounted == ["/content/drive"]
    assert parameters["STAGES"] == list(c.STAGES) == ["r2", "opt2_bert", "davidson_bert", "opt2_bert_2x2",
                                                      "ablation_bert", "opt2_bert_lambda", "opt2_bert_best"]
    assert parameters["SEEDS"] == [42, 43, 44] and parameters["WORK"] == "/content/work"
    for name in ("CODE", "DATA", "RUNS", "SMOKE"):  # on the session's disk, never on Drive
        assert parameters[name].startswith("/content/work/"), name
        assert not parameters[name].startswith(parameters["DRIVE_DIR"]), name


def test_the_notebook_opens_on_an_a100_with_background_execution():
    assert _notebook()["metadata"]["colab"] == {"provenance": [], "gpuType": "A100", "background_execution": "on"}


def test_the_first_code_cell_says_how_to_run_the_session():
    header = " ".join(line.lstrip("# ") for line in _cells()[0].splitlines())  # the comment lines, as one text
    for needed in ("the spec's estimates, made before any run, not measurements",
                   "about 8-10 min per run on an A100", "the 39 registered runs take 5-7 h and all 55 about 8-9 h",
                   "a T4 is about 2.5-3x slower", "turn on background execution",
                   "stay until cell 4 prints the GPU and its smoke runs pass", "if it is a T4, switch to an A100",
                   "One session only per Drive folder", "the older session stops", "Wait for the last cell",
                   "the gpu_results_<stage>.zip files, gpu_failures.json and gpu_preflight.log of DRIVE_DIR"):
        assert needed in header, needed
    assert "two sessions working on one DRIVE_DIR overwrite" not in header  # the older one stops (colab_gpu._check)


def test_a_markdown_cell_first_tells_the_user_the_same_steps_in_vietnamese():
    guide = "".join(_notebook()["cells"][0]["source"])
    for needed in ("My Drive/hxrepro", "hxrepro_kaggle.zip", "File > Upload notebook", "A100", "Background execution",
                   "Run all", "smoke", "T4", "ước tính theo spec trước khi chạy, không phải số đo", "8–10 phút",
                   "5–7 giờ", "8–9 giờ", "2,5–3 lần", "một phiên", "notebook tự dừng phiên cũ", "ô cuối",
                   "`gpu_results_*.zip`, `gpu_failures.json` và `gpu_preflight.log`"):
        assert needed in guide, needed
    assert "ghi đè kết quả của nhau" not in guide  # the older session stops instead, as README.md says
    assert re.search("[ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹđ]", guide)  # written in Vietnamese
    assert all(cell.isascii() for cell in _cells())  # the code cells, comments included, stay in English


def test_the_checklist_cell_names_every_state_that_it_prints():
    comment = " ".join(line.lstrip("# ") for line in _cells()[6].splitlines() if line.startswith("#"))
    for state in ("done", "failed", "not run", "waiting for its lambda grid", c.UNPLANNED,
                  "plans no run (both arms keep lambda 100)"):
        assert state in comment, state


def test_every_cell_is_plain_python_with_no_path_under_kaggle():
    for number, cell in enumerate(_cells(), 1):
        tree = ast.parse(cell)  # no `!command` or `%magic`: a shell command that fails would not stop Run all
        assert not [line for line in cell.splitlines() if line.lstrip().startswith(("!", "%"))], number
        strings = [node.value for node in ast.walk(tree)
                   if isinstance(node, ast.Constant) and isinstance(node.value, str)]
        assert not [text for text in strings if "/kaggle" in text], number
    assert "/kaggle" not in NOTEBOOK.read_text(encoding="utf8")  # not even in a comment


def test_every_step_stands_alone_and_fails_loudly():
    for number, cell in enumerate(_cells()[1:], 2):
        tree = ast.parse(cell)
        assert ("kaggle_r2 as k" in cell or "colab_gpu as c" in cell) and "chdir" not in cell, number
        # each step imports what it uses again and reads only the parameters, so a restarted kernel stops it
        defined = set(PARAMETERS) | set(dir(builtins))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                defined |= {alias.asname or alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                defined.add(node.id)
        used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
        assert used <= defined, (number, used - defined)
        # every path is absolute: an f-string that starts from a parameter, never a relative literal
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr) and any(isinstance(part, ast.Constant) and "/" in part.value
                                                       for part in node.values):
                assert isinstance(node.values[0], ast.FormattedValue), (number, ast.unparse(node))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "/" in node.value:
                assert any(node in parent.values for parent in ast.walk(tree) if isinstance(parent, ast.JoinedStr)), (
                    number, node.value)


def test_every_step_imports_the_helpers_anew():
    """A bundle replaced on Drive counts in a live kernel too: before importing kaggle_r2 or colab_gpu, each step
    drops both from sys.modules and clears the import caches (zipimport keeps the directory of a zip it read)."""
    for number, cell in enumerate(_cells()[1:], 2):
        body = ast.parse(cell).body
        imports = [i for i, node in enumerate(body) if isinstance(node, ast.Import)
                   and {alias.name for alias in node.names} & {"kaggle_r2", "colab_gpu"}]
        before = [ast.unparse(node) for node in body[:imports[0]]]
        assert "for name in ('kaggle_r2', 'colab_gpu'):\n    sys.modules.pop(name, None)" in before, number
        assert "importlib.invalidate_caches()" in before, number


def test_the_steps_install_check_restore_run_list_and_sync_in_order():
    cells = _cells()
    assert len(cells) == 8
    assert [ast.unparse(ast.parse(cell).body[-1]) for cell in cells[1:]] == [
        "k.install_bundle(DRIVE_DIR, CODE)",
        "c.install_data(CODE, DATA)",
        "c.preflight(CODE, DATA, SMOKE, DRIVE_DIR)",  # its log goes to Drive
        "c.restore(DRIVE_DIR, RUNS, CODE)",
        "c.run_stages(CODE, DATA, RUNS, DRIVE_DIR, STAGES, SEEDS)",
        "c.summary(CODE, RUNS, DRIVE_DIR, STAGES, SEEDS)",
        "c.sync_drive()",
    ]


def test_the_last_cell_syncs_drive_with_the_helpers_of_the_installed_bundle(tmp_path):
    code = tmp_path / "work" / "hxrepro"
    shutil.copytree(REPO / "scripts", code / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    script = ("import sys, types\n"  # Colab's google.colab, which flushes Drive and unmounts it
              "flushed = []\n"
              "colab = types.ModuleType('google.colab')\n"
              "colab.drive = types.SimpleNamespace(flush_and_unmount=lambda **options: flushed.append(options))\n"
              "google = types.ModuleType('google')\n"
              "google.colab = colab\n"
              "sys.modules.update({'google': google, 'google.colab': colab})\n"
              f"CODE = {str(code)!r}\n{_cells()[-1]}\nprint('flushed:', flushed)\n")
    done = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True)  # stdlib only
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [
        "Drive synced and unmounted: download the gpu_results_<stage>.zip files from drive.google.com now; to run any "
        "cell again, use Run all (cell 1 mounts Drive)",
        "flushed: [{'timeout_ms': 1800000}]"]  # 30 minutes at most


REGISTERED = {"r2": 18, "opt2_bert": 6, "davidson_bert": 3, "opt2_bert_2x2": 6, "ablation_bert": 6}  # spec section 5


def test_the_stages_plan_the_39_registered_bert_runs_then_the_lambda_block(monkeypatch, tmp_path):
    parameters, _ = _first_cell(monkeypatch)
    static = [stage for stage in parameters["STAGES"] if stage not in c.CONDITIONAL_STAGES]
    planned = {stage: k.planned_runs(REPO, parameters["SEEDS"], preset=stage) for stage in static}
    assert {stage: len(run_ids) for stage, run_ids in planned.items()} == {**REGISTERED, "opt2_bert_lambda": 4}
    run_ids = [run_id for ids in planned.values() for run_id in ids]
    assert len(set(run_ids)) == 43 and all(run_id.startswith("bert") for run_id in run_ids)  # BERT: the GPU runs
    assert sum(len(planned[stage]) for stage in REGISTERED) == 39 and static[:5] == list(REGISTERED)
    # last, the conditional block, planned once the stages before it have trained its lambda grid
    assert parameters["STAGES"][-1] == "opt2_bert_best" and parameters["STAGES"][:-1] == static
    with pytest.raises(k.GridNotReady) as waiting:
        k.planned_runs(REPO, parameters["SEEDS"], preset="opt2_bert_best", runs_dir=tmp_path)
    assert len(waiting.value.missing) == 6 and set(waiting.value.missing) <= set(run_ids)


def test_the_conditional_stages_are_the_best_lambda_presets_with_the_record_of_their_choice():
    assert c.CONDITIONAL_STAGES == {preset: selection.SELECTION_FILES[variant]
                                    for preset, variant in matrix.BEST_LAMBDA_PRESETS.items()}


def _zip(path, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return path


INFO = {"git_commit": "0123abcd" * 5, "dirty": False, "built_at": "2026-11-21T00:00:00Z"}
NEEDED = ("scripts/colab_gpu.py", "data/cache/davidson_bert.report.json")  # what a bundle of this notebook ships


def _bundle(drive, layout="zip", lacking=(), helpers=None, info=INFO):
    """A code bundle in the Drive folder ``drive``: ``hxrepro_kaggle.zip`` or, for layout ``folder``, the folder it
    unpacks to. It holds BUNDLE_INFO.json (``info``), the notebook's helpers (``helpers``, else this repository's)
    and Davidson's report, less the files of ``lacking``."""
    helpers = helpers or {f"scripts/{name}": (REPO / "scripts" / name).read_text(encoding="utf8")
                          for name in ("kaggle_r2.py", "colab_gpu.py")}
    files = {"BUNDLE_INFO.json": json.dumps(info), **helpers, "data/cache/davidson_bert.report.json": "{}"}
    files = {name: text for name, text in files.items() if name not in lacking}
    if layout == "zip":
        return _zip(drive / "hxrepro_kaggle.zip", files)
    for name, text in files.items():
        (drive / "hxrepro_kaggle" / name).parent.mkdir(parents=True, exist_ok=True)
        (drive / "hxrepro_kaggle" / name).write_text(text, encoding="utf8")
    return drive / "hxrepro_kaggle"


def _finder():
    """Cell 2 up to the installation, as written in the notebook."""
    return _cells()[1].split("k.install_bundle")[0]


def _find(drive_dir):
    """Cell 2 up to the installation in a new Python process whose ``DRIVE_DIR`` is ``drive_dir``; then it prints
    where the helpers came from and what ``locate_bundle`` finds."""
    code = f"DRIVE_DIR = {str(drive_dir)!r}\n{_finder()}\nprint(k.__file__)\nprint(k.locate_bundle(DRIVE_DIR))"
    return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)


@pytest.mark.parametrize("layout", ["zip", "folder"])
def test_cell_2_takes_its_helpers_from_the_bundle_on_drive(tmp_path, layout):
    drive = tmp_path / "MyDrive" / "hxrepro"
    bundle = _bundle(drive, layout)
    _zip(drive / "gpu_results_r2.zip", {"bert_3c_lam0_s42/result.json": "{}"})  # results saved beside it: no bundle
    done = _find(drive)
    assert done.returncode == 0, done.stderr
    info, found, located = done.stdout.splitlines()
    assert info == f"code bundle {bundle}: commit 0123abc, dirty False"  # what the user checks against the build
    assert found.startswith(str(bundle)) and located == str(bundle)


@pytest.mark.parametrize("layout", ["zip", "folder"])
@pytest.mark.parametrize("lacking", NEEDED)
def test_cell_2_refuses_a_bundle_older_than_this_notebook(tmp_path, layout, lacking):
    bundle = _bundle(tmp_path / "hxrepro", layout, lacking=(lacking,))
    done = _find(tmp_path / "hxrepro")
    assert done.returncode == 1 and "ModuleNotFoundError" not in done.stderr
    assert (f"RuntimeError: {bundle} (commit 0123abc) is older than this notebook: rebuild it with "
            "scripts/package_for_kaggle.py") in done.stderr


@pytest.mark.parametrize("info", [{"built_at": "2026-11-21T00:00:00Z"}, {**INFO, "git_commit": None}],
                         ids=["no commit and no dirty flag", "a null commit"])
def test_cell_2_gives_the_rebuild_message_whatever_its_bundle_info_holds(tmp_path, info):
    """An odd BUNDLE_INFO.json (an older packager's, or one edited by hand) never stops cell 2's lines up to the
    installation with a KeyError or a TypeError: a bundle older than this notebook gets the rebuild message, a
    current one its commit line."""
    older = _bundle(tmp_path / "older", lacking=(NEEDED[0],), info=info)
    done = _find(tmp_path / "older")
    assert done.returncode == 1 and "KeyError" not in done.stderr and "TypeError" not in done.stderr
    assert (f"RuntimeError: {older} (commit None) is older than this notebook: rebuild it with "
            "scripts/package_for_kaggle.py") in done.stderr
    current = _bundle(tmp_path / "current", info=info)
    done = _find(tmp_path / "current")
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[0] == f"code bundle {current}: commit None, dirty {info.get('dirty')}"


def test_cell_2_without_the_bundle_says_where_it_looked(tmp_path):
    (tmp_path / "hxrepro").mkdir()
    done = _find(tmp_path / "hxrepro")
    assert done.returncode == 1 and "ModuleNotFoundError" not in done.stderr
    assert "FileNotFoundError" in done.stderr and str(tmp_path / "hxrepro") in done.stderr


def test_cell_2_keeps_one_bundle_only(tmp_path):
    zipped, unpacked = _bundle(tmp_path / "hxrepro"), _bundle(tmp_path / "hxrepro", "folder")
    done = _find(tmp_path / "hxrepro")
    assert done.returncode == 1 and "RuntimeError: 2 code bundles" in done.stderr and "keep one only" in done.stderr
    assert str(zipped) in done.stderr and str(unpacked) in done.stderr


def test_cell_2_imports_the_helpers_of_a_bundle_replaced_in_a_live_kernel(tmp_path):
    drive = tmp_path / "MyDrive" / "hxrepro"
    bundle = _bundle(drive, helpers={"scripts/kaggle_r2.py": "MARK = 'old'\n", "scripts/colab_gpu.py": "\n"})
    # rebuilt and put on Drive at the same path: its entries sit at other offsets, which a stale zip directory misreads
    newer = _bundle(tmp_path / "rebuilt", helpers={"scripts/colab_gpu.py": "#" * 300 + "\n",
                                                   "scripts/kaggle_r2.py": "MARK = 'new'\n"})
    code = (f"import shutil\nDRIVE_DIR = {str(drive)!r}\n{_finder()}\nprint('helpers:', k.MARK)\n"
            f"shutil.copyfile({str(newer)!r}, {str(bundle)!r})\n{_finder()}\nprint('helpers:', k.MARK)\n")
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    imported = [line for line in done.stdout.splitlines() if line.startswith("helpers:")]
    assert imported == ["helpers: old", "helpers: new"]


@pytest.mark.parametrize("number", [3, 4, 5, 6, 7, 8])
def test_the_later_steps_import_the_helpers_of_the_installed_bundle_in_a_live_kernel(tmp_path, number):
    code = tmp_path / "work" / "hxrepro"
    (code / "scripts").mkdir(parents=True)
    (code / "scripts" / "kaggle_r2.py").write_text("MARK = 'installed'\n", encoding="utf8")
    (code / "scripts" / "colab_gpu.py").write_text("import kaggle_r2\nMARK = 'installed'\n", encoding="utf8")
    body = ast.parse(_cells()[number - 1]).body
    steps = ast.unparse(ast.Module(body=body[:-1], type_ignores=[]))  # all but the call of the helper
    script = ("import sys, types\n"  # the helpers of an earlier bundle, imported by an earlier Run all
              "sys.modules['kaggle_r2'] = types.SimpleNamespace(MARK='stale')\n"
              "sys.modules['colab_gpu'] = types.SimpleNamespace(MARK='stale', kaggle_r2=sys.modules['kaggle_r2'])\n"
              f"CODE = {str(code)!r}\n{steps}\nprint(c.MARK, c.kaggle_r2.MARK)\n")
    done = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["installed", "installed"]


# --- runs, made up -------------------------------------------------------------------------------------

def _result(run_id, dataset=None, commit=None):
    """A finished run's ``result.json`` (bytes): the number of classes its id names, ``dataset`` when given, and when
    ``commit`` is given, the git commit of the code that made it (``env.code``, as training records it)."""
    config = {"num_classes": int(run_id.split("c_lam")[0][-1]), **({"dataset": dataset} if dataset else {})}
    env = {"env": {"code": {"git_commit": commit, "dirty": False, "source": "BUNDLE_INFO.json"}}} if commit else {}
    return json.dumps({"run_id": run_id, "config": config, "test": {}, **env}).encode("utf8")


def _files(run_id, names, dataset=None, commit=None):
    """The files ``names`` of a run: ``_result`` for ``result.json``, a made-up content naming the run and the file
    for any other."""
    return {name: _result(run_id, dataset, commit) if name == "result.json" else f"{run_id}/{name}\n".encode("utf8")
            for name in names}


def _run_dir(runs, run_id, names, dataset=None):
    folder = runs / run_id
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in _files(run_id, names, dataset).items():
        (folder / name).write_bytes(data)
    return folder


def _stage_zip(path, runs):
    """A results zip at ``path`` holding ``runs``, ``{run_id: {file: bytes}}``, as ``<run_id>/<file>``."""
    return _zip(path, {f"{run_id}/{name}": data for run_id, files in runs.items() for name, data in files.items()})


def _zip_content(path):
    with zipfile.ZipFile(path) as zf:
        assert zf.testzip() is None
        names = zf.namelist()
        assert len(names) == len(set(names))  # an entry is never there twice
        return {name: zf.read(name) for name in names}


def _tree(folder):
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


# --- restore -------------------------------------------------------------------------------------------

def test_restore_brings_back_the_whole_runs_only_and_never_replaces_a_run(tmp_path, capsys):
    drive, runs = tmp_path / "drive", tmp_path / "runs"
    whole = _files("bert_3c_lam0_s42", THREE_CLASS)
    _stage_zip(drive / "gpu_results_r2.zip", {
        "bert_3c_lam0_s42": whole,
        "bert_2c_lam0_s42": _files("bert_2c_lam0_s42", [*TRAINED, *CROSS]),  # its bias step failed
        "bert_3c_lam0_s43": _files("bert_3c_lam0_s43", THREE_CLASS[1:]),  # no result.json
        "bert_2c_lam0_s43": _files("bert_2c_lam0_s43", TWO_CLASS),  # whole, but RUNS holds this run already
    })
    davidson = _files("bert_3c_lam0_s42_davidson", DAVIDSON, dataset="davidson")
    _stage_zip(drive / "gpu_results_davidson_bert.zip", {"bert_3c_lam0_s42_davidson": davidson})
    here = _run_dir(runs, "bert_2c_lam0_s43", ["result.json", "model.pt"])  # e.g. made in this session
    before = _tree(here)
    assert c.restore(drive, runs) == ["bert_3c_lam0_s42_davidson", "bert_3c_lam0_s42"]  # zip by zip, by name
    assert _tree(runs / "bert_3c_lam0_s42") == whole and _tree(runs / "bert_3c_lam0_s42_davidson") == davidson
    assert _tree(here) == before  # never replaced
    assert sorted(path.name for path in runs.iterdir()) == [  # the incomplete runs are made again; no temporary folder
        "bert_2c_lam0_s43", "bert_3c_lam0_s42", "bert_3c_lam0_s42_davidson"]
    printed = capsys.readouterr().out
    assert "bert_2c_lam0_s42 (missing bias_scores.json)" in printed
    assert "bert_3c_lam0_s43 (missing result.json)" in printed
    assert c.restore(drive, runs) == []  # what was restored is in RUNS now: kept as it is


def test_restore_reads_the_run_files_of_whole_zips_only(tmp_path):
    drive, runs = tmp_path / "drive", tmp_path / "work" / "runs"
    whole = _files("bert_3c_lam0_s42", THREE_CLASS)
    entries = {f"bert_3c_lam0_s42/{name}": data
               for name, data in {**whole, "model.pt": b"weights", "notes.txt": b"no file of a run"}.items()}
    for folder in ("..", "C:x"):  # names that are no run folder, whole runs otherwise
        entries.update({f"{folder}/{name}": data for name, data in _files("bert_3c_lam0_s43", THREE_CLASS).items()})
    entries.update({f"escape/bert_3c_lam0_s44/{name}": data
                    for name, data in _files("bert_3c_lam0_s44", THREE_CLASS).items()})
    _zip(drive / "gpu_results_r2.zip", entries)
    # a save that never finished writing its temporary file (cut short, no whole zip): never read
    part = _stage_zip(drive / "gpu_results_opt2_bert.zip.part",
                      {"bert_2c_lam0_s44": _files("bert_2c_lam0_s44", TWO_CLASS)})
    part.write_bytes(part.read_bytes()[:-40])
    assert c.restore(drive, runs) == ["bert_3c_lam0_s42"]
    assert _tree(runs / "bert_3c_lam0_s42") == whole  # neither model.pt nor a file outside the run's
    assert sorted(path.name for path in tmp_path.iterdir()) == ["drive", "work"]
    assert [path.name for path in runs.iterdir()] == ["bert_3c_lam0_s42"]


def test_restore_without_any_zip_restores_nothing(tmp_path, capsys):
    (tmp_path / "drive").mkdir()
    assert c.restore(tmp_path / "drive", tmp_path / "runs") == []
    assert "nothing to restore" in capsys.readouterr().out


def test_a_damaged_zip_on_drive_stops_the_steps_that_read_it_and_says_what_to_do(tmp_path):
    drive, runs = tmp_path / "drive", tmp_path / "runs"
    damaged = drive / "gpu_results_r2.zip"
    damaged.parent.mkdir()
    damaged.write_bytes(b"PK\x03\x04 no zip")
    message = (re.escape(f"{damaged} is no readable zip (") + ".*"
               + re.escape(f"): move it out of {drive}, and its runs are made again"))
    run = _run_dir(runs, "bert_3c_lam0_s43", THREE_CLASS)
    for step in (lambda: c.restore(drive, runs), lambda: c.saved_runs(drive, "r2"),
                 lambda: c.append_run(drive, "r2", run)):
        with pytest.raises(zipfile.BadZipFile, match=message):
            step()
    assert damaged.read_bytes() == b"PK\x03\x04 no zip" and [path.name for path in drive.iterdir()] == [damaged.name]


# --- a whole .part of a missing zip --------------------------------------------------------------------

ORPHAN = {run_id: _files(run_id, THREE_CLASS) for run_id in ("bert_3c_lam0_s42", "bert_3c_lam0_s43")}


# the fixed name of the saves of earlier versions, or a name of its own (tempfile.mkstemp)
@pytest.mark.parametrize("part", ["gpu_results_r2.zip.part", "gpu_results_r2.zip.k3j_9x2a.part"])
@pytest.mark.parametrize("step", ["saved_runs", "restore", "append_run"])
def test_a_whole_part_that_a_save_never_renamed_is_taken_as_the_missing_zip(tmp_path, capsys, part, step):
    """On Drive, a rename over a file is no single operation: a session lost meanwhile can leave the .part alone."""
    drive, runs = tmp_path / "drive", tmp_path / "runs"
    content = _zip_content(_stage_zip(drive / part, ORPHAN))
    if step == "saved_runs":
        assert c.saved_runs(drive, "r2") == dict.fromkeys(ORPHAN, "complete")
    elif step == "restore":
        assert c.restore(drive, runs) == list(ORPHAN)
    else:  # the next run's save keeps the runs the .part holds
        assert c.append_run(drive, "r2", _run_dir(runs, "bert_3c_lam0_s44", THREE_CLASS)) == THREE_CLASS
    assert [path.name for path in drive.iterdir()] == ["gpu_results_r2.zip"]
    zipped = _zip_content(drive / "gpu_results_r2.zip")
    assert {name: data for name, data in zipped.items() if not name.startswith("bert_3c_lam0_s44/")} == content
    assert f"{drive / 'gpu_results_r2.zip'} was missing: took {part}, a whole zip" in capsys.readouterr().out


def test_the_newest_whole_part_is_taken_and_a_part_not_whole_is_never_read(tmp_path):
    drive = tmp_path / "drive"
    older = _stage_zip(drive / "gpu_results_r2.zip.part", {"bert_3c_lam0_s42": ORPHAN["bert_3c_lam0_s42"]})
    newer = _stage_zip(drive / "gpu_results_r2.zip.aaaa1111.part", ORPHAN)
    content = _zip_content(newer)
    cut = drive / "gpu_results_r2.zip.bbbb2222.part"  # its save stopped while it wrote it
    cut.write_bytes(newer.read_bytes()[:-40])
    damaged = drive / "gpu_results_r2.zip.cccc3333.part"  # an entry whose bytes are not those of its CRC
    damaged.write_bytes(newer.read_bytes().replace(b'"test": {}', b'"test": []', 1))
    for age, path in enumerate((older, newer, cut, damaged)):  # the newest ones are not whole
        os.utime(path, (1_700_000_000 + age, 1_700_000_000 + age))
    assert c.restore(drive, tmp_path / "runs") == list(ORPHAN)
    assert _zip_content(drive / "gpu_results_r2.zip") == content
    assert sorted(path.name for path in drive.iterdir()) == sorted(
        ["gpu_results_r2.zip", older.name, cut.name, damaged.name])  # left as they are


# --- append_run ----------------------------------------------------------------------------------------

def test_append_run_adds_each_run_to_its_stage_zip_and_keeps_the_others(tmp_path, capsys):
    drive, runs = tmp_path / "drive", tmp_path / "runs"
    first = _run_dir(runs, "bert_3c_lam0_s42", [*THREE_CLASS, "model.pt"])
    second = _run_dir(runs, "bert_2c_lam0_s42", [*TRAINED, *CROSS, "model.pt"])  # its bias step failed
    assert c.append_run(drive, "r2", first) == THREE_CLASS
    assert c.append_run(drive, "r2", second) == [*TRAINED, *CROSS]
    assert _zip_content(drive / "gpu_results_r2.zip") == {
        **{f"bert_3c_lam0_s42/{name}": (first / name).read_bytes() for name in THREE_CLASS},
        **{f"bert_2c_lam0_s42/{name}": (second / name).read_bytes() for name in [*TRAINED, *CROSS]}}  # no model.pt
    printed = capsys.readouterr().out
    assert "bert_3c_lam0_s42" in printed and "missing bias_scores.json" in printed
    # the second run once its bias step is redone: what it holds now replaces what the zip held of it
    (second / "bias_scores.json").write_bytes(b"{}\n")
    (second / "test_predictions.jsonl").write_bytes(b"made again\n")
    c.append_run(drive, "r2", second)
    assert _zip_content(drive / "gpu_results_r2.zip") == {
        **{f"bert_3c_lam0_s42/{name}": (first / name).read_bytes() for name in THREE_CLASS},
        **{f"bert_2c_lam0_s42/{name}": (second / name).read_bytes() for name in TWO_CLASS}}
    c.append_run(drive, "davidson_bert", _run_dir(runs, "bert_3c_lam0_s42_davidson", DAVIDSON, dataset="davidson"))
    assert set(_zip_content(drive / "gpu_results_davidson_bert.zip")) == {
        f"bert_3c_lam0_s42_davidson/{name}" for name in DAVIDSON}  # a zip per stage
    assert sorted(path.name for path in drive.iterdir()) == ["gpu_results_davidson_bert.zip", "gpu_results_r2.zip"]


@pytest.mark.parametrize("stale", ["garbage", "zip"])
def test_append_run_is_safe_with_a_part_file_left_by_a_write_that_never_finished(tmp_path, stale):
    drive, runs = tmp_path / "drive", tmp_path / "runs"
    _stage_zip(drive / "gpu_results_r2.zip", {"bert_3c_lam0_s42": _files("bert_3c_lam0_s42", THREE_CLASS)})
    part = drive / "gpu_results_r2.zip.part"
    if stale == "zip":  # whole, but never renamed: beside the zip, it is not what Drive holds
        _stage_zip(part, {"bert_3c_lam0_s44": _files("bert_3c_lam0_s44", THREE_CLASS)})
    else:
        part.write_bytes(b"PK\x03\x04 half a zip")
    before = part.read_bytes()
    c.append_run(drive, "r2", _run_dir(runs, "bert_3c_lam0_s43", THREE_CLASS))
    zipped = _zip_content(drive / "gpu_results_r2.zip")
    assert {name.split("/")[0] for name in zipped} == {"bert_3c_lam0_s42", "bert_3c_lam0_s43"}  # nothing of the .part
    assert part.read_bytes() == before  # neither read nor written: a save writes a temporary file of its own
    assert sorted(path.name for path in drive.iterdir()) == ["gpu_results_r2.zip", "gpu_results_r2.zip.part"]


def test_every_drive_write_goes_through_a_temporary_file_of_its_own(tmp_path, monkeypatch):
    code = _fake_code(tmp_path, {"r2": {"bert_3c_lam0_s42": (THREE_CLASS, None)}},
                      {"bert_3c_lam0_s42": "crosseval fails"})
    drive = tmp_path / "drive"
    renamed, replace = [], os.replace

    def recording(src, dst):
        renamed.append((Path(src), Path(dst)))
        replace(src, dst)

    monkeypatch.setattr(c.os, "replace", recording)
    c.run_stages(code, tmp_path / "data", tmp_path / "runs", drive, ["r2"], [42])
    to_drive = [(src, dst) for src, dst in renamed if dst.parent == drive]
    assert {dst.name for _, dst in to_drive} == {".session.json", "gpu_failures.json", "gpu_results_r2.zip"}
    for src, dst in to_drive:  # <name>.<random>.part beside it, never the fixed <name>.part of an earlier save
        assert src.parent == drive and re.fullmatch(re.escape(f"{dst.name}.") + r"\w+\.part", src.name), src
    assert len({src for src, _ in to_drive}) == len(to_drive)
    assert sorted(path.name for path in drive.iterdir()) == [".session.json", "gpu_failures.json",
                                                             "gpu_results_r2.zip"]  # no temporary file left


def test_with_drive_unmounted_nothing_is_written_on_the_sessions_disk(tmp_path):
    """After the last cell (flush_and_unmount), /content/drive is an empty folder: a step that writes DRIVE_DIR must
    raise, never fill a local folder that the checklist would then take for Drive."""
    mount = tmp_path / "content" / "drive"
    mount.mkdir(parents=True)
    drive = mount / "MyDrive" / "hxrepro"
    code = _fake_code(tmp_path, {"r2": {"bert_3c_lam0_s42": (THREE_CLASS, None)}})
    runs = tmp_path / "runs"
    _run_dir(runs, "bert_3c_lam0_s42", THREE_CLASS)  # whole here: to be saved
    with pytest.raises(FileNotFoundError):
        c.run_stages(code, tmp_path / "data", runs, drive, ["r2"], [42])
    with pytest.raises(FileNotFoundError):
        c.append_run(drive, "r2", runs / "bert_3c_lam0_s42")
    assert list(mount.iterdir()) == [] and _calls(code) == []


def test_a_drive_that_cannot_fsync_is_noted_once_and_written_all_the_same(tmp_path, monkeypatch, capsys):
    def no_fsync(fd):
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(c.os, "fsync", no_fsync)
    monkeypatch.setattr(c, "_fsync_failed", False)
    drive, runs = tmp_path / "drive", tmp_path / "runs"
    for run_id in ("bert_3c_lam0_s42", "bert_3c_lam0_s43"):
        c.append_run(drive, "r2", _run_dir(runs, run_id, THREE_CLASS))
    assert c.saved_runs(drive, "r2") == {"bert_3c_lam0_s42": "complete", "bert_3c_lam0_s43": "complete"}
    notes = [line for line in capsys.readouterr().out.splitlines() if line.startswith("note: ")]
    assert len(notes) == 1 and notes[0].startswith(f"note: fsync failed in {drive} ([Errno 22] Invalid argument)")


def test_a_save_that_fails_leaves_the_zip_on_drive_as_it_was(tmp_path, monkeypatch):
    drive, runs = tmp_path / "drive", tmp_path / "runs"
    earlier = _stage_zip(drive / "gpu_results_r2.zip", {"bert_3c_lam0_s42": _files("bert_3c_lam0_s42", THREE_CLASS)})
    before = earlier.read_bytes()
    run = _run_dir(runs, "bert_3c_lam0_s43", THREE_CLASS)

    def broken(self, *args, **kwargs):
        raise OSError("no space left on Drive")

    monkeypatch.setattr(zipfile.ZipFile, "write", broken)
    with pytest.raises(OSError, match="no space left"):
        c.append_run(drive, "r2", run)
    assert earlier.read_bytes() == before and sorted(path.name for path in drive.iterdir()) == ["gpu_results_r2.zip"]


def test_a_run_that_left_no_file_leaves_drive_as_it_was(tmp_path):
    drive, runs = tmp_path / "drive", tmp_path / "runs"
    earlier = _stage_zip(drive / "gpu_results_r2.zip", {"bert_3c_lam0_s42": _files("bert_3c_lam0_s42", TRAINED)})
    before = earlier.read_bytes()
    (runs / "bert_3c_lam0_s42").mkdir(parents=True)  # made again, and stopped before writing anything
    assert c.append_run(drive, "r2", runs / "bert_3c_lam0_s42") == []
    assert c.append_run(drive, "opt2_bert", runs / "bert_hatexplain_3c_lam100_s42_ce_tau0.2") == []  # no folder
    assert earlier.read_bytes() == before and sorted(path.name for path in drive.iterdir()) == ["gpu_results_r2.zip"]


def test_drive_and_the_kaggle_checklist_agree_on_every_kind_of_run(tmp_path):
    """One definition of a whole run (kaggle_r2.run_state): a run that Drive holds whole, which restore brings back and
    run_stages and the checklist call done, is one that kaggle_r2.pack_results calls complete in its run folder."""
    drive, runs = tmp_path / "drive", tmp_path / "runs"
    kinds = {"bert_2c_lam0_s42": [*TRAINED, *CROSS],  # its bias step failed
             "bert_3c_lam0_s42": THREE_CLASS, "bert_3c_lam0_s42_davidson": DAVIDSON,
             "bert_3c_lam0_s43": THREE_CLASS[1:],  # no result.json
             "bert_3c_lam0_s44": THREE_CLASS, "bert_3c_lam0_s45": THREE_CLASS,  # their result.json damaged below
             "bert_4c_lam0_s42": TRAINED}  # a number of classes that no post-processing covers
    for run_id, names in kinds.items():
        _run_dir(runs, run_id, names, dataset="davidson" if run_id.endswith("_davidson") else None)
    (runs / "bert_3c_lam0_s44" / "result.json").write_bytes(_result("bert_3c_lam0_s44")[:-1])  # cut short
    # behind a byte-order mark: hx reads result.json as UTF-8 text (cli.finished_result) and finds no finished run
    # there, so the matrix would train the run again
    (runs / "bert_3c_lam0_s45" / "result.json").write_bytes(codecs.BOM_UTF8 + _result("bert_3c_lam0_s45"))
    for run_id in kinds:
        c.append_run(drive, "r2", runs / run_id)
    saved = c.saved_runs(drive, "r2")
    assert [f"  {run_id}: {state}" for run_id, state in saved.items()] == k.write_results(
        runs, tmp_path / "packed.zip", sorted(kinds), [])[1:]
    assert saved == {"bert_2c_lam0_s42": "missing bias_scores.json", "bert_3c_lam0_s42": "complete",
                     "bert_3c_lam0_s42_davidson": "complete", "bert_3c_lam0_s43": "missing result.json",
                     "bert_3c_lam0_s44": "missing result.json", "bert_3c_lam0_s45": "missing result.json",
                     "bert_4c_lam0_s42": "no post-processing known for its config"}
    assert c.restore(drive, tmp_path / "restored") == ["bert_3c_lam0_s42", "bert_3c_lam0_s42_davidson"]


# --- data ----------------------------------------------------------------------------------------------

@pytest.mark.data("word_cache", "bert_cache", "davidson_divisions", "davidson_bert_cache")
@pytest.mark.git  # the bundle of this checkout names its commit
def test_the_data_step_installs_both_bert_caches_of_a_real_bundle(tmp_path):
    packager = _load("package_for_kaggle")
    bundle = packager.build_zip(tmp_path / "hxrepro_kaggle.zip", allow_dirty=True)
    code, data = tmp_path / "code", tmp_path / "data"
    k.copy_bundle(bundle, code)
    (data / "hatexplain").mkdir(parents=True)
    for name in SHA256:  # already downloaded, with the pinned hashes: nothing is fetched again
        shutil.copyfile(paths.data_dir() / "hatexplain" / name, data / "hatexplain" / name)
    reports = {name: json.loads((paths.cache_dir() / f"{name}_bert.report.json").read_text(encoding="utf8"))
               for name in ("aligned", "davidson")}
    assert c.install_data(code, data) == {"hatexplain": reports["aligned"]["cache_sha256"],
                                          "davidson": reports["davidson"]["cache_sha256"]}
    for name in ("aligned_bert.jsonl.gz", "aligned_bert.report.json", "davidson_bert.jsonl.gz",
                 "davidson_bert.report.json"):
        assert (data / "cache" / name).read_bytes() == (paths.cache_dir() / name).read_bytes(), name
    divisions = paths.data_dir() / "davidson" / "divisions.json"
    assert (data / "davidson" / "divisions.json").read_bytes() == divisions.read_bytes()
    assert not (data / "cache" / "aligned_word.jsonl.gz").exists()  # nothing built


def test_the_data_step_is_the_one_of_kaggle(tmp_path, monkeypatch):
    # one bundle for Kaggle and Colab: kaggle_r2.install_data installs both BERT caches, Davidson's included
    calls = []
    monkeypatch.setattr(k, "install_data", lambda *args: calls.append(args) or {"hatexplain": "h", "davidson": "d"})
    assert c.install_data(tmp_path / "code", tmp_path / "data") == {"hatexplain": "h", "davidson": "d"}
    assert calls == [(tmp_path / "code", tmp_path / "data")] and not hasattr(c, "install_davidson")


# --- preflight -----------------------------------------------------------------------------------------

def test_the_preflight_cross_evaluates_its_smoke_run_smokes_the_matrix_and_names_the_gpu(tmp_path, monkeypatch):
    code, data, smoke, drive = tmp_path / "code", tmp_path / "data", tmp_path / "smoke", tmp_path / "drive"
    drive.mkdir()
    calls = []
    monkeypatch.setattr(k, "preflight", lambda *args, **options: calls.append(("preflight", args, options)))
    monkeypatch.setattr(k, "run", lambda args, **options: calls.append(("run", [str(a) for a in args], options)) or [])
    monkeypatch.setattr(c, "smoke_matrix", lambda *args: calls.append(("smoke_matrix", args, {})))
    c.preflight(code, data, smoke, drive)
    assert calls[0] == ("preflight", (code, data, smoke), {"require_cuda": True})  # versions, CUDA, tests, smoke run
    (_, crosseval, options), matrix_smoke, (_, gpu, _) = calls[1:]
    _, explain = k.smoke_commands(code, smoke)
    args = build_parser().parse_args(crosseval[3:])
    assert crosseval[:3] == explain[:3] and (args.command, Path(args.run)) == ("crosseval", Path(explain[-1]))
    assert options == {"data_dir": data}  # HX_DATA_DIR: where the Davidson cache is installed
    assert matrix_smoke == ("smoke_matrix", (code, data, smoke), {})  # a tiny run of each GPU configuration
    assert gpu == [sys.executable, "-c", c.GPU_NAME]


@pytest.mark.parametrize("fails", [False, True])
def test_the_preflights_output_goes_to_drive_also_when_it_fails(tmp_path, monkeypatch, capsys, fails):
    drive = tmp_path / "drive"
    drive.mkdir()
    monkeypatch.setattr(k, "preflight", lambda *args, **options: print("383 passed, 22 skipped"))
    monkeypatch.setattr(k, "run", lambda args, **options: print("$", *map(str, args[1:3])) or [])

    def smoke_matrix(*args):
        print("preflight smoke run [1/5]")
        if fails:
            raise RuntimeError("1 of the 5 smoke runs of the preflight failed")

    monkeypatch.setattr(c, "smoke_matrix", smoke_matrix)
    if fails:
        with pytest.raises(RuntimeError, match="1 of the 5 smoke runs"):
            c.preflight(tmp_path / "code", tmp_path / "data", tmp_path / "smoke", drive)
    else:
        c.preflight(tmp_path / "code", tmp_path / "data", tmp_path / "smoke", drive)
    printed = capsys.readouterr().out
    log = (drive / "gpu_preflight.log").read_bytes().decode("utf8")
    assert "383 passed, 22 skipped\n" in printed and "preflight smoke run [1/5]\n" in printed
    assert log.startswith(printed) and "\r" not in log  # what the cell showed, in order, with LF line ends
    if fails:  # then why it stopped, as the cell's error says it
        assert log[len(printed):].startswith("Traceback (most recent call last):")
        assert log.endswith("RuntimeError: 1 of the 5 smoke runs of the preflight failed\n")
    else:
        assert log == printed
    assert sorted(path.name for path in drive.iterdir()) == ["gpu_preflight.log"]


def test_the_gpu_step_names_the_device_or_none():
    import torch

    printed = k.run([sys.executable, "-c", c.GPU_NAME])
    assert printed[-1] == f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}"


def test_the_smoke_runs_are_one_run_of_each_gpu_configuration_as_the_bundle_plans_it():
    smoke = c.smoke_runs(REPO)
    assert [stage for stage, _ in smoke] == ["opt2_bert", "opt2_bert_2x2", "ablation_bert", "davidson_bert", "r2"]
    planned = {stage: {cfg.run_id: cfg for cfg in matrix.plan(stage, [42], epochs=1, limit=64)} for stage, _ in smoke}
    proposed, b2_only, ablation, davidson, plain = (planned[stage][run_id] for stage, run_id in smoke)
    assert all((cfg.seed, cfg.epochs, cfg.limit, cfg.is_smoke) == (42, 1, 64, True)
               for cfg in (proposed, b2_only, ablation, davidson, plain))
    # beside kaggle_r2's smoke run (BERT-HateXplain as_run, 3 classes): ce and tau training with bias and the binary
    # cross-evaluation; the faithful loss at tau 0.2, explained with every head and the normal posts' attention, with
    # per-tweet Davidson drops; no attention supervision; training on Davidson; plain BERT with bias
    assert (proposed.num_classes, proposed.attention_loss_kind, proposed.tau) == (2, "ce", 0.2)
    assert (b2_only.num_classes, b2_only.attention_loss_kind, b2_only.tau) == (3, "faithful", 0.2)
    assert proposed.att_lambda == b2_only.att_lambda == 100 and proposed.train_att and b2_only.train_att
    assert (ablation.num_classes, ablation.train_att, ablation.att_lambda) == (3, False, 0)
    assert (davidson.dataset, davidson.model, davidson.num_classes) == ("davidson", "bert", 3)
    assert (plain.variant, plain.num_classes, plain.train_att) == ("bert", 2, False)


# --- a stand-in matrix ---------------------------------------------------------------------------------

# scripts/run_matrix.py of a made-up bundle: it plans the runs of scenario.json (a conditional preset only once its
# lambda grid is in the runs directory; a shortened run with the suffixes of its limit and epochs; a refused preset
# never: its plan raises ValueError, as a lambda grid holding another configuration makes the real one) and makes the
# run of --only by writing its files (and the record of a conditional preset's choice), or fails as the scenario says
# (outcome), logging every call to calls.txt. Like the real matrix, it holds the runs directory's .matrix.lock
# meanwhile, and stops with exit code 2 while another holds it.
FAKE_MATRIX = '''\
import argparse, json, os, sys
from pathlib import Path

from hxrepro.selection import GridIncomplete

CODE = Path(__file__).resolve().parents[1]
SCENARIO = json.loads((CODE / "scenario.json").read_text(encoding="utf8"))
CROSS = ("davidson_eval.json", "test_predictions_davidson.jsonl")


class Planned:
    def __init__(self, run_id, base, config):
        self.run_id, self.base = run_id, base
        for name, value in config.items():
            setattr(self, name, value)


def plan(preset, seeds, config_dir, *, only=None, epochs=None, limit=None, runs_dir=None):
    if preset in SCENARIO["refused"]:
        raise ValueError(SCENARIO["refused"][preset])
    grid = SCENARIO["grids"].get(preset)
    if grid is not None:
        missing = [run_id for run_id in grid if not (Path(runs_dir) / run_id / "result.json").is_file()]
        if missing:
            raise GridIncomplete("bert_hatexplain", missing, runs_dir)
    suffix = (f"_lim{limit}" if limit is not None else "") + (f"_ep{epochs}" if epochs is not None else "")
    planned = [Planned(base + suffix, base, SCENARIO["configs"].get(base, {})) for base in SCENARIO["presets"][preset]]
    if only is not None:
        unknown = [run_id for run_id in only if run_id not in {cfg.run_id for cfg in planned}]
        if unknown:
            raise ValueError(f"preset {preset!r} plans no run {', '.join(unknown)}")
        planned = [cfg for cfg in planned if cfg.run_id in only]
    return planned


def main():
    parser = argparse.ArgumentParser()
    for flag in ("--preset", "--runs-dir"):
        parser.add_argument(flag, required=True)
    for flag in ("--seeds", "--only"):
        parser.add_argument(flag, nargs="+")
    for flag in ("--epochs", "--limit"):
        parser.add_argument(flag, type=int)
    parser.add_argument("--require-crosseval", action="store_true")
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    (cfg,) = plan(args.preset, args.seeds, None, only=args.only, epochs=args.epochs, limit=args.limit,
                  runs_dir=runs_dir)
    with open(CODE / "calls.txt", "a", encoding="utf8") as log:
        log.write(f"{args.preset} {cfg.run_id}{' --require-crosseval' if args.require_crosseval else ''}\\n")
    outcome = SCENARIO["outcomes"].get(cfg.run_id, "complete")
    lock = runs_dir / ".matrix.lock"
    if outcome == "locked" or lock.exists():
        print(f"run_matrix: another run matrix is working in {runs_dir}: {lock} exists and names its process; if no "
              "matrix is running there, delete that file", file=sys.stderr)
        return 2
    runs_dir.mkdir(parents=True, exist_ok=True)
    lock.write_text(f"pid {os.getpid()}, started 2026-11-21 10:00:00\\n", encoding="utf8")
    try:
        return make(args, cfg, outcome, runs_dir)
    finally:  # never reached by a matrix killed hard
        lock.unlink()


def make(args, cfg, outcome, runs_dir):
    if args.preset in SCENARIO["records"]:  # as the real matrix records its choice of lambda once it holds runs_dir
        record = {"preset": args.preset, "recorded_by": cfg.run_id}
        (runs_dir / SCENARIO["records"][args.preset]).write_text(json.dumps(record) + "\\n", encoding="utf8")
    out = runs_dir / cfg.run_id
    out.mkdir(parents=True, exist_ok=True)
    if outcome == "killed":  # e.g. by the out-of-memory killer while it trains: its lock stays behind
        print("epoch 1 of 3", flush=True)
        os._exit(137)
    for name, text in SCENARIO["files"][cfg.base].items():
        if outcome == "complete" or name not in CROSS:
            (out / name).write_text(text, encoding="utf8")
    if outcome == "crosseval fails":
        print("1 runs, 1 failed steps")
        print(f"  {cfg.run_id}  crosseval  RuntimeError: made-up failure")
        return 1
    print("1 runs, 0 failed steps")  # "no crosseval": no step failed, but none was cross-evaluated
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def _scenario(code, presets, outcomes, *, grids=None, records=None, configs=None, refused=None):
    """``presets``: ``{stage: {run_id: (files, dataset)}}``, the files a run that the matrix makes holds (and
    ``model.pt``); ``outcomes``: ``{run_id: "crosseval fails" | "no crosseval" | "locked" | "killed"}``, complete
    otherwise ("killed": the matrix dies holding the lock, its run folder started);
    ``grids``: ``{stage: [run_id, ...]}``, the lambda grid that a conditional stage is planned from; ``records``:
    ``{stage: file}``, the record of its choice that its matrix writes; ``configs``: ``{run_id: {field: value}}``,
    what the plan's configurations hold; ``refused``: ``{stage: message}``, the ValueError that the stage's plan
    raises."""
    files = {run_id: {name: data.decode("utf8") for name, data in _files(run_id, [*names, "model.pt"], dataset).items()}
             for runs in presets.values() for run_id, (names, dataset) in runs.items()}
    scenario = {"presets": {stage: list(runs) for stage, runs in presets.items()}, "outcomes": outcomes,
                "files": files, "grids": grids or {}, "records": records or {}, "configs": configs or {},
                "refused": refused or {}}
    (code / "scenario.json").write_text(json.dumps(scenario), encoding="utf8")


def _fake_code(tmp_path, presets, outcomes=None, **scenario):
    code = tmp_path / "code"
    (code / "scripts").mkdir(parents=True)
    (code / "scripts" / "run_matrix.py").write_text(FAKE_MATRIX, encoding="utf8")
    _scenario(code, presets, outcomes or {}, **scenario)
    return code


def _calls(code):
    log = code / "calls.txt"
    return log.read_text(encoding="utf8").splitlines() if log.exists() else []


def _failures(drive):
    return json.loads((drive / "gpu_failures.json").read_text(encoding="utf8"))


LOG = "colab.log"  # what the kernel printed while it made a run, saved with its files


def _entries(run_id, names):
    """The entries of a results zip of a run made in a pass: its files ``names`` and its log."""
    return {f"{run_id}/{name}" for name in [*names, LOG]}


STAGE_RUNS = {
    "r2": {"bert_3c_lam0_s42": (THREE_CLASS, None), "bert_2c_lam0_s42": (TWO_CLASS, None)},
    "davidson_bert": {"bert_3c_lam0_s42_davidson": (DAVIDSON, "davidson")},
}
STAGES = list(STAGE_RUNS)


def test_one_round_of_the_notebook_survives_a_lost_session(tmp_path, capsys):
    """Cells 5 to 7 on a stand-in matrix: a run fails and the others go on, each run reaches Drive as soon as it ends;
    then the session is lost, and Run all again restores the whole runs and makes the failed one only."""
    code = _fake_code(tmp_path, STAGE_RUNS, {"bert_2c_lam0_s42": "crosseval fails"})
    data, runs, drive = tmp_path / "work" / "data", tmp_path / "work" / "runs", tmp_path / "drive"
    assert c.restore(drive, runs) == []
    failures = c.run_stages(code, data, runs, drive, STAGES, [42])
    assert failures == [{"stage": "r2", "run_id": "bert_2c_lam0_s42",
                         "reason": "crosseval RuntimeError: made-up failure"}]
    assert _failures(drive) == failures
    assert _calls(code) == ["r2 bert_3c_lam0_s42", "r2 bert_2c_lam0_s42", "davidson_bert bert_3c_lam0_s42_davidson"]
    r2 = _zip_content(drive / "gpu_results_r2.zip")
    assert set(r2) == {*_entries("bert_3c_lam0_s42", THREE_CLASS),
                       *_entries("bert_2c_lam0_s42", [*TRAINED, "bias_scores.json"])}  # as it ended
    assert set(_zip_content(drive / "gpu_results_davidson_bert.zip")) == _entries("bert_3c_lam0_s42_davidson", DAVIDSON)
    printed = capsys.readouterr().out
    assert "3 runs planned in 2 stages for seeds 42: 0 done (whole on Drive), 3 to make" in printed
    time = r"\d+m \d\ds"
    assert re.search(rf"\[1/3\] r2 bert_3c_lam0_s42: done in {time}; 2 runs left, about {time}", printed)
    assert re.search(rf"\[2/3\] r2 bert_2c_lam0_s42: FAILED after {time} \(crosseval RuntimeError: made-up "
                     rf"failure\); 1 runs left, about {time}", printed)
    assert re.search(rf"\[3/3\] davidson_bert bert_3c_lam0_s42_davidson: done in {time}; 0 runs left", printed)
    banner = printed[printed.rindex("FAILED RUNS:"):].splitlines()
    assert banner[0] == "FAILED RUNS: bert_2c_lam0_s42"
    assert banner[1] == "  r2  bert_2c_lam0_s42: crosseval RuntimeError: made-up failure"
    assert set(banner[-1]) == {"="}
    assert c.summary(code, runs, drive, STAGES, [42]) == {
        "r2": {"done": ["bert_3c_lam0_s42"], "failed": ["bert_2c_lam0_s42"], "not run": []},
        "davidson_bert": {"done": ["bert_3c_lam0_s42_davidson"], "failed": [], "not run": []}}

    shutil.rmtree(tmp_path / "work")  # the session is lost: its disk is wiped, Drive stays
    _scenario(code, STAGE_RUNS, {})  # whatever broke the cross-dataset evaluation is fixed
    assert c.restore(drive, runs) == ["bert_3c_lam0_s42_davidson", "bert_3c_lam0_s42"]
    assert c.run_stages(code, data, runs, drive, STAGES, [42]) == []
    assert _calls(code)[3:] == ["r2 bert_2c_lam0_s42"]  # only the run that was not whole on Drive
    assert _failures(drive) == []  # the failures of the latest pass only
    assert set(_zip_content(drive / "gpu_results_r2.zip")) == {*_entries("bert_3c_lam0_s42", THREE_CLASS),
                                                               *_entries("bert_2c_lam0_s42", TWO_CLASS)}
    assert c.summary(code, runs, drive, STAGES, [42]) == {
        "r2": {"done": ["bert_3c_lam0_s42", "bert_2c_lam0_s42"], "failed": [], "not run": []},
        "davidson_bert": {"done": ["bert_3c_lam0_s42_davidson"], "failed": [], "not run": []}}


def test_a_run_done_on_drive_is_never_made_again_even_without_a_restore(tmp_path):
    code = _fake_code(tmp_path, STAGE_RUNS)
    drive = tmp_path / "drive"
    saved = {f"bert_2c_lam0_s42/{name}": data for name, data in _files("bert_2c_lam0_s42", TWO_CLASS).items()}
    _zip(drive / "gpu_results_r2.zip", saved)
    assert c.run_stages(code, tmp_path / "data", tmp_path / "runs", drive, ["r2"], [42]) == []
    assert _calls(code) == ["r2 bert_3c_lam0_s42"]
    zipped = _zip_content(drive / "gpu_results_r2.zip")
    assert {name: data for name, data in zipped.items() if name.startswith("bert_2c")} == saved  # kept as it was


def test_a_run_whole_here_but_not_on_drive_is_saved_without_being_made_again(tmp_path):
    code = _fake_code(tmp_path, {"r2": STAGE_RUNS["r2"]})
    runs, drive = tmp_path / "runs", tmp_path / "drive"
    here = _run_dir(runs, "bert_3c_lam0_s42", [*THREE_CLASS, "model.pt"])  # e.g. Drive was full when it ended
    assert c.run_stages(code, tmp_path / "data", runs, drive, ["r2"], [42]) == []
    assert _calls(code) == ["r2 bert_2c_lam0_s42"]
    assert {name: data for name, data in _zip_content(drive / "gpu_results_r2.zip").items()
            if name.startswith("bert_3c")} == {f"bert_3c_lam0_s42/{name}": (here / name).read_bytes()
                                              for name in THREE_CLASS}


def test_a_run_whose_matrix_stops_is_listed_and_the_next_run_starts(tmp_path, capsys):
    code = _fake_code(tmp_path, {"r2": STAGE_RUNS["r2"]}, {"bert_3c_lam0_s42": "locked"})
    runs, drive = tmp_path / "runs", tmp_path / "drive"
    failures = c.run_stages(code, tmp_path / "data", runs, drive, ["r2"], [42])
    assert [(f["stage"], f["run_id"]) for f in failures] == [("r2", "bert_3c_lam0_s42")]
    assert "exit code 2" in failures[0]["reason"] and "another run matrix is working" in failures[0]["reason"]
    assert _calls(code) == ["r2 bert_3c_lam0_s42", "r2 bert_2c_lam0_s42"]
    assert set(_zip_content(drive / "gpu_results_r2.zip")) == {  # the log of the run that never started too
        f"bert_3c_lam0_s42/{LOG}", *_entries("bert_2c_lam0_s42", TWO_CLASS)}
    banner = capsys.readouterr().out.split("FAILED RUNS: bert_3c_lam0_s42\n")[1].splitlines()
    # the lock is named, and how to get rid of it; running the cell again would not make the run while it is there
    assert (f"Another run matrix held {runs / '.matrix.lock'}: if no run matrix is running, delete that file, then "
            "run the cell again: it makes the failed runs again (and never a run that is done).") in banner
    assert not [line for line in banner if line.startswith("Running the cell again")]


def test_a_matrix_killed_by_a_signal_is_said_to_be(tmp_path, monkeypatch):
    def killed(*args, **options):  # a negative exit code: the matrix ended by a signal (POSIX)
        raise k.CommandFailed("run_matrix.py ...", -9, ["epoch 1 of 3"])

    monkeypatch.setattr(k, "run_matrix", killed)
    assert c._make(tmp_path / "code", tmp_path / "data", tmp_path / "runs", "r2", "bert_3c_lam0_s42", [42]) == [
        "run_matrix.py killed by signal 9 (e.g. out of memory)"]


def test_a_matrix_that_cannot_be_started_fails_its_run_with_the_traceback_in_its_log(tmp_path, monkeypatch, capsys):
    code = _fake_code(tmp_path, {"r2": {"bert_3c_lam0_s42": (THREE_CLASS, None)}})
    runs = tmp_path / "runs"

    def cannot_start(*args, **options):
        raise FileNotFoundError("no such interpreter")

    monkeypatch.setattr(k, "run_matrix", cannot_start)
    failures = c.run_stages(code, tmp_path / "data", runs, tmp_path / "drive", ["r2"], [42])
    assert failures == [{"stage": "r2", "run_id": "bert_3c_lam0_s42",
                         "reason": "FileNotFoundError: no such interpreter"}]
    printed = capsys.readouterr().out
    log = (runs / "bert_3c_lam0_s42" / LOG).read_text(encoding="utf8")
    for text in (printed, log):  # the cell shows the traceback, and the run's log keeps it
        assert "Traceback (most recent call last):" in text and "in cannot_start" in text, text


def test_a_run_of_no_known_kind_is_a_failure_of_its_stage(tmp_path):
    code = _fake_code(tmp_path, {"r2": {"bert_4c_lam0_s42": (TRAINED, None)}})  # 4 classes: no post-processing
    runs, drive = tmp_path / "runs", tmp_path / "drive"
    assert c.run_stages(code, tmp_path / "data", runs, drive, ["r2"], [42]) == [
        {"stage": "r2", "run_id": "bert_4c_lam0_s42",
         "reason": "incomplete after a matrix without failed steps: no post-processing known for its config"}]
    assert c._dir_state(runs / "bert_4c_lam0_s42") == "no post-processing known for its config"
    assert c.summary(code, runs, drive, ["r2"], [42])["r2"] == {"done": [], "failed": ["bert_4c_lam0_s42"],
                                                                "not run": []}


def test_a_run_that_lacks_files_after_a_matrix_without_failed_steps_is_a_failure(tmp_path):
    code = _fake_code(tmp_path, {"davidson_bert": STAGE_RUNS["davidson_bert"]},
                      {"bert_3c_lam0_s42_davidson": "no crosseval"})  # e.g. the Davidson cache was not installed
    failures = c.run_stages(code, tmp_path / "data", tmp_path / "runs", tmp_path / "drive", ["davidson_bert"], [42])
    assert [f["run_id"] for f in failures] == ["bert_3c_lam0_s42_davidson"]
    assert "missing davidson_eval.json, test_predictions_davidson.jsonl" in failures[0]["reason"]


def test_a_run_that_cannot_be_saved_is_listed_and_saved_by_the_next_pass(tmp_path, monkeypatch):
    code = _fake_code(tmp_path, {"davidson_bert": STAGE_RUNS["davidson_bert"]})
    runs, drive = tmp_path / "runs", tmp_path / "drive"
    save = c.append_run

    def full(*args, **options):
        raise OSError("Drive is full")

    monkeypatch.setattr(c, "append_run", full)
    failures = c.run_stages(code, tmp_path / "data", runs, drive, ["davidson_bert"], [42])
    assert failures == [{"stage": "davidson_bert", "run_id": "bert_3c_lam0_s42_davidson",
                         "reason": f"not saved to Drive: OSError: Drive is full; {c.NOT_SAVED}"}]
    monkeypatch.setattr(c, "append_run", save)
    assert c.run_stages(code, tmp_path / "data", runs, drive, ["davidson_bert"], [42]) == []
    assert _calls(code) == ["davidson_bert bert_3c_lam0_s42_davidson"]  # saved, not made again
    assert set(_zip_content(drive / "gpu_results_davidson_bert.zip")) == _entries("bert_3c_lam0_s42_davidson",
                                                                                  DAVIDSON)


def _flaky_drive(monkeypatch, broken):
    """``append_run`` raising ``OSError`` for the runs of ``broken`` (run id -> how many saves of it fail, -1: all);
    returns the run ids of every save asked for, in order."""
    save, asked = c.append_run, []

    def flaky(drive_dir, stage, run_dir, extras=()):
        asked.append(Path(run_dir).name)
        if broken.get(Path(run_dir).name, 0):
            broken[Path(run_dir).name] -= 1
            raise OSError(107, "Transport endpoint is not connected")  # the mount of Drive lost
        return save(drive_dir, stage, run_dir, extras=extras)

    monkeypatch.setattr(c, "append_run", flaky)
    return asked


def test_a_drive_error_heals_at_the_next_save_that_works_within_the_pass(tmp_path, monkeypatch, capsys):
    code = _fake_code(tmp_path, {"r2": STAGE_RUNS["r2"]})
    drive = tmp_path / "drive"
    asked = _flaky_drive(monkeypatch, {"bert_3c_lam0_s42": 1})
    assert c.run_stages(code, tmp_path / "data", tmp_path / "runs", drive, ["r2"], [42]) == []
    assert asked == ["bert_3c_lam0_s42", "bert_2c_lam0_s42", "bert_3c_lam0_s42"]  # saved again after the next save
    assert _calls(code) == ["r2 bert_3c_lam0_s42", "r2 bert_2c_lam0_s42"] and _failures(drive) == []
    assert c.saved_runs(drive, "r2") == {"bert_2c_lam0_s42": "complete", "bert_3c_lam0_s42": "complete"}
    printed = capsys.readouterr().out
    # a banner at once, before the next run starts
    banner = printed.index(f"NOT SAVED TO DRIVE: r2 bert_3c_lam0_s42 (OSError: [Errno 107] Transport endpoint is not "
                           f"connected): {c.NOT_SAVED}")
    assert banner < printed.index("[2/2] r2 bert_2c_lam0_s42") and "no run failed in this pass" in printed


def test_a_run_whole_here_that_drive_never_takes_is_retried_and_its_banner_says_how_to_save_it(tmp_path, monkeypatch,
                                                                                               capsys):
    code = _fake_code(tmp_path, {"r2": {**STAGE_RUNS["r2"], "bert_3c_lam0_s43": (THREE_CLASS, None)}},
                      {"bert_3c_lam0_s43": "crosseval fails"})
    runs, drive = tmp_path / "runs", tmp_path / "drive"
    asked = _flaky_drive(monkeypatch, {"bert_3c_lam0_s42": -1, "bert_3c_lam0_s43": -1})
    failures = c.run_stages(code, tmp_path / "data", runs, drive, ["r2"], [42])
    error = "not saved to Drive: OSError: [Errno 107] Transport endpoint is not connected"
    assert failures == [  # bert_3c_lam0_s43 is not whole: made again, never saved again in this pass
        {"stage": "r2", "run_id": "bert_3c_lam0_s42", "reason": f"{error}; {c.NOT_SAVED}"},
        {"stage": "r2", "run_id": "bert_3c_lam0_s43", "reason": f"crosseval RuntimeError: made-up failure; {error}"}]
    # bert_3c_lam0_s42 again after the save of bert_2c_lam0_s42, which worked, and once at the end
    assert asked == ["bert_3c_lam0_s42", "bert_2c_lam0_s42", "bert_3c_lam0_s42", "bert_3c_lam0_s43",
                     "bert_3c_lam0_s42"]
    assert _failures(drive) == failures and c._dir_state(runs / "bert_3c_lam0_s42") == "complete"
    printed = capsys.readouterr().out
    assert printed.count("NOT SAVED TO DRIVE: ") == 1  # at the first such failure
    banner = printed[printed.rindex("FAILED RUNS:"):].splitlines()
    assert f"  r2  bert_3c_lam0_s42: {error}; {c.NOT_SAVED}" in banner
    assert ("Running the cell again makes the failed runs again (and never a run that is done); those whole in RUNS "
            "are saved, not made again.") in banner


def test_a_pass_replaces_the_failures_of_its_own_stages_only(tmp_path):
    code = _fake_code(tmp_path, STAGE_RUNS)
    runs, drive = tmp_path / "runs", tmp_path / "drive"
    drive.mkdir()
    earlier = [{"stage": "r2", "run_id": "bert_2c_lam0_s42", "reason": "crosseval RuntimeError: x"},
               {"stage": "davidson_bert", "run_id": "bert_3c_lam0_s42_davidson", "reason": "explain RuntimeError: y"}]
    (drive / "gpu_failures.json").write_text(json.dumps(earlier), encoding="utf8")
    assert c.run_stages(code, tmp_path / "data", runs, drive, ["davidson_bert"], [42]) == []
    assert _failures(drive) == earlier[:1]  # those of r2, a stage that this pass did not run, stay
    assert c.summary(code, runs, drive, STAGES, [42]) == {
        "r2": {"done": [], "failed": ["bert_2c_lam0_s42"], "not run": ["bert_3c_lam0_s42"]},
        "davidson_bert": {"done": ["bert_3c_lam0_s42_davidson"], "failed": [], "not run": []}}


def test_the_checklist_says_per_stage_what_is_done_failed_or_not_run(tmp_path, capsys):
    presets = {"r2": {run_id: (THREE_CLASS, None) for run_id in ("bert_3c_lam0_s42", "bert_3c_lam0_s43",
                                                                  "bert_3c_lam0_s44", "bert_3c_lam0_s45")},
               "opt2_bert": {"bert_hatexplain_3c_lam100_s42_ce_tau0.2": (THREE_CLASS, None)}}
    code, runs, drive = _fake_code(tmp_path, presets), tmp_path / "runs", tmp_path / "drive"
    _stage_zip(drive / "gpu_results_r2.zip", {"bert_3c_lam0_s42": _files("bert_3c_lam0_s42", THREE_CLASS),
                                              "bert_3c_lam0_s43": _files("bert_3c_lam0_s43", TRAINED)})
    (drive / "gpu_failures.json").write_text(json.dumps([
        {"stage": "r2", "run_id": "bert_3c_lam0_s43", "reason": "explain RuntimeError: x"}]), encoding="utf8")
    _run_dir(runs, "bert_3c_lam0_s44", THREE_CLASS)  # whole here, not on Drive
    _run_dir(runs, "bert_hatexplain_3c_lam100_s42_ce_tau0.2", ["model.pt"])  # stopped before its result.json
    assert c.summary(code, runs, drive, ["r2", "opt2_bert"], [42]) == {
        "r2": {"done": ["bert_3c_lam0_s42"], "failed": ["bert_3c_lam0_s43"],
               "not run": ["bert_3c_lam0_s44", "bert_3c_lam0_s45"]},
        "opt2_bert": {"done": [], "failed": [], "not run": ["bert_hatexplain_3c_lam100_s42_ce_tau0.2"]}}
    printed = capsys.readouterr().out.splitlines()
    assert printed[printed.index("r2: 4 runs: 1 done, 1 failed, 2 not run"):][:5] == [
        "r2: 4 runs: 1 done, 1 failed, 2 not run",
        "  bert_3c_lam0_s42: done",
        "  bert_3c_lam0_s43: failed: explain RuntimeError: x",
        "  bert_3c_lam0_s44: not run (whole in this session, not on Drive: run cell 6 again to save it)",
        "  bert_3c_lam0_s45: not run",
    ]
    assert "  bert_hatexplain_3c_lam100_s42_ce_tau0.2: not run (started in this session: missing result.json)" in (
        printed)
    assert "total: 5 runs: 1 done, 1 failed, 3 not run" in printed


# --- the preflight's matrix smoke, on the stand-in matrix ----------------------------------------------

# Made-up plans of the stages of the smoke, each holding the run that SMOKE_RUNS picks out and others it does not.
SMOKE_PRESETS = {
    "opt2_bert": {"bert_hatexplain_3c_lam100_s42_ce_tau0.2": (THREE_CLASS, None),
                  "bert_hatexplain_2c_lam100_s42_ce_tau0.2": (TWO_CLASS, None)},
    "opt2_bert_2x2": {"bert_hatexplain_3c_lam100_s42_ce": (THREE_CLASS, None),
                      "bert_hatexplain_3c_lam100_s42_tau0.2": (THREE_CLASS, None)},
    "ablation_bert": {"bert_hatexplain_3c_lam0_s42": (THREE_CLASS, None),
                      "bert_hatexplain_2c_lam0_s42": (TWO_CLASS, None)},
    "davidson_bert": {"bert_3c_lam0_s42_davidson": (DAVIDSON, "davidson")},
    "r2": {"bert_3c_lam0_s42": (THREE_CLASS, None), "bert_2c_lam0_s42": (TWO_CLASS, None),
           "bert_hatexplain_2c_lam100_s42": (TWO_CLASS, None)},
}
SMOKE_CONFIGS = {
    "bert_hatexplain_3c_lam100_s42_ce_tau0.2": {"num_classes": 3},
    "bert_hatexplain_2c_lam100_s42_ce_tau0.2": {"num_classes": 2},
    "bert_hatexplain_3c_lam100_s42_ce": {"num_classes": 3, "att_loss": "ce", "tau": 1.0},
    "bert_hatexplain_3c_lam100_s42_tau0.2": {"num_classes": 3, "att_loss": "auto", "tau": 0.2},
    "bert_hatexplain_3c_lam0_s42": {"num_classes": 3}, "bert_hatexplain_2c_lam0_s42": {"num_classes": 2},
    "bert_3c_lam0_s42_davidson": {"num_classes": 3, "dataset": "davidson"},
    "bert_3c_lam0_s42": {"variant": "bert", "num_classes": 3},
    "bert_2c_lam0_s42": {"variant": "bert", "num_classes": 2},
    "bert_hatexplain_2c_lam100_s42": {"variant": "bert_hatexplain", "num_classes": 2},
}
# what the smoke makes: the stand-in plan's run ids of a shortened run (limit 64, epochs 1)
SMOKE = [("opt2_bert", "bert_hatexplain_2c_lam100_s42_ce_tau0.2_lim64_ep1"),
         ("opt2_bert_2x2", "bert_hatexplain_3c_lam100_s42_tau0.2_lim64_ep1"),
         ("ablation_bert", "bert_hatexplain_3c_lam0_s42_lim64_ep1"),
         ("davidson_bert", "bert_3c_lam0_s42_davidson_lim64_ep1"),
         ("r2", "bert_2c_lam0_s42_lim64_ep1")]


def test_the_preflight_makes_its_smoke_runs_shortened_through_the_matrix_away_from_the_runs_and_drive(tmp_path,
                                                                                                    capsys):
    code = _fake_code(tmp_path, SMOKE_PRESETS, configs=SMOKE_CONFIGS)
    smoke = tmp_path / "work" / "smoke"
    (smoke / "matrix" / "bert_3c_lam0_s42_lim64_ep1").mkdir(parents=True)  # left by an earlier preflight
    (smoke / "matrix" / ".matrix.lock").write_text("pid 4242\n", encoding="utf8")
    assert c.smoke_runs(code) == SMOKE  # the run ids of the bundle's own plan, of the shortened runs
    assert c.smoke_matrix(code, tmp_path / "work" / "data", smoke) == [run_id for _, run_id in SMOKE]
    assert _calls(code) == [f"{stage} {run_id} --require-crosseval" for stage, run_id in SMOKE]
    assert sorted(path.name for path in (smoke / "matrix").iterdir()) == sorted(run_id for _, run_id in SMOKE)
    assert all(k._state(smoke / "matrix" / run_id) == "complete" for _, run_id in SMOKE)
    assert [path.name for path in (tmp_path / "work").iterdir()] == ["smoke"]  # never RUNS, never Drive
    assert f"the 5 smoke runs of the preflight are complete (in {smoke / 'matrix'})" in capsys.readouterr().out


def test_the_preflight_stops_naming_every_smoke_run_that_failed_once_all_are_made(tmp_path):
    outcomes = {SMOKE[0][1]: "crosseval fails", SMOKE[3][1]: "no crosseval", SMOKE[4][1]: "locked"}
    code = _fake_code(tmp_path, SMOKE_PRESETS, outcomes, configs=SMOKE_CONFIGS)
    smoke = tmp_path / "smoke"
    with pytest.raises(RuntimeError) as failed:
        c.smoke_matrix(code, tmp_path / "data", smoke)
    lines = str(failed.value).splitlines()
    assert lines[:3] == [
        f"3 of the 5 smoke runs of the preflight failed (in {smoke / 'matrix'}):",
        f"  opt2_bert {SMOKE[0][1]}: crosseval RuntimeError: made-up failure",
        f"  davidson_bert {SMOKE[3][1]}: incomplete after a matrix without failed steps: missing davidson_eval.json, "
        "test_predictions_davidson.jsonl"]
    assert lines[3].startswith(f"  r2 {SMOKE[4][1]}: run_matrix.py stopped with exit code 2: run_matrix: another run")
    assert len(lines) == 4 and len(_calls(code)) == 5  # every smoke run is made: one preflight names every failure


def test_a_smoke_run_is_the_one_run_of_its_stage_with_its_values(tmp_path, monkeypatch):
    code = _fake_code(tmp_path, SMOKE_PRESETS, configs=SMOKE_CONFIGS)
    monkeypatch.setattr(c, "SMOKE_RUNS", (("r2", {"num_classes": 2}),))  # plain BERT and BERT-HateXplain
    with pytest.raises(RuntimeError, match=r"the plan of r2 holds 2 runs with \{'num_classes': 2\}, not one"):
        c.smoke_runs(code)
    monkeypatch.setattr(c, "SMOKE_RUNS", (("davidson_bert", {"num_classes": 2}),))
    with pytest.raises(RuntimeError, match="the plan of davidson_bert holds 0 runs"):
        c.smoke_matrix(code, tmp_path / "data", tmp_path / "smoke")
    assert _calls(code) == []  # nothing is made before every smoke run is known


# --- a conditional stage: BERT-HateXplain's lambda block, on the stand-in matrix -----------------------

# The runs of a made-up lambda grid (opt2_bert_lambda), then the conditional block planned from them.
LAMBDA_STAGES = {
    "opt2_bert_lambda": {"bert_hatexplain_3c_lam1_s42": (THREE_CLASS, None),
                         "bert_hatexplain_3c_lam10_s42": (THREE_CLASS, None)},
    "opt2_bert_best": {"bert_hatexplain_3c_lam10_s42_ce_tau0.2": (THREE_CLASS, None),
                       "bert_hatexplain_2c_lam10_s42_ce_tau0.2": (TWO_CLASS, None)},
}
GRIDS = {"opt2_bert_best": list(LAMBDA_STAGES["opt2_bert_lambda"])}
RECORD = "lambda_selection_bert_hatexplain.json"


def _lambda_code(tmp_path, presets=LAMBDA_STAGES, outcomes=None):
    return _fake_code(tmp_path, presets, outcomes, grids=GRIDS, records={"opt2_bert_best": RECORD})


def test_a_conditional_stage_waits_for_its_lambda_grid_then_is_planned_when_its_turn_comes(tmp_path, capsys):
    code = _lambda_code(tmp_path, outcomes={"bert_hatexplain_3c_lam10_s42": "locked"})  # a run of the grid fails
    data, runs, drive = tmp_path / "work" / "data", tmp_path / "work" / "runs", tmp_path / "drive"
    stages = list(LAMBDA_STAGES)
    failures = c.run_stages(code, data, runs, drive, stages, [42])
    assert [failure["run_id"] for failure in failures] == ["bert_hatexplain_3c_lam10_s42"]  # waiting is no failure
    printed = capsys.readouterr().out
    assert ("2 runs planned in 1 stages for seeds 42: 0 done (whole on Drive), 2 to make; then opt2_bert_best, "
            "planned from its lambda grid when its turn comes") in printed
    assert "stage opt2_bert_best: waiting for its lambda grid (missing: bert_hatexplain_3c_lam10_s42)" in printed
    assert _calls(code) == ["opt2_bert_lambda bert_hatexplain_3c_lam1_s42",
                            "opt2_bert_lambda bert_hatexplain_3c_lam10_s42"]
    assert not (drive / "gpu_results_opt2_bert_best.zip").exists()
    assert c.summary(code, runs, drive, stages, [42])["opt2_bert_best"] == {
        "done": [], "failed": [], "not run": [], "waiting for": ["bert_hatexplain_3c_lam10_s42"]}
    assert "opt2_bert_best: waiting for its lambda grid (missing: bert_hatexplain_3c_lam10_s42)" in (
        capsys.readouterr().out.splitlines())

    _scenario(code, LAMBDA_STAGES, {}, grids=GRIDS, records={"opt2_bert_best": RECORD})  # what failed is fixed
    assert c.run_stages(code, data, runs, drive, stages, [42]) == []
    assert _calls(code)[2:] == ["opt2_bert_lambda bert_hatexplain_3c_lam10_s42",  # the grid is whole, then its block
                                "opt2_bert_best bert_hatexplain_3c_lam10_s42_ce_tau0.2",
                                "opt2_bert_best bert_hatexplain_2c_lam10_s42_ce_tau0.2"]
    printed = capsys.readouterr().out
    assert "2 runs planned in 1 stages for seeds 42: 1 done (whole on Drive), 1 to make; then opt2_bert_best" in printed
    assert "stage opt2_bert_best: 2 runs planned from its lambda grid: 0 done (whole on Drive), 2 to make" in printed
    assert re.search(r"\[3/3\] opt2_bert_best bert_hatexplain_2c_lam10_s42_ce_tau0.2: done in \d+m \d\ds; 0 runs left",
                     printed)
    assert c.summary(code, runs, drive, stages, [42]) == {
        stage: {"done": list(run_ids), "failed": [], "not run": []} for stage, run_ids in LAMBDA_STAGES.items()}


def test_the_record_of_the_choice_of_lambda_is_saved_beside_the_runs_of_its_stage(tmp_path):
    code = _lambda_code(tmp_path)
    runs, drive = tmp_path / "work" / "runs", tmp_path / "drive"
    assert c.run_stages(code, tmp_path / "work" / "data", runs, drive, list(LAMBDA_STAGES), [42]) == []
    zipped = _zip_content(drive / "gpu_results_opt2_bert_best.zip")
    assert zipped[RECORD] == (runs / RECORD).read_bytes()  # at the zip's root, outside any run folder
    assert json.loads(zipped[RECORD])["recorded_by"] == "bert_hatexplain_2c_lam10_s42_ce_tau0.2"  # the latest one
    assert set(zipped) == {RECORD, *(entry for run_id, (names, _) in LAMBDA_STAGES["opt2_bert_best"].items()
                                     for entry in _entries(run_id, names))}
    assert RECORD not in _zip_content(drive / "gpu_results_opt2_bert_lambda.zip")  # a stage that chooses nothing
    fresh = tmp_path / "next session" / "runs"
    assert c.restore(drive, fresh) == [  # zip by zip in name order, each zip's by run id
        "bert_hatexplain_2c_lam10_s42_ce_tau0.2", "bert_hatexplain_3c_lam10_s42_ce_tau0.2",
        "bert_hatexplain_3c_lam10_s42", "bert_hatexplain_3c_lam1_s42"]
    assert not (fresh / RECORD).exists()  # restore brings back runs only


def test_a_conditional_run_that_its_grid_holds_already_is_saved_to_its_stage_not_made_again(tmp_path, capsys):
    # with seed 42, the conditional block's 3-class run at lambda* is the grid's own run of that lambda
    presets = {"opt2_bert_lambda": LAMBDA_STAGES["opt2_bert_lambda"],
               "opt2_bert_best": {"bert_hatexplain_3c_lam10_s42": (THREE_CLASS, None),
                                  "bert_hatexplain_2c_lam10_s42": (TWO_CLASS, None)}}
    code = _lambda_code(tmp_path, presets)
    runs, drive = tmp_path / "work" / "runs", tmp_path / "drive"
    assert c.run_stages(code, tmp_path / "work" / "data", runs, drive, list(presets), [42]) == []
    assert _calls(code) == ["opt2_bert_lambda bert_hatexplain_3c_lam1_s42",
                            "opt2_bert_lambda bert_hatexplain_3c_lam10_s42",
                            "opt2_bert_best bert_hatexplain_2c_lam10_s42"]  # the grid's run is not made again
    printed = capsys.readouterr().out
    assert ("stage opt2_bert_best: 2 runs planned from its lambda grid: 0 done (whole on Drive), 1 to make, 1 to "
            "save") in printed
    assert f"opt2_bert_best bert_hatexplain_3c_lam10_s42: whole in {runs} but not on Drive: saving it" in printed
    assert {name.split("/")[0] for name in _zip_content(drive / "gpu_results_opt2_bert_best.zip")} == {
        RECORD, "bert_hatexplain_3c_lam10_s42", "bert_hatexplain_2c_lam10_s42"}
    checklist = c.summary(code, runs, drive, list(presets), [42])
    assert checklist["opt2_bert_best"]["done"] == list(presets["opt2_bert_best"])


def test_a_conditional_stage_without_runs_says_that_both_arms_keep_lambda_100(tmp_path, capsys):
    presets = {"opt2_bert_lambda": LAMBDA_STAGES["opt2_bert_lambda"], "opt2_bert_best": {}}
    code = _lambda_code(tmp_path, presets)
    runs, drive = tmp_path / "work" / "runs", tmp_path / "drive"
    assert c.run_stages(code, tmp_path / "work" / "data", runs, drive, list(presets), [42]) == []
    assert "stage opt2_bert_best: 0 runs: both arms keep lambda 100" in capsys.readouterr().out
    assert not (drive / "gpu_results_opt2_bert_best.zip").exists()
    assert c.summary(code, runs, drive, list(presets), [42])["opt2_bert_best"] == {
        "done": [], "failed": [], "not run": []}
    assert "opt2_bert_best: 0 runs: both arms keep lambda 100" in capsys.readouterr().out.splitlines()


# A plan of the conditional block that fails for another reason than its grid (worded as hxrepro.selection words it),
# with a stage after it: the conditional stage is not last here, so that the stages after it are seen to run.
REFUSAL = ("bert_hatexplain_3c_lam10_s42 holds another run than bert_hatexplain_3c_lam10_s42 (made-up difference of "
           "its config)")
REFUSED_STAGES = {**LAMBDA_STAGES, "davidson_bert": STAGE_RUNS["davidson_bert"]}
# Its failure, as run_stages records it (colab_gpu.UNPLANNED is the wording of its reason).
UNPLANNED_FAILURE = {"stage": "opt2_bert_best", "run_id": None,
                     "reason": f"could not be planned: ValueError: {REFUSAL}"}


def test_a_conditional_stage_whose_plan_fails_otherwise_fails_as_a_stage_and_the_pass_goes_on(tmp_path, capsys):
    code = _fake_code(tmp_path, REFUSED_STAGES, grids=GRIDS, records={"opt2_bert_best": RECORD},
                      refused={"opt2_bert_best": REFUSAL})
    data, runs, drive = tmp_path / "work" / "data", tmp_path / "work" / "runs", tmp_path / "drive"
    stages = list(REFUSED_STAGES)
    assert c.run_stages(code, data, runs, drive, stages, [42]) == [UNPLANNED_FAILURE]  # the pass ends: it never raises
    assert _failures(drive) == [UNPLANNED_FAILURE]  # as the failure of a run is, with no run id
    assert _calls(code) == ["opt2_bert_lambda bert_hatexplain_3c_lam1_s42",
                            "opt2_bert_lambda bert_hatexplain_3c_lam10_s42",
                            "davidson_bert bert_3c_lam0_s42_davidson"]  # the stage after it is made all the same
    assert not (drive / "gpu_results_opt2_bert_best.zip").exists()
    printed = capsys.readouterr().out
    assert f"stage opt2_bert_best: could not be planned: ValueError: {REFUSAL}" in printed.splitlines()
    banner = printed[printed.rindex("FAILED RUNS:"):].splitlines()
    assert banner[:2] == ["FAILED RUNS: the runs of opt2_bert_best", f"  opt2_bert_best: {UNPLANNED_FAILURE['reason']}"]
    assert set(banner[-1]) == {"="}
    # once what stopped its plan is fixed, the next pass plans the stage, makes its runs and drops its failure
    _scenario(code, REFUSED_STAGES, {}, grids=GRIDS, records={"opt2_bert_best": RECORD})
    assert c.run_stages(code, data, runs, drive, stages, [42]) == [] and _failures(drive) == []
    assert _calls(code)[3:] == ["opt2_bert_best bert_hatexplain_3c_lam10_s42_ce_tau0.2",
                                "opt2_bert_best bert_hatexplain_2c_lam10_s42_ce_tau0.2"]


@pytest.mark.parametrize("stage, error", [
    ("davidson_bert", k.CommandFailed("run_matrix.py --preset davidson_bert --dry-run", 1, ["made-up plan failure"])),
    ("opt2_bert_best", OSError("made-up error of the conditional plan")),  # neither GridNotReady nor CommandFailed
], ids=["a static stage", "a conditional stage"])
def test_a_plan_failure_that_no_stage_answers_for_propagates(tmp_path, monkeypatch, stage, error):
    """Only a conditional stage turns the failure of its own plan (``CommandFailed``) into a failure of the stage, and
    waits while its grid lacks runs (``GridNotReady``): a static stage's plan failure, and any other error of a
    conditional plan, raise out of run_stages and of the checklist."""
    def planned_runs(*args, **kwargs):
        raise error

    monkeypatch.setattr(k, "planned_runs", planned_runs)
    code, runs, drive = tmp_path / "code", tmp_path / "work" / "runs", tmp_path / "drive"
    with pytest.raises(type(error)) as raised:
        c.run_stages(code, tmp_path / "work" / "data", runs, drive, [stage], [42])
    assert raised.value is error
    with pytest.raises(type(error)) as raised:
        c.summary(code, runs, drive, [stage], [42])
    assert raised.value is error


def test_the_checklist_names_a_stage_that_could_not_be_planned_and_lists_every_other_stage(tmp_path, capsys):
    code = _fake_code(tmp_path, REFUSED_STAGES, grids=GRIDS, refused={"opt2_bert_best": REFUSAL})
    runs, drive = tmp_path / "work" / "runs", tmp_path / "drive"
    _stage_zip(drive / "gpu_results_opt2_bert_lambda.zip", {run_id: _files(run_id, THREE_CLASS)
                                                            for run_id in LAMBDA_STAGES["opt2_bert_lambda"]})
    # as the latest pass left it
    (drive / "gpu_failures.json").write_text(json.dumps([UNPLANNED_FAILURE]), encoding="utf8")
    assert c.summary(code, runs, drive, list(REFUSED_STAGES), [42]) == {
        "opt2_bert_lambda": {"done": list(LAMBDA_STAGES["opt2_bert_lambda"]), "failed": [], "not run": []},
        "opt2_bert_best": {"done": [], "failed": [], "not run": [], "could not be planned": [f"ValueError: {REFUSAL}"]},
        "davidson_bert": {"done": [], "failed": [], "not run": ["bert_3c_lam0_s42_davidson"]}}
    printed = capsys.readouterr().out.splitlines()
    assert printed[printed.index("opt2_bert_lambda: 2 runs: 2 done, 0 failed, 0 not run"):][:7] == [
        "opt2_bert_lambda: 2 runs: 2 done, 0 failed, 0 not run",
        "  bert_hatexplain_3c_lam1_s42: done",
        "  bert_hatexplain_3c_lam10_s42: done",
        f"opt2_bert_best: could not be planned: ValueError: {REFUSAL}",
        "davidson_bert: 1 runs: 0 done, 0 failed, 1 not run",
        "  bert_3c_lam0_s42_davidson: not run",
        "total: 3 runs: 2 done, 0 failed, 1 not run"]


def test_append_run_writes_extras_at_the_zip_root(tmp_path):
    drive, runs = tmp_path / "drive", tmp_path / "runs"
    first = _run_dir(runs, "bert_hatexplain_3c_lam10_s42_ce_tau0.2", THREE_CLASS)
    record = runs / RECORD
    record.write_bytes(b'{"choice": 1}\n')
    assert c.append_run(drive, "opt2_bert_best", first, extras=[record, runs / "absent.json"]) == [*THREE_CLASS, RECORD]
    record.write_bytes(b'{"choice": 2}\n')  # written again by the next run's matrix: it replaces the zip's
    second = _run_dir(runs, "bert_hatexplain_2c_lam10_s42_ce_tau0.2", TWO_CLASS)
    assert c.append_run(drive, "opt2_bert_best", second, extras=[record]) == [*TWO_CLASS, RECORD]
    record.unlink()  # e.g. a new session, before its first matrix: the zip keeps the record it holds
    assert c.append_run(drive, "opt2_bert_best", second, extras=[record]) == TWO_CLASS
    zipped = _zip_content(drive / "gpu_results_opt2_bert_best.zip")  # every entry once
    assert zipped[RECORD] == b'{"choice": 2}\n' and set(zipped) == {
        RECORD, *(f"{first.name}/{name}" for name in THREE_CLASS), *(f"{second.name}/{name}" for name in TWO_CLASS)}
    assert c.saved_runs(drive, "opt2_bert_best") == {first.name: "complete", second.name: "complete"}


# --- runs made by another commit of the code -----------------------------------------------------------

BUNDLE_COMMIT = "1234567" + "0" * 33


def test_restore_and_the_checklist_warn_about_runs_made_by_another_commit_and_block_nothing(tmp_path, capsys):
    run_ids = ("bert_3c_lam0_s42", "bert_3c_lam0_s43", "bert_3c_lam0_s44")
    code = _fake_code(tmp_path, {"r2": {run_id: (THREE_CLASS, None) for run_id in run_ids}})
    (code / "BUNDLE_INFO.json").write_text(json.dumps({"git_commit": BUNDLE_COMMIT, "dirty": False}), encoding="utf8")
    runs, drive = tmp_path / "runs", tmp_path / "drive"
    _stage_zip(drive / "gpu_results_r2.zip", {
        "bert_3c_lam0_s42": _files("bert_3c_lam0_s42", THREE_CLASS, commit=BUNDLE_COMMIT),
        "bert_3c_lam0_s43": _files("bert_3c_lam0_s43", THREE_CLASS, commit="89abcde" + "f" * 33),  # an older bundle
        "bert_3c_lam0_s44": _files("bert_3c_lam0_s44", THREE_CLASS)})  # no commit recorded
    warning = ("warning: runs made with other code than this bundle's (commit 1234567): bert_3c_lam0_s43 (commit "
               "89abcde), bert_3c_lam0_s44 (no commit recorded); they count as done all the same")
    assert c.restore(drive, runs, code) == list(run_ids)
    assert warning in capsys.readouterr().out.splitlines()
    assert c.summary(code, runs, drive, ["r2"], [42, 43, 44])["r2"]["done"] == list(run_ids)
    assert warning in capsys.readouterr().out.splitlines()
    assert c.restore(drive, tmp_path / "elsewhere") == list(run_ids)  # no bundle given: nothing to compare with
    assert "warning" not in capsys.readouterr().out


# --- a lock left by a matrix that died -----------------------------------------------------------------

def test_the_lock_is_the_one_the_matrix_holds():
    assert c.MATRIX_LOCK == matrix.LOCK_FILE


def _proc(root, processes):
    """A stand-in for Linux's /proc at ``root``: per pid, its state, its command name and its command line."""
    (root / "self").mkdir(parents=True)
    (root / "self" / "stat").write_text("7 (python3) R 1 7 7 0 -1\n", encoding="utf8")
    for pid, (state, name, cmdline) in processes.items():
        (root / str(pid)).mkdir()
        (root / str(pid) / "stat").write_text(f"{pid} ({name}) {state} 1 {pid} {pid} 0 -1\n", encoding="utf8")
        (root / str(pid) / "cmdline").write_bytes(b"".join(arg + b"\0" for arg in cmdline))
    return root


def test_proc_tells_whether_the_matrix_of_a_lock_still_runs(tmp_path, monkeypatch):
    matrix_command = [b"/usr/bin/python3", b"/content/work/hxrepro/scripts/run_matrix.py", b"--preset", b"r2"]
    monkeypatch.setattr(c, "PROC", _proc(tmp_path / "proc", {
        101: ("S", "python3", matrix_command),  # training
        102: ("R", "a (b) c", matrix_command),  # a command name with spaces and parentheses
        103: ("Z", "python3", matrix_command),  # killed, and not reaped yet: a zombie, whatever /proc shows of it
        104: ("S", "python3", [b"/usr/bin/python3", b"-m", b"ipykernel_launcher"]),  # its pid now another program's
    }))
    assert [c._matrix_alive(pid) for pid in (101, 102, 103, 104, 105, None)] == [True, True, False, False, False,
                                                                                False]
    monkeypatch.setattr(c, "PROC", tmp_path / "nowhere")  # no /proc file system (e.g. Windows): nothing tells
    assert c._matrix_alive(101) is None


def _lock(runs, text="pid 4242, started 2026-11-21 10:00:00\n"):
    runs.mkdir(parents=True, exist_ok=True)
    (runs / ".matrix.lock").write_text(text, encoding="utf8")
    return runs / ".matrix.lock"


@pytest.mark.parametrize("text, pid, left", [
    ("pid 4242, started 2026-11-21 10:00:00\n", 4242, "left by matrix pid 4242 that is no longer running"),
    ("", None, "which names no matrix pid")])  # a matrix killed before it wrote its pid
def test_a_lock_whose_matrix_no_longer_runs_is_removed(tmp_path, monkeypatch, capsys, text, pid, left):
    lock = _lock(tmp_path / "runs", text)
    asked = []
    monkeypatch.setattr(c, "_matrix_alive", lambda pid: asked.append(pid) or False)
    c._clear_dead_lock(tmp_path / "runs")
    assert not lock.exists() and asked == [pid]
    assert capsys.readouterr().out.splitlines() == [f"removed {lock}, {left}"]


def test_without_proc_a_lock_is_left_as_it_is(tmp_path, monkeypatch, capsys):
    """Without /proc nothing tells whether the matrix runs: never os.kill(pid, 0), Ctrl+C on Windows."""
    lock = _lock(tmp_path / "runs")
    monkeypatch.setattr(c, "PROC", tmp_path / "nowhere")
    c._clear_dead_lock(tmp_path / "runs")
    c._clear_dead_lock(tmp_path / "no runs yet")
    assert lock.read_text(encoding="utf8") == "pid 4242, started 2026-11-21 10:00:00\n"
    assert capsys.readouterr().out == ""


def test_a_matrix_killed_while_a_lock_is_waited_for_has_its_lock_removed(tmp_path, monkeypatch, capsys):
    lock = _lock(tmp_path / "runs")
    looks = iter([True, True, False])  # alive twice, then killed: its lock stays behind
    monkeypatch.setattr(c, "_matrix_alive", lambda pid: next(looks))
    monkeypatch.setattr(c, "LOCK_POLL", 0)
    c._clear_dead_lock(tmp_path / "runs")
    printed = capsys.readouterr().out.splitlines()
    assert not lock.exists() and len(printed) == 2
    assert printed == [f"{lock} is held by matrix pid 4242, which still runs (left by an earlier kernel of this "
                       "session): waiting for it to end, after its one run, looking every 0 s",
                       f"removed {lock}, left by matrix pid 4242 that is no longer running"]


def test_a_lock_left_by_a_matrix_killed_hard_stops_no_later_run(tmp_path, monkeypatch, capsys):
    """The out-of-memory killer, or a kernel restarted while a matrix trains: no finally removes its lock."""
    code = _fake_code(tmp_path, {"r2": STAGE_RUNS["r2"]}, {"bert_3c_lam0_s42": "killed"})
    runs, drive = tmp_path / "runs", tmp_path / "drive"
    asked = []
    monkeypatch.setattr(c, "_matrix_alive", lambda pid: asked.append(pid) or False)  # as /proc tells it on Colab
    failures = c.run_stages(code, tmp_path / "data", runs, drive, ["r2"], [42])
    assert failures == [{"stage": "r2", "run_id": "bert_3c_lam0_s42",
                         "reason": "run_matrix.py stopped with exit code 137: epoch 1 of 3"}]
    assert _calls(code) == ["r2 bert_3c_lam0_s42", "r2 bert_2c_lam0_s42"]  # the next run is made all the same
    assert c.saved_runs(drive, "r2")["bert_2c_lam0_s42"] == "complete" and not (runs / ".matrix.lock").exists()
    assert len(asked) == 1 and isinstance(asked[0], int)  # the pid that the killed matrix wrote into its lock
    assert (f"removed {runs / '.matrix.lock'}, left by matrix pid {asked[0]} that is no longer running"
            in capsys.readouterr().out.splitlines())
    _scenario(code, {"r2": STAGE_RUNS["r2"]}, {})
    assert c.run_stages(code, tmp_path / "data", runs, drive, ["r2"], [42]) == []  # the next pass makes it
    assert _calls(code)[2:] == ["r2 bert_3c_lam0_s42"]


def test_a_run_waits_for_the_lock_of_a_matrix_that_still_runs(tmp_path, monkeypatch, capsys):
    """A matrix left running by an earlier kernel of the session (an orphan) ends after its one --only run."""
    code = _fake_code(tmp_path, {"r2": {"bert_3c_lam0_s42": (THREE_CLASS, None)}})
    runs = tmp_path / "runs"
    lock = _lock(runs)
    looks = []

    def alive(pid):  # it ends during the second look, and its lock goes with it
        looks.append(pid)
        if len(looks) == 2:
            lock.unlink()
        return True

    monkeypatch.setattr(c, "_matrix_alive", alive)
    monkeypatch.setattr(c, "LOCK_POLL", 0)
    assert c.run_stages(code, tmp_path / "data", runs, tmp_path / "drive", ["r2"], [42]) == []
    assert looks == [4242, 4242] and _calls(code) == ["r2 bert_3c_lam0_s42"]
    printed = capsys.readouterr().out.splitlines()
    waited = [line for line in printed if line.startswith(str(lock))]
    assert len(waited) == 2 and waited[0].startswith(f"{lock} is held by matrix pid 4242, which still runs")
    assert re.fullmatch(re.escape(f"{lock} is gone after ") + r"\d+m \d\ds: its matrix ended", waited[1])
    assert all(line in (runs / "bert_3c_lam0_s42" / LOG).read_text(encoding="utf8") for line in waited)


# --- the log of each run -------------------------------------------------------------------------------

def test_each_run_made_keeps_what_the_kernel_printed_in_its_log_saved_with_it(tmp_path, capsys):
    code = _fake_code(tmp_path, {"r2": STAGE_RUNS["r2"]}, {"bert_2c_lam0_s42": "crosseval fails"})
    runs, drive = tmp_path / "runs", tmp_path / "drive"
    c.run_stages(code, tmp_path / "data", runs, drive, ["r2"], [42])
    printed = capsys.readouterr().out
    raw = (runs / "bert_3c_lam0_s42" / LOG).read_bytes()
    assert b"\r" not in raw and _zip_content(drive / "gpu_results_r2.zip")[f"bert_3c_lam0_s42/{LOG}"] == raw
    lines = raw.decode("utf8").splitlines()
    assert lines[0] == f"{'=' * 30} [1/2] r2 bert_3c_lam0_s42" and lines[1].startswith("$ ")  # the matrix command
    assert "1 runs, 0 failed steps" in lines and "\n".join(lines[:-1]) in printed  # as the cell showed it
    assert re.fullmatch(r"colab: bert_3c_lam0_s42 took \d+\.\d s \(train and post-processing\)", lines[-1])
    assert lines[-1] not in printed  # the log's own last line
    failed = (runs / "bert_2c_lam0_s42" / LOG).read_text(encoding="utf8")
    assert "  bert_2c_lam0_s42  crosseval  RuntimeError: made-up failure\n" in failed  # what failed, where it failed
    # made again in a later pass: its log gains a block, once more ending with the time it took
    _scenario(code, {"r2": STAGE_RUNS["r2"]}, {})
    assert c.run_stages(code, tmp_path / "data", runs, drive, ["r2"], [42]) == []
    log = (runs / "bert_2c_lam0_s42" / LOG).read_text(encoding="utf8")
    assert log.startswith(failed) and log.count("colab: bert_2c_lam0_s42 took ") == 2
    assert log.endswith(" s (train and post-processing)\n")
    assert c.saved_runs(drive, "r2") == {"bert_2c_lam0_s42": "complete", "bert_3c_lam0_s42": "complete"}


def test_the_log_is_packed_never_required_and_removed_when_the_run_is_trained_again(tmp_path):
    assert c.RUN_LOG == LOG and LOG in k.RUN_FILES and LOG in train.DERIVED_FILES
    assert all(LOG not in files for files in k.POST_PROCESSING.values())  # runs made before it stay whole
    run = _run_dir(tmp_path, "bert_3c_lam0_s42", [*THREE_CLASS, LOG])
    train.remove_run_results(run)  # as training does before it writes a new model's files: the old log is stale
    assert not (run / LOG).exists()


# --- one session per Drive folder ----------------------------------------------------------------------

def test_a_pass_claims_its_drive_folder_for_its_session(tmp_path):
    code = _fake_code(tmp_path, {"r2": {"bert_3c_lam0_s42": (THREE_CLASS, None)}})
    drive = tmp_path / "drive"
    claims = []
    for _ in range(2):
        c.run_stages(code, tmp_path / "data", tmp_path / "runs", drive, ["r2"], [42])
        claims.append(json.loads((drive / ".session.json").read_text(encoding="utf8")))
    for claim in claims:
        assert list(claim) == ["session", "host", "started"] and re.fullmatch("[0-9a-f]{32}", claim["session"])
        assert claim["host"] == socket.gethostname()
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", claim["started"])  # UTC
    assert claims[0]["session"] != claims[1]["session"]  # a token of its own per pass


def test_a_second_session_on_the_same_drive_folder_stops_the_first_before_its_next_save(tmp_path, monkeypatch,
                                                                                        capsys):
    code = _fake_code(tmp_path, {"r2": STAGE_RUNS["r2"]})
    drive = tmp_path / "drive"
    first, second = tmp_path / "first", tmp_path / "second"  # two Colab VMs: a disk each, one Drive folder
    make, meanwhile = c._make, {}

    def another_session_starts(code_dir, data_dir, runs_dir, stage, run_id, seeds, **options):
        if runs_dir == first / "runs" and not meanwhile:  # while the first session makes its first run,
            assert c.run_stages(code, second / "data", second / "runs", drive, ["r2"], [42]) == []  # the second's pass
            meanwhile.update(_tree(drive))
        return make(code_dir, data_dir, runs_dir, stage, run_id, seeds, **options)

    monkeypatch.setattr(c, "_make", another_session_starts)
    with pytest.raises(c.OtherSession) as stopped:
        c.run_stages(code, first / "data", first / "runs", drive, ["r2"], [42])
    assert _calls(code) == ["r2 bert_3c_lam0_s42", "r2 bert_2c_lam0_s42", "r2 bert_3c_lam0_s42"]  # never its 2nd run
    assert _tree(drive) == meanwhile  # the first session wrote nothing more: the second's results stay as they are
    claim = json.loads(meanwhile[".session.json"])
    assert stopped.value.marker == claim and c._dir_state(first / "runs" / "bert_3c_lam0_s42") == "complete"
    stop = (f"another Colab session (host {claim['host']}, started {claim['started']}) now works on this Drive folder "
            f"({drive}), so this one stops to keep the two from overwriting each other's results")
    assert str(stopped.value) == stop
    banner = capsys.readouterr().out.split(f"STOPPED: {stop}\n")[1].splitlines()
    assert banner[0] == f"Whole in {first / 'runs'} and not saved by this session: bert_3c_lam0_s42"
    assert set(banner[1]) == {"="}


def test_a_session_stops_before_its_next_run_once_another_has_claimed_the_drive_folder(tmp_path, monkeypatch):
    code = _fake_code(tmp_path, {"r2": STAGE_RUNS["r2"]})
    drive = tmp_path / "drive"
    save, claims = c.append_run, []

    def save_then_another_session_starts(*args, **options):
        saved = save(*args, **options)
        if not claims:
            claims.append(c._claim(drive))  # the pass of another session starts on this Drive folder
        return saved

    monkeypatch.setattr(c, "append_run", save_then_another_session_starts)
    with pytest.raises(c.OtherSession):
        c.run_stages(code, tmp_path / "data", tmp_path / "runs", drive, ["r2"], [42])
    assert _calls(code) == ["r2 bert_3c_lam0_s42"]  # its second run is never made
    assert json.loads((drive / ".session.json").read_text(encoding="utf8")) == claims[0]


def test_a_stopped_session_never_records_its_failures_over_those_of_the_session_that_claimed_the_folder(tmp_path,
                                                                                                         monkeypatch):
    """The second session's pass runs while the first saves a run that failed: the first stops before it records
    that failure, so the second's gpu_failures.json stays as the second wrote it."""
    first = _fake_code(tmp_path / "first", {"r2": STAGE_RUNS["r2"]}, {"bert_3c_lam0_s42": "crosseval fails"})
    second = _fake_code(tmp_path / "second", {"r2": STAGE_RUNS["r2"]})  # two VMs: a bundle and a disk each
    drive = tmp_path / "drive"
    save, meanwhile = c.append_run, {}

    def another_session_works_meanwhile(drive_dir, stage, run_dir, extras=()):
        saved = save(drive_dir, stage, run_dir, extras=extras)
        if Path(run_dir).parent == tmp_path / "first" / "runs" and not meanwhile:  # after the first one's first save
            assert c.run_stages(second, tmp_path / "second" / "data", tmp_path / "second" / "runs", drive, ["r2"],
                                [42]) == []
            meanwhile.update(_tree(drive))
        return saved

    monkeypatch.setattr(c, "append_run", another_session_works_meanwhile)
    with pytest.raises(c.OtherSession):
        c.run_stages(first, tmp_path / "first" / "data", tmp_path / "first" / "runs", drive, ["r2"], [42])
    assert _calls(first) == ["r2 bert_3c_lam0_s42"] and _failures(drive) == []  # the second's: none failed
    assert _tree(drive) == meanwhile  # the first wrote nothing once the second had claimed the folder


# --- the last cell: Drive synced -----------------------------------------------------------------------

def test_sync_drive_flushes_drive_and_unmounts_it_within_30_minutes(monkeypatch, capsys):
    flushed = []
    _colab(monkeypatch, flush_and_unmount=lambda **options: flushed.append(options))
    c.sync_drive()
    assert flushed == [{"timeout_ms": 30 * 60 * 1000}]  # never the default of a day, which keeps a paid VM busy
    assert capsys.readouterr().out == (
        "Drive synced and unmounted: download the gpu_results_<stage>.zip files from drive.google.com now; to run any "
        "cell again, use Run all (cell 1 mounts Drive)\n")


def test_sync_drive_takes_a_google_colab_without_the_timeout(monkeypatch, capsys):
    flushed = []

    def flush_and_unmount():
        flushed.append("flushed")

    _colab(monkeypatch, flush_and_unmount=flush_and_unmount)
    c.sync_drive()
    assert flushed == ["flushed"] and capsys.readouterr().out.startswith("Drive synced and unmounted")


def test_the_helpers_import_google_colab_only_where_they_need_it():
    top = set()  # the modules that colab_gpu imports when it is imported
    for node in ast.parse((REPO / "scripts" / "colab_gpu.py").read_text(encoding="utf8")).body:
        if isinstance(node, ast.Import):
            top |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            top.add(node.module.split(".")[0])
    assert "google" not in top and top <= {*sys.stdlib_module_names, "__future__", "kaggle_r2"}
