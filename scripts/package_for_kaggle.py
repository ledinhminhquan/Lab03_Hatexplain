"""Build ``dist/hxrepro_kaggle.zip``, the code bundle of the GPU notebooks: attached to the Kaggle R2 notebook as a
Dataset, or put on Google Drive for the Colab notebook of phase 2 (``notebooks/colab_gpu.ipynb``).

The bundle holds:

- the files git tracks in ``src/``, ``configs/``, ``scripts/`` and ``third_party/HateXplain/`` (without ``Data/``),
  and ``pyproject.toml``, ``requirements-kaggle.txt`` and ``README.md``;
- the unit tests the notebooks run before the GPU runs (``TEST_FILES``), with the tracked files they read
  (``TEST_DIRS``: the oracles of ``tests/_original/`` and the committed R0 and R1 results, their JSON files only:
  configs and scores);
- the aligned BERT cache of HateXplain with its report (``data/cache/``), which the notebooks install instead of
  rebuilding it, and Davidson's BERT cache with its report beside it and its split (``data/davidson/divisions.json``),
  as under the data directory. The build stops unless every record of either cache holds token ids, masks, labels,
  split, post id and the integer rationale count ``n_rationales`` only (no text) and its content matches the report's
  ``cache_sha256``, unless ``divisions.json`` is the one Davidson's report names (``divisions_sha256``) and lists post
  ids of the cache's tweets of each split only, and unless Davidson's split and BERT cache are the registered ones
  (``hxrepro.data.davidson.DIVISIONS_SHA256`` and ``CACHE_SHA256``), on which every GPU run is scored, once;
- ``BUNDLE_INFO.json``: the git commit, ``dirty`` (whether tracked files differed from it), the build time and the
  ``cache_sha256`` of HateXplain's word and BERT caches.

Untracked files never ship, and a tree whose tracked files differ from its commit is refused unless
``--allow-dirty``. Never ``runs/``, ``.venv/`` or other data. The archive is deterministic: the same files and build
time give the same bytes.

The bundle names its commit, so it is built from a git checkout, with the git program. The submitted ``code/`` is a
``git archive``, without ``.git``: there the script stops with one line that says how to make one (ruling RL-4): clone
the history that ``code/history.bundle`` holds, when the archive has it, or else ``git init``, ``git add -A`` and one
commit in ``code/``. Where git is not on PATH, the line says to install it.

Usage: ``python scripts/package_for_kaggle.py [--out dist/hxrepro_kaggle.zip] [--allow-dirty]``.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from hxrepro import paths
from hxrepro.data import davidson
from hxrepro.provenance import BUNDLE_INFO_FILE, git_state

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "dist" / "hxrepro_kaggle.zip"
TOP_DIRS = ("src", "configs", "scripts", "third_party/HateXplain")
TOP_FILES = ("pyproject.toml", "requirements-kaggle.txt", "README.md")
# The unit tests of the notebooks' preflight, run under Kaggle's or Colab's library versions: models, losses,
# batching, ground truth, explanations and ERASER; then those of phase 2 (Tasks 3, 6 and 7): training with att_loss
# and tau, the cross-dataset evaluation, the presets and the matrix, the lambda selection and the notebook helpers;
# and the community bias that every 2-class run scores (scipy and scikit-learn). Their data tests that read the word
# cache skip there (only the BERT caches are installed).
TEST_FILES = ("tests/conftest.py", "tests/_data_requirements.py", "tests/test_models.py", "tests/test_losses.py",
              "tests/test_batching.py", "tests/test_gt_attention.py", "tests/test_explain_eraser.py",
              "tests/test_train.py", "tests/test_crossdata.py", "tests/test_cli_matrix_report.py",
              "tests/test_selection.py", "tests/test_kaggle_r2.py", "tests/test_bias.py")
# What these tests read: the oracles, and the committed R0 and R1 results (test_cli_matrix_report.py checks that the
# run ids and configs of these runs still read as planned runs), of which only the JSON files ship (RESULTS_SUFFIX):
# never an archive committed beside them.
TEST_DIRS = ("tests/_original", "results/r0", "results/r1")
RESULTS_SUFFIX = ".json"
SKIP_DIRS = {"__pycache__", ".pytest_cache", "Data"}  # "Data": the original repo's dataset folder (never shipped)
SKIP_SUFFIXES = (".pyc", ".pt", ".bin", ".safetensors", ".zip", ".part")
FIXED_TIME = (2020, 1, 1, 0, 0, 0)

CACHE_MODE = "bert"  # the GPU runs train BERT only
SHIPPED_DATA_DIR = "data"  # the bundle's copy of the data files it ships, laid out as under the data directory
SHIPPED_CACHE_DIR = f"{SHIPPED_DATA_DIR}/cache"
# Davidson et al. (2017), as `hx data --davidson` writes it: the cache files are named davidson_<mode> (HateXplain's:
# aligned_<mode>), and its split lives in the data directory, beside the cache folder.
DAVIDSON = "davidson"
DAVIDSON_DIVISIONS = "davidson/divisions.json"  # relative to the data directory
DAVIDSON_SPLITS = ("train", "val", "test")
# What a record of the aligned cache holds (hxrepro.data.align.AlignedPost); none of it is text.
CACHE_FIELDS = {"post_id", "split", "label3", "label2", "tokens", "masks", "n_rationales"}
CACHE_LABELS = {"label3": {"hatespeech", "normal", "offensive"}, "label2": {"non-toxic", "toxic"}}
CACHE_SPLITS = {"train", "val", "test", ""}


#: The git bundle of the repository's history that the submitted ``code/`` holds when the archive was built with it
#: (``scripts/package_submission.py --with-bundle``).
HISTORY_BUNDLE = "history.bundle"


class DirtyTreeError(RuntimeError):
    """Tracked files differ from the commit the bundle would name."""


class NotACheckoutError(RuntimeError):
    """The folder is not the top of a git checkout, or git is not on PATH, so the bundle could not name its commit."""


def not_a_checkout(repo: Path) -> str:
    """Why the bundle of ``repo`` cannot be built, git being not on PATH or ``repo`` no git checkout (``git_state``
    gives None for either), and what to do (ruling RL-4): install git when the program is missing; else clone the
    history that ``repo/history.bundle`` holds (in a submitted ``code/`` built ``--with-bundle``), or else make the
    folder a checkout of its own, with one commit."""
    if shutil.which("git") is None:
        return ("the bundle names the commit it is built from, which needs the git program, and git is not on PATH: "
                "install git, then run this again")
    reason = f"{repo} is not the top of a git checkout, and the bundle names the commit it is built from"
    bundle = Path(repo) / HISTORY_BUNDLE
    if bundle.is_file():
        return f'{reason}: clone the history it holds (git clone "{bundle}" <new folder>), then run this from the clone'
    return f'{reason}: make it one (in it: git init, git add -A, git commit -m "submitted code"), then run this again'


def _skipped(rel: Path) -> bool:
    parts = rel.parts
    return (
        any(p in SKIP_DIRS or p.endswith(".egg-info") for p in parts[:-1])
        or rel.name.endswith(SKIP_SUFFIXES)
        or (parts[0] == "results" and rel.suffix != RESULTS_SUFFIX)
    )


def collect(repo: Path = REPO) -> list[Path]:
    """Repo-relative paths of the tracked files to ship, sorted (a tracked file deleted from the tree is left out).

    Raises ``FileNotFoundError`` if a required file or folder holds no tracked file.
    """
    listed = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", "--", *TOP_FILES, *TEST_FILES, *TOP_DIRS,
                             *TEST_DIRS], capture_output=True, text=True, check=True).stdout
    found = {Path(name) for name in listed.split("\0") if name and (repo / name).is_file()}
    for required in (*TOP_FILES, *TEST_FILES):
        if Path(required) not in found:
            raise FileNotFoundError(f"{required} is not a tracked file of {repo}")
    for top in (*TOP_DIRS, *TEST_DIRS):
        if not any(Path(top) in path.parents for path in found):
            raise FileNotFoundError(f"{top}/ holds no tracked file in {repo}")
    return sorted(path for path in found if not _skipped(path))


def _build_hint(dataset: str, cache_dir: Path) -> str:
    """How to build the missing files of ``dataset``'s cache in the data directory of ``cache_dir``: for Davidson the
    safe rebuild, which keeps the HateXplain caches there (``davidson.build_command``)."""
    return f"run `{davidson.build_command(cache_dir)}`" if dataset == DAVIDSON else "run `hx data`"


def check_cache(cache_dir: Path, mode: str = CACHE_MODE, dataset: str = "hatexplain") -> tuple[bytes, bytes]:
    """``(cache, report)`` bytes of the ``mode`` cache of ``dataset`` in ``cache_dir`` (HateXplain's
    ``aligned_{mode}``, or Davidson's ``davidson_{mode}``), after checking that the content's SHA-256 is the report's
    ``cache_sha256`` and that every record holds ids, masks, labels, split, post id and rationale count only.

    Raises ``FileNotFoundError`` naming the command that builds the cache when it or its report is missing, and
    ``ValueError`` naming the record (line number and post id) and the problem, never the record's content.
    """
    stem = f"{DAVIDSON if dataset == DAVIDSON else 'aligned'}_{mode}"
    path = Path(cache_dir) / f"{stem}.jsonl.gz"
    for needed in (path, path.with_name(f"{stem}.report.json")):
        if not needed.is_file():
            raise FileNotFoundError(f"{needed} not found: {_build_hint(dataset, Path(cache_dir))}")
    cache, report = path.read_bytes(), path.with_name(f"{stem}.report.json").read_bytes()
    content = gzip.decompress(cache)
    expected = json.loads(report)["cache_sha256"]
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"{path}: the content's SHA-256 is not the cache_sha256 of its report ({expected})")
    for number, line in enumerate(content.decode("utf8").splitlines(), 1):
        record = json.loads(line)
        problem = _record_problem(record)
        if problem:
            post_id = record.get("post_id") if isinstance(record.get("post_id"), str) else None
            raise ValueError(f"{path}: record {number} (post id {post_id!r}) {problem}")
    return cache, report


def _record_problem(record: dict) -> str | None:
    """What makes ``record`` more than ids, masks and labels, or None."""
    if set(record) != CACHE_FIELDS:
        return f"holds fields {sorted(set(record) ^ CACHE_FIELDS)} beyond or instead of {sorted(CACHE_FIELDS)}"
    if not isinstance(record["post_id"], str) or record["split"] not in CACHE_SPLITS:
        return "has a post id or split of another kind"
    for field, labels in CACHE_LABELS.items():
        if record[field] not in labels:
            return f"has a {field} outside {sorted(labels)}"
    tokens = record["tokens"]
    if not isinstance(tokens, list) or not all(type(t) is int for t in tokens):
        return "holds tokens that are not token ids"
    masks = record["masks"]
    if not (isinstance(masks, list) and all(isinstance(m, list) and len(m) == len(tokens)
                                            and all(type(v) is int and v in (0, 1) for v in m) for m in masks)):
        return "holds masks that are not 0/1 vectors of the token count"
    if type(record["n_rationales"]) is not int:
        return "has a rationale count that is not an integer"
    return None


def check_divisions(path: Path, cache: bytes, report: bytes, *, cache_dir: Path | None = None) -> bytes:
    """The bytes of Davidson's ``divisions.json`` at ``path``, after checking that their SHA-256 is the
    ``divisions_sha256`` of the cache's ``report`` and that the file lists, per split of ``DAVIDSON_SPLITS``, post ids
    of the tweets of that split in ``cache`` (``check_cache``'s bytes), and nothing else.

    Raises ``FileNotFoundError`` when it is missing, naming the command that builds it in ``cache_dir``, the cache
    folder of its data directory (default: the ``cache`` folder beside ``path``'s ``davidson`` folder, as
    ``DAVIDSON_DIVISIONS`` lays them out); ``ValueError`` naming the split and the position of an entry, never its
    content.
    """
    path = Path(path)
    if not path.is_file():  # the data directory holds it as DAVIDSON_DIVISIONS, and the caches in its cache/ folder
        cache_dir = Path(cache_dir) if cache_dir is not None else path.parent.parent / "cache"
        raise FileNotFoundError(f"{path} not found: {_build_hint(DAVIDSON, cache_dir)}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != json.loads(report).get("divisions_sha256"):
        raise ValueError(f"{path}: its SHA-256 is not the divisions_sha256 of the report of the Davidson cache")
    divisions = json.loads(raw)
    if not isinstance(divisions, dict) or set(divisions) != set(DAVIDSON_SPLITS):
        raise ValueError(f"{path} holds other splits than {list(DAVIDSON_SPLITS)}")
    split_of = {record["post_id"]: record["split"] for record in map(json.loads, gzip.decompress(cache).splitlines())}
    for split in DAVIDSON_SPLITS:
        if not isinstance(divisions[split], list):
            raise ValueError(f"{path}: its {split} split is not a list of post ids")
        for position, post_id in enumerate(divisions[split]):
            if not isinstance(post_id, str) or split_of.get(post_id) != split:
                raise ValueError(f"{path}: entry {position} of its {split} split is not a post id of the cache's "
                                 f"{split} split")
    return raw


def check_registered_davidson(report: bytes, divisions: bytes, *, cache_dir: Path | None = None) -> None:
    """Check that Davidson's split and BERT cache are the registered ones, on which every GPU run is scored, once:
    the ``divisions_sha256`` and ``cache_sha256`` of the cache's ``report`` and the SHA-256 of ``divisions.json``
    (``divisions``) are ``davidson.DIVISIONS_SHA256`` and ``davidson.CACHE_SHA256`` of the BERT cache.

    Raises ``ValueError`` naming every value that differs, and the safe rebuild in ``cache_dir`` (the cache folder
    they were read from; default ``paths.cache_dir()``), which replaces them by the registered ones
    (``davidson.build_command``).
    """
    reported = json.loads(report)
    wrong = [f"{what} is {got}, not the registered {want}" for what, got, want in (
        ("the divisions_sha256 of Davidson's BERT report", reported.get("divisions_sha256"), davidson.DIVISIONS_SHA256),
        ("the cache_sha256 of Davidson's BERT report", reported.get("cache_sha256"), davidson.CACHE_SHA256[CACHE_MODE]),
        ("the SHA-256 of divisions.json", hashlib.sha256(divisions).hexdigest(), davidson.DIVISIONS_SHA256),
    ) if got != want]
    if wrong:
        raise ValueError(f"Davidson's split or BERT cache is not the registered one: {'; '.join(wrong)}. Rebuild them "
                         f"from the pinned CSV with `{davidson.build_command(cache_dir)}`; a deliberate change of the "
                         "normalisation or of the split updates davidson.DIVISIONS_SHA256 and CACHE_SHA256 in the same "
                         "commit")


def build_zip(out: Path = DEFAULT_OUT, repo: Path = REPO, *, cache_dir: Path | None = None,
              allow_dirty: bool = False, built_at: str | None = None) -> Path:
    """Write the bundle of ``repo`` to ``out`` (via a temporary file, then rename) and return ``out``.

    ``cache_dir`` is the cache folder of a data directory (default ``paths.cache_dir()``): it holds the caches of
    HateXplain and Davidson, and its parent, the data directory, Davidson's ``divisions.json``. ``built_at`` is the
    build time written into ``BUNDLE_INFO.json`` (default: now, UTC). Raises ``DirtyTreeError`` when tracked files
    differ from the commit, unless ``allow_dirty``; ``NotACheckoutError`` (a ``RuntimeError``) when ``repo`` is not a
    git checkout or git is not on PATH, saying what to do: make a checkout, or install git (``not_a_checkout``);
    ``FileNotFoundError`` or ``ValueError`` from ``check_cache``, ``check_divisions`` and ``check_registered_davidson``.
    """
    state = git_state(repo)
    if state is None:
        raise NotACheckoutError(not_a_checkout(repo))
    commit, dirty = state
    if dirty and not allow_dirty:
        raise DirtyTreeError(f"tracked files of {repo} differ from commit {commit}: commit them, or pass --allow-dirty "
                             "to build from them as they are (BUNDLE_INFO.json then says dirty)")
    cache_dir = Path(cache_dir) if cache_dir is not None else paths.cache_dir()
    cache, report = check_cache(cache_dir, CACHE_MODE)
    # Davidson's: a missing file, or files other than the registered ones, name the safe rebuild in cache_dir
    davidson_cache, davidson_report = check_cache(cache_dir, CACHE_MODE, DAVIDSON)
    divisions = check_divisions(cache_dir.parent / DAVIDSON_DIVISIONS, davidson_cache, davidson_report,
                                cache_dir=cache_dir)
    check_registered_davidson(davidson_report, divisions, cache_dir=cache_dir)
    info = {
        "git_commit": commit,
        "dirty": dirty,
        "built_at": built_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cache_sha256": {mode: json.loads((cache_dir / f"aligned_{mode}.report.json").read_text(encoding="utf8"))
                         ["cache_sha256"] for mode in ("word", "bert")},
    }
    entries = {rel.as_posix(): (repo / rel).read_bytes() for rel in collect(repo)}
    entries[f"{SHIPPED_CACHE_DIR}/aligned_{CACHE_MODE}.jsonl.gz"] = cache
    entries[f"{SHIPPED_CACHE_DIR}/aligned_{CACHE_MODE}.report.json"] = report
    entries[f"{SHIPPED_CACHE_DIR}/{DAVIDSON}_{CACHE_MODE}.jsonl.gz"] = davidson_cache
    entries[f"{SHIPPED_CACHE_DIR}/{DAVIDSON}_{CACHE_MODE}.report.json"] = davidson_report
    entries[f"{SHIPPED_DATA_DIR}/{DAVIDSON_DIVISIONS}"] = divisions
    entries[BUNDLE_INFO_FILE] = (json.dumps(info, indent=2) + "\n").encode("utf8")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(entries):
            entry = zipfile.ZipInfo(name, FIXED_TIME)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            zf.writestr(entry, entries[name])
    tmp.replace(out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="zip to write (default: dist/hxrepro_kaggle.zip)")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="build although tracked files differ from the commit (BUNDLE_INFO.json says dirty)")
    args = parser.parse_args(argv)
    try:
        out = build_zip(Path(args.out), REPO, allow_dirty=args.allow_dirty)
    except (DirtyTreeError, NotACheckoutError) as err:
        print(f"package_for_kaggle: error: {err}", file=sys.stderr)
        return 1
    with zipfile.ZipFile(out) as zf:
        info = json.loads(zf.read(BUNDLE_INFO_FILE))
        davidson = json.loads(zf.read(f"{SHIPPED_CACHE_DIR}/{DAVIDSON}_{CACHE_MODE}.report.json"))["cache_sha256"]
        print(f"{out}: {len(zf.namelist())} files, {out.stat().st_size} bytes; commit {info['git_commit']}"
              f"{' (dirty)' if info['dirty'] else ''}; bert cache_sha256 {info['cache_sha256']['bert']}, "
              f"davidson bert cache_sha256 {davidson}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
