"""Filesystem locations used across the project, and atomic file writes.

The data directory is read from the ``HX_DATA_DIR`` environment variable on
every call (default: ``<repo>/data``), so tests can redirect it.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Callable

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """Root of downloaded data (datasets, GloVe, HF cache, caches)."""
    env = os.environ.get("HX_DATA_DIR")
    return Path(env) if env else REPO_ROOT / "data"


def cache_dir() -> Path:
    """Preprocessing cache directory, ``data_dir()/cache``."""
    return data_dir() / "cache"


def runs_dir() -> Path:
    """Per-run artifacts (git-ignored), ``<repo>/runs``."""
    return REPO_ROOT / "runs"


def smoke_runs_dir() -> Path:
    """Default home of shortened runs (``limit`` set or ``epochs`` other than 5), ``runs_dir()/smoke``."""
    return runs_dir() / "smoke"


def results_dir() -> Path:
    """Small committed result files (JSON/CSV/MD), ``<repo>/results``."""
    return REPO_ROOT / "results"


def third_party_dir() -> Path:
    """Vendored, unmodified original HateXplain code."""
    return REPO_ROOT / "third_party" / "HateXplain"


def ensure_hf_home() -> None:
    """Default ``HF_HOME`` to ``data_dir()/hf_cache`` unless already set.

    Must run before ``transformers`` is imported. Also defaults ``DISABLE_SAFETENSORS_CONVERSION`` to 1:
    otherwise, after loading a ``.bin`` checkpoint, transformers starts a background thread that
    downloads a converted ``model.safetensors`` from a bot pull request of the model repository.
    """
    if not os.environ.get("HF_HOME"):
        os.environ["HF_HOME"] = str(data_dir() / "hf_cache")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")


def write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` through a temporary file renamed at the end (see ``write_atomic_with``)."""
    write_atomic_with(path, lambda tmp: tmp.write_bytes(data))


def write_atomic_with(path: Path, write: Callable[[Path], object]) -> None:
    """Call ``write`` on a temporary file beside ``path``, then rename it to ``path``.

    The temporary file has a name of its own (``<name>.<random hex>.part``), so two writers of one
    ``path`` never write into, or rename, each other's half-written file: the last rename wins with a
    whole file. ``path`` keeps its old content, if any, until the rename; if ``write`` or the rename
    raises, the temporary file is removed.
    """
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.part")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
