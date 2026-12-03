"""Which code produced a result: the commit of the git checkout, or the one recorded in the Kaggle bundle.

On the team machine the repository is a git checkout. On Kaggle the code comes from the bundle built by
``scripts/package_for_kaggle.py``, which has no ``.git`` but records the commit it was built from in
``BUNDLE_INFO.json`` at its root.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from hxrepro import paths

BUNDLE_INFO_FILE = "BUNDLE_INFO.json"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "--no-optional-locks", *args], capture_output=True, text=True,
                          check=True, timeout=60).stdout


def git_state(repo: Path) -> tuple[str, bool] | None:
    """``(commit, dirty)`` of the git checkout whose top folder is ``repo``; ``dirty`` when a tracked file differs
    from that commit (untracked files do not count). None when ``repo`` is not the top of a checkout (a folder
    inside another checkout is not) or git is not available."""
    try:
        top, commit = _git(repo, "rev-parse", "--show-toplevel", "HEAD").splitlines()  # the path may hold spaces
        if Path(top).resolve() != Path(repo).resolve():
            return None
        dirty = bool(_git(repo, "status", "--porcelain", "--untracked-files=no").strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return commit, dirty


def code_version(repo: Path = paths.REPO_ROOT) -> dict:
    """``{"git_commit", "dirty", "source"}`` of the code in ``repo``: from git (source ``"git"``) when ``repo`` is a
    checkout, else from its ``BUNDLE_INFO.json`` (source ``"BUNDLE_INFO.json"``), else all None."""
    state = git_state(repo)
    if state is not None:
        return {"git_commit": state[0], "dirty": state[1], "source": "git"}
    try:
        info = json.loads((Path(repo) / BUNDLE_INFO_FILE).read_text(encoding="utf8"))
        return {"git_commit": info["git_commit"], "dirty": info["dirty"], "source": BUNDLE_INFO_FILE}
    except (OSError, ValueError, KeyError, TypeError):
        return {"git_commit": None, "dirty": None, "source": None}
