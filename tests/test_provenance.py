"""Which code produced a result (hxrepro.provenance): the git checkout, or the Kaggle bundle's BUNDLE_INFO.json; and
when a test that needs git skips (``tests/_data_requirements.missing_git``)."""
import json
import shutil
import subprocess

import pytest

from hxrepro import provenance
from hxrepro.paths import REPO_ROOT


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


@pytest.mark.git
def test_the_code_version_of_this_checkout_is_its_git_commit():
    dirty = bool(_git(REPO_ROOT, "status", "--porcelain", "--untracked-files=no").strip())
    assert provenance.code_version() == {"git_commit": _git(REPO_ROOT, "rev-parse", "HEAD").strip(), "dirty": dirty,
                                         "source": "git"}


def test_the_dirty_flag_follows_the_tracked_files_only(git_repo):
    repo = git_repo({"code.py": "x = 1\n"})
    commit = _git(repo, "rev-parse", "HEAD").strip()
    assert provenance.git_state(repo) == (commit, False)
    (repo / "notes.txt").write_text("not tracked\n", encoding="utf8")  # outside the commit, never shipped
    assert provenance.git_state(repo) == (commit, False)
    (repo / "code.py").write_text("x = 2\n", encoding="utf8")
    assert provenance.git_state(repo) == (commit, True)


def test_a_bundle_names_its_code_in_its_info_file(git_repo, tmp_path):
    info = {"git_commit": "0123abcd", "dirty": False, "built_at": "2026-11-15T00:00:00Z", "cache_sha256": {}}
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / provenance.BUNDLE_INFO_FILE).write_text(json.dumps(info), encoding="utf8")
    expected = {"git_commit": "0123abcd", "dirty": False, "source": "BUNDLE_INFO.json"}
    assert provenance.code_version(bundle) == expected
    # unpacked inside another checkout, it is still the bundle: that checkout's commit is not its code
    repo = git_repo({"other.py": "\n", "unpacked/BUNDLE_INFO.json": json.dumps(info)})
    assert provenance.git_state(repo / "unpacked") is None
    assert provenance.code_version(repo / "unpacked") == expected
    assert provenance.code_version(tmp_path / "neither") == {"git_commit": None, "dirty": None, "source": None}


def test_a_test_that_needs_git_skips_without_the_program_or_outside_a_checkout(tmp_path, monkeypatch):
    from _data_requirements import missing_git

    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))  # git looks no higher than tmp_path
    if shutil.which("git") is not None:
        assert missing_git(tmp_path) == (f"needs a git checkout of the repository, and {tmp_path} is none (the "
                                         "submitted code/ is a git archive)")
        assert missing_git(None) is None  # the program alone, for a test that makes its own repository
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert missing_git(tmp_path) == missing_git(None) == "needs the git program, which is not installed"
