"""Shared pytest configuration: HF_HOME; the skipping of marked tests (data, ekphrasis, git, slow); the fixtures that
make a git repository, stand in for ekphrasis and read the data."""
import os
import subprocess
import types

import pytest

from _data_requirements import missing_data, missing_git


def pytest_configure(config):
    # Before any test imports transformers: huggingface_hub reads HF_HOME only once.
    from hxrepro import paths

    paths.ensure_hf_home()


def pytest_collection_modifyitems(config, items):
    run_slow = os.environ.get("HX_RUN_SLOW") == "1"
    skip_slow = pytest.mark.skip(reason="slow test; set HX_RUN_SLOW=1 to run")
    # what the ekphrasis and git markers need, each looked for once, when a test first needs it: why it is missing
    looks = {"ekphrasis": lambda: "; ".join(missing_data(["ekphrasis"])), "git": missing_git}
    missing_for = {}
    for item in items:
        marks = list(item.iter_markers("data"))
        if marks:  # the HateXplain files, plus the caches or GloVe the marker names (tests/_data_requirements.py)
            missing = missing_data({"dataset", *(need for mark in marks for need in mark.args)})
            if missing:
                item.add_marker(pytest.mark.skip(reason="data not available: " + "; ".join(missing)))
        for name, look in looks.items():
            if item.get_closest_marker(name) is not None:
                if name not in missing_for:
                    missing_for[name] = look()
                if missing_for[name]:
                    item.add_marker(pytest.mark.skip(reason=missing_for[name]))
        if "slow" in item.keywords and not run_slow:
            item.add_marker(skip_slow)


@pytest.fixture
def git_repo(tmp_path, monkeypatch):
    """``make(files)`` writes ``files`` (relative path -> text) into a fresh folder, makes it a git repository with
    one commit of them and returns the folder. git runs without the user's global and system settings, here and in
    the code under test (no signing, hooks or line-ending conversion of theirs). Skips where git is not installed."""
    if reason := missing_git(None):
        pytest.skip(reason)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def make(files, name="repo"):
        repo = tmp_path / name
        for relative, text in files.items():
            path = repo / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf8"))
        for args in (["init", "-q"], ["add", "-A"],
                     ["-c", "user.name=hxrepro tests", "-c", "user.email=tests@example.invalid",
                      "commit", "-q", "-m", "test fixture"]):
            subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
        return repo

    return make


@pytest.fixture
def stub_ekphrasis(monkeypatch):
    """ekphrasis's preprocessor (``preprocess._text_processor``) replaced by a whitespace split, ``str.split``, for a
    test of splitting, caching or alignment: it then needs no word statistics, which ekphrasis would download (165 MB)
    where they are missing. A test of ekphrasis's real output carries the ``ekphrasis`` marker instead."""
    from hxrepro.data import preprocess

    monkeypatch.setattr(preprocess, "_text_processor", lambda: types.SimpleNamespace(pre_process_doc=str.split))


@pytest.fixture(scope="session")
def posts():
    """All HateXplain posts (needs the downloaded data)."""
    from hxrepro.data.dataset import load_posts

    return load_posts()


@pytest.fixture(scope="session")
def divisions():
    """Official train/val/test post-id split (needs the downloaded data)."""
    from hxrepro.data.dataset import load_divisions

    return load_divisions()


@pytest.fixture(scope="session")
def word_posts():
    """The aligned word-mode posts (needs the word cache)."""
    from hxrepro.data.align import load_cache

    return load_cache("word")


@pytest.fixture(scope="session")
def fake_vectors(word_posts):
    """Random vectors in place of the GloVe subset: ``"unk"`` and 9 in 10 training words.

    Like GloVe, which lacks the ekphrasis tags of the very first post, some words are missing, so
    ``"unk"`` joins the vocabulary and stands for the val/test words outside it.
    """
    import numpy as np

    words = sorted({w for p in word_posts.values() if p.split == "train" for w in p.tokens})
    words = [w for i, w in enumerate(words) if i % 10] + ["unk"]
    matrix = np.random.default_rng(0).normal(size=(len(words), 300)).astype(np.float32)
    return dict(zip(words, matrix))
