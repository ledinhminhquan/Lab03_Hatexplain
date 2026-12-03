"""What a marked test needs of this machine, so that it skips, not fails, while something is missing
(``tests/conftest.py`` reads the markers).

``@pytest.mark.data`` alone needs the two HateXplain JSON files (``hx data`` downloads them). A test that also reads an
aligned cache or GloVe names it in the marker: ``@pytest.mark.data("word_cache")``, ``@pytest.mark.data("bert_cache")``,
``@pytest.mark.data("word_cache", "glove")``. Davidson et al. (2017): ``davidson`` is the released CSV (no command
downloads it), ``davidson_divisions`` its split, ``davidson_word_cache`` and ``davidson_bert_cache`` its caches: their
skip reason names the safe rebuild (``davidson.build_command``), which installs the HateXplain caches there again and
writes the split and the caches, and ``hx data --davidson`` for a machine that has no HateXplain cache yet.

``@pytest.mark.ekphrasis`` needs ekphrasis's word statistics (requirement ``ekphrasis``), which ekphrasis downloads
(165 MB) the first time it preprocesses on a machine without them; a test of splitting, caching or alignment uses the
``stub_ekphrasis`` fixture instead. ``@pytest.mark.git`` needs the git program and a git checkout of this repository
(``missing_git``): the submitted ``code/`` is a ``git archive``, without ``.git``.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Iterable

from hxrepro import paths


def ekphrasis_statistics() -> Path:
    """ekphrasis's word statistics folder, ``~/.ekphrasis/stats``: named here, never made (ekphrasis's own
    ``get_stats_dir`` creates it)."""
    return Path.home() / ".ekphrasis" / "stats"


def _files(*alternatives: tuple[Path, ...]) -> Callable[[], str | None]:
    """The check of a requirement of files: None when every file of one of ``alternatives`` exists, else the absent
    files of each."""
    def absent() -> str | None:
        if any(all(path.exists() for path in files) for files in alternatives):
            return None
        return " or ".join(", ".join(str(path) for path in files if not path.exists()) for files in alternatives)

    return absent


def _statistics() -> str | None:
    """The check of ekphrasis's word statistics: None when their folder holds an entry whose name does not start with a
    dot, which is when ekphrasis downloads nothing (its ``check_stats_files``), else what is absent."""
    folder = ekphrasis_statistics()
    try:
        if any(not entry.name.startswith(".") for entry in folder.iterdir()):
            return None
    except OSError:  # no such folder
        pass
    return f"word statistics in {folder}"


def _requirements() -> dict[str, tuple[Callable[[], str | None], str]]:
    """Per requirement: its check (None when met, else what is absent) and how to meet it."""
    from hxrepro.data import davidson  # here, not at import: conftest imports this module before any test runs

    data, cache, glove = paths.data_dir(), paths.cache_dir(), paths.data_dir() / "glove"
    # --cache-from installs the HateXplain caches already in the cache folder: a fresh machine has none to install
    davidson_caches = (f"run `{davidson.build_command(cache)}` (on a machine without the HateXplain caches: "
                       "hx data --davidson)")
    return {
        "dataset": (_files((data / "hatexplain" / "dataset.json", data / "hatexplain" / "post_id_divisions.json")),
                    "run `hx data`"),
        "word_cache": (_files((cache / "aligned_word.jsonl.gz", cache / "aligned_word.report.json")), "run `hx data`"),
        "bert_cache": (_files((cache / "aligned_bert.jsonl.gz", cache / "aligned_bert.report.json")), "run `hx data`"),
        # the zip, or the subset cache of the training words that `hx data --glove` writes from it
        "glove": (_files((glove / "glove.840B.300d.zip",), (glove / "glove840b_subset.npz",)), "run `hx data --glove`"),
        "davidson": (_files((data / "davidson" / "labeled_data.csv",)), f"save {davidson.URL} there"),
        "davidson_divisions": (_files((data / "davidson" / "divisions.json",)), davidson_caches),
        "davidson_word_cache": (_files((cache / "davidson_word.jsonl.gz", cache / "davidson_word.report.json")),
                                davidson_caches),
        "davidson_bert_cache": (_files((cache / "davidson_bert.jsonl.gz", cache / "davidson_bert.report.json")),
                                davidson_caches),
        "ekphrasis": (_statistics, "run `hx data`, which downloads them: 165 MB"),
    }


def missing_data(needs: Iterable[str]) -> list[str]:
    """One line per requirement of ``needs`` that is not met: its name, what is absent and how to get it.

    Empty when every requirement is met. Raises ``ValueError`` for a name that is not a requirement.
    """
    requirements = _requirements()
    needs = set(needs)
    unknown = sorted(needs - set(requirements))
    if unknown:
        raise ValueError(f"unknown data requirements {unknown}; known: {sorted(requirements)}")
    lines = []
    for name, (check, how) in requirements.items():
        if name in needs and (absent := check()) is not None:
            lines.append(f"{name}: {absent} missing ({how})")
    return lines


def missing_git(repo: Path | None = paths.REPO_ROOT) -> str | None:
    """Why a test that needs git cannot run here, or None: it needs the git program and, unless ``repo`` is None, a git
    checkout whose top folder is ``repo`` (``provenance.git_state``), which the submitted ``code/`` is not."""
    if shutil.which("git") is None:
        return "needs the git program, which is not installed"
    from hxrepro import provenance

    if repo is not None and provenance.git_state(Path(repo)) is None:
        return f"needs a git checkout of the repository, and {repo} is none (the submitted code/ is a git archive)"
    return None
