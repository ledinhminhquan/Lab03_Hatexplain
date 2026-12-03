"""Loading a script of the repository (``scripts/<name>.py``) in a test, as ``python scripts/<name>.py`` would import
what it needs, without leaving a module behind (``load_script``).

The script runs as a module of a name of its own, ``<prefix><stem>``, registered in ``sys.modules`` only while it runs
(a dataclass of the module looks its module up there). A script that imports, at its top, another script beside it by
name (``import kaggle_r2`` or ``from kaggle_r2 import RUN_FILES``, an absolute import, which ``python
scripts/<name>.py`` finds in the script's folder) gets that one loaded the same way first, and registered under the
imported name in ``sys.modules`` only while the importing script runs. Within one load a script is one module, however
many of the others import it, and an import cycle stops at the script that is being loaded: the importer gets that
module before any of its top has run (Python's import would give it partly run), so a ``from X import name`` across a
cycle fails here.
"""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


def siblings(path: Path) -> list[str]:
    """The names of the scripts beside ``path`` that it imports at its top (``import X``, ``from X import ...``) where
    ``X.py`` is a file of its folder, in the order of their imports, each once."""
    names = []
    for node in ast.parse(Path(path).read_text(encoding="utf8")).body:
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.append(node.module)
    return [name for name in dict.fromkeys(names) if (Path(path).parent / f"{name}.py").is_file()]


def load_script(path, prefix: str) -> ModuleType:
    """The module of the script at ``path``, run under the name ``<prefix><stem>`` with the scripts beside it that it
    imports (see the module docstring); ``sys.modules`` holds none of them afterwards."""
    return _load(Path(path), prefix, {})


def _load(path: Path, prefix: str, loaded: dict[Path, ModuleType]) -> ModuleType:
    """``load_script`` within one load: ``loaded`` holds the module of each script loaded so far, or being loaded."""
    key = path.resolve()
    # imported by another script too: that module, which has run; an import cycle: that module before any of its top
    # has run (Python's import would give it partly run)
    if key in loaded:
        return loaded[key]
    spec = importlib.util.spec_from_file_location(f"{prefix}{path.stem}", path)
    module = loaded[key] = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        for name in siblings(path):
            patch.setitem(sys.modules, name, _load(path.parent / f"{name}.py", prefix, loaded))
        patch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
    return module
