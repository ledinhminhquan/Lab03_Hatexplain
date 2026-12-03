"""Download the pinned HateXplain data files and verify their SHA-256."""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

from hxrepro import paths

COMMIT = "01d742279dac941981f53806154481c0e15ee686"
BASE_URL = f"https://raw.githubusercontent.com/hate-alert/HateXplain/{COMMIT}/Data/"
SHA256: dict[str, str] = {
    "dataset.json": "63bb3340fee0ec469b09690d04cb68f7c187787dd8b83807f071892c084967fb",
    "post_id_divisions.json": "c2fb0d89862e7897b11ea3e9380753f15a793482b4b70ad0532dfb1212212835",
}


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_hatexplain(dest: Path | None = None) -> dict[str, Path]:
    """Download ``dataset.json`` and ``post_id_divisions.json`` into ``dest``.

    ``dest`` defaults to ``paths.data_dir() / "hatexplain"``. Files that already
    exist with the right hash are not downloaded again. Each download goes to a
    temporary file that is renamed only after the hash matches; a wrong hash
    raises ``ValueError`` and leaves no file behind. Writes ``dest/SOURCE.json``.
    """
    dest = Path(dest) if dest is not None else paths.data_dir() / "hatexplain"
    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name, want in SHA256.items():
        target = dest / name
        if not (target.exists() and _sha256_of(target) == want):
            part = dest / (name + ".part")
            try:
                urllib.request.urlretrieve(BASE_URL + name, part)
                got = _sha256_of(part)
                if got != want:
                    raise ValueError(f"SHA-256 mismatch for {name}: expected {want}, got {got}")
                os.replace(part, target)
            finally:
                part.unlink(missing_ok=True)
        out[name] = target
    source = {
        "repo": "https://github.com/hate-alert/HateXplain",
        "commit": COMMIT,
        "base_url": BASE_URL,
        "files": {n: {"sha256": SHA256[n], "bytes": out[n].stat().st_size} for n in out},
    }
    (dest / "SOURCE.json").write_text(json.dumps(source, indent=2), encoding="utf8", newline="\n")
    return out
