"""GloVe 840B.300d: resumable download, pinned and checked, and subset loading straight from the zip.

The zip comes from a pinned revision of the Hugging Face mirror of Stanford's file (``URL``) and is checked by its
SHA-256 and size. The full file has 2.2 M words. Only the words a run needs (plus ``"unk"``) are
kept; ``cached_subset`` stores them in ``data_dir()/glove/glove840b_subset.npz``.
"""
from __future__ import annotations

import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from hxrepro import paths
from hxrepro.data.download import _sha256_of

#: The zip at revision 1db2080b (2021-08-14) of the mirror ``stanfordnlp/glove`` on the Hugging Face Hub, and the
#: SHA-256 and size of that file (its Git LFS object), by which a download or a zip already there is checked.
URL = "https://huggingface.co/stanfordnlp/glove/resolve/1db2080b2d94def6e5b0386a523102f9d8849e9d/glove.840B.300d.zip"
SHA256 = "f47355dd5b267bd10f08671e513790690233c76a9ffd73aa915d78f894a8912e"
EXPECTED_BYTES = 2176768976
ZIP_NAME = "glove.840B.300d.zip"
DIM = 300
_CHUNK = 1 << 20


class IncompleteDownloadError(OSError):
    """The connection ended early; the ``.part`` file is kept so the next call resumes it."""


def _glove_dir() -> Path:
    return paths.data_dir() / "glove"


def download_glove(dest: Path | None = None, *, url: str = URL, expected_bytes: int = EXPECTED_BYTES,
                   sha256: str = SHA256) -> Path:
    """Download ``glove.840B.300d.zip`` into ``dest`` (default ``data_dir()/glove``) and check it.

    A file already there with the expected size is checked by its SHA-256 (read in
    chunks) and returned; another hash is a ``ValueError`` and the file is kept,
    for the user to delete. Otherwise it downloads to ``<name>.part`` (continuing
    a partial file with an HTTP Range request), checks the size and then the
    SHA-256 of the whole file, and only then renames the file into place. A
    download that ends short (connection closed early) keeps the ``.part`` file
    and raises ``IncompleteDownloadError``; calling again resumes it. A ``.part``
    that is too large, or of the expected size with another SHA-256, is corrupt:
    ``ValueError`` and it is removed, so that the next call downloads anew.
    ``url``, ``expected_bytes`` and ``sha256`` exist so tests can use a local server.
    """
    dest = Path(dest) if dest is not None else _glove_dir()
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / ZIP_NAME
    if target.exists() and target.stat().st_size == expected_bytes:
        got = _sha256_of(target)
        if got != sha256:
            raise ValueError(f"{target}: SHA-256 {got}, not the pinned {sha256} of {url}: delete it, then call again "
                             "to download it")
        return target
    part = dest / (ZIP_NAME + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > expected_bytes:
        part.unlink()
        have = 0
    try:
        if have < expected_bytes:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req) as resp:
                if have and resp.status != 206:  # server ignored the Range header: start over
                    have = 0
                with open(part, "ab" if have else "wb") as fh:
                    while chunk := resp.read(_CHUNK):
                        fh.write(chunk)
        size = part.stat().st_size
        if size < expected_bytes:
            raise IncompleteDownloadError(
                f"incomplete download of {ZIP_NAME}: size {size} of {expected_bytes} bytes; call again to resume")
        if size > expected_bytes:
            raise ValueError(f"size mismatch for {ZIP_NAME}: expected {expected_bytes} bytes, got {size}")
        got = _sha256_of(part)
        if got != sha256:
            raise ValueError(f"SHA-256 mismatch for {ZIP_NAME}: expected the pinned {sha256}, got {got}; the download "
                             "is discarded: call again to download it anew")
        os.replace(part, target)
    except ValueError:
        part.unlink(missing_ok=True)
        raise
    return target


def load_subset(zip_path: Path, words: set[str]) -> dict[str, np.ndarray]:
    """Vectors of ``words`` (and always ``"unk"``) read from the zip without extracting it.

    A line is ``<word> <300 floats>``; a few words contain spaces, so the last
    300 fields are the vector and everything before them is the word. Words not
    in the file are absent from the result; for duplicates the first line wins.
    """
    wanted = {w.encode("utf8") for w in words} | {b"unk"}
    found: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith(".txt"))
        with zf.open(member) as fh:
            for line in fh:
                if line.count(b" ") == DIM:
                    word = line[: line.index(b" ")]
                    rest = line[len(word) + 1:]
                else:
                    word, *fields = line.rstrip(b"\r\n").rsplit(b" ", DIM)
                    rest = b" ".join(fields)
                if word in wanted:
                    key = word.decode("utf8")
                    if key not in found:
                        found[key] = np.array(rest.split(), dtype=np.float32)
                        if len(found) == len(wanted):
                            break
    return found


def cached_subset(words: set[str]) -> dict[str, np.ndarray]:
    """``load_subset`` of the default zip, cached in ``data_dir()/glove/glove840b_subset.npz``.

    The cache remembers every word that was *requested* (also those missing from
    GloVe), so a later request for a subset of them never re-reads the zip. A
    request with new words reads the zip once and widens the cache.
    """
    npz = _glove_dir() / "glove840b_subset.npz"
    wanted = set(words) | {"unk"}
    requested: set[str] = set()
    vectors: dict[str, np.ndarray] = {}
    if npz.exists():
        with np.load(npz) as data:
            requested = set(data["requested"].tolist())
            vectors = dict(zip(data["words"].tolist(), data["matrix"]))
    if not wanted <= requested:
        zip_path = _glove_dir() / ZIP_NAME
        if not zip_path.exists():
            raise FileNotFoundError(f"{zip_path} not found; run `hx data --glove`")
        requested |= wanted
        vectors.update(load_subset(zip_path, requested - vectors.keys()))
        keys = sorted(vectors)
        tmp = npz.with_name(npz.name + ".part")
        try:
            with open(tmp, "wb") as fh:
                np.savez(fh, requested=np.array(sorted(requested)), words=np.array(keys),
                         matrix=np.stack([vectors[k] for k in keys]))
            os.replace(tmp, npz)
        finally:
            tmp.unlink(missing_ok=True)
    return {w: vectors[w] for w in wanted if w in vectors}
