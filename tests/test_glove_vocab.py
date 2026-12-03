import hashlib
import http.server
import inspect
import threading
import zipfile

import numpy as np
import pandas as pd
import pytest

from hxrepro.data import glove
from hxrepro.data.vocab import Vocab, build_vocab, encode
from _original.vocab import Vocab_own, encodeData

DIM = 300


def _vec(seed):
    return np.random.default_rng(seed).normal(size=DIM).astype(np.float32)


def _line(word, vec):
    return word + " " + " ".join(f"{x:.6f}" for x in vec) + "\n"


def _make_zip(path, entries):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("glove.840B.300d.txt", "".join(_line(w, v) for w, v in entries))


def test_load_subset_handles_spaces(tmp_path):
    v_abc, v_x, v_unk, v_other = _vec(1), _vec(2), _vec(3), _vec(4)
    zp = tmp_path / "g.zip"
    _make_zip(zp, [("a b c", v_abc), ("x", v_x), ("other", v_other), ("unk", v_unk)])
    got = glove.load_subset(zp, {"a b c", "x", "missing"})
    assert set(got) == {"a b c", "x", "unk"}  # "unk" always loaded, unknown words absent
    np.testing.assert_allclose(got["a b c"], v_abc, atol=1e-6)
    np.testing.assert_allclose(got["x"], v_x, atol=1e-6)
    np.testing.assert_allclose(got["unk"], v_unk, atol=1e-6)
    assert got["x"].shape == (DIM,)


def test_cached_subset_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("HX_DATA_DIR", str(tmp_path))
    (tmp_path / "glove").mkdir()
    vx, vy, vu = _vec(1), _vec(2), _vec(3)
    zp = tmp_path / "glove" / "glove.840B.300d.zip"
    _make_zip(zp, [("x", vx), ("y", vy), ("unk", vu)])
    first = glove.cached_subset({"x", "nope"})
    assert set(first) == {"x", "unk"}
    assert (tmp_path / "glove" / "glove840b_subset.npz").exists()
    zp.unlink()  # a second, covered request must be answered from the cache alone
    again = glove.cached_subset({"x"})
    assert set(again) == {"x", "unk"}
    np.testing.assert_array_equal(again["x"], first["x"])
    np.testing.assert_array_equal(glove.cached_subset({"nope"})["unk"], first["unk"])


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    payload = b""

    def log_message(self, *args):
        pass

    def do_GET(self):
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(self.payload) - 1}/{len(self.payload)}")
        else:
            self.send_response(200)
        body = self.payload[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def test_download_glove_resumes_and_checks_size(tmp_path):
    payload = bytes(range(256)) * 40
    handler = type("H", (_RangeHandler,), {"payload": payload})
    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/g.zip"
        (tmp_path / "glove.840B.300d.zip.part").write_bytes(payload[:3000])  # interrupted earlier
        out = glove.download_glove(tmp_path, url=url, expected_bytes=len(payload), sha256=_sha256(payload))
        assert out == tmp_path / "glove.840B.300d.zip"
        assert out.read_bytes() == payload
        assert not (tmp_path / "glove.840B.300d.zip.part").exists()
        # already complete: no network access
        assert glove.download_glove(tmp_path, url="http://127.0.0.1:1/never", expected_bytes=len(payload),
                                    sha256=_sha256(payload)) == out
        out.unlink()
        part = tmp_path / "glove.840B.300d.zip.part"
        # too long: corrupt, so the .part is discarded
        with pytest.raises(ValueError, match="size"):
            glove.download_glove(tmp_path, url=url, expected_bytes=len(payload) - 1, sha256=_sha256(payload[:-1]))
        assert not out.exists() and not part.exists()
        # too short (connection closed early): .part is kept and a retry resumes it
        with pytest.raises(glove.IncompleteDownloadError, match="size"):
            glove.download_glove(tmp_path, url=url, expected_bytes=len(payload) + 1, sha256=_sha256(payload + b"Z"))
        assert not out.exists() and part.read_bytes() == payload
        longer = payload + b"Z"
        handler2 = type("H2", (_RangeHandler,), {"payload": longer})
        server2 = http.server.HTTPServer(("127.0.0.1", 0), handler2)
        threading.Thread(target=server2.serve_forever, daemon=True).start()
        try:
            url2 = f"http://127.0.0.1:{server2.server_port}/g.zip"
            assert glove.download_glove(tmp_path, url=url2, expected_bytes=len(longer), sha256=_sha256(longer)) == out
            assert out.read_bytes() == longer and not part.exists()
        finally:
            server2.shutdown()
            server2.server_close()
    finally:
        server.shutdown()
        server.server_close()


def test_glove_is_downloaded_from_a_pinned_revision_and_checked_by_its_sha256_and_size():
    # revision 1db2080b (2021-08-14) of the Hugging Face mirror; the zip's LFS object gives its SHA-256 and size
    assert glove.URL == ("https://huggingface.co/stanfordnlp/glove/resolve/1db2080b2d94def6e5b0386a523102f9d8849e9d/"
                         "glove.840B.300d.zip")
    assert (glove.SHA256, glove.EXPECTED_BYTES) == (
        "f47355dd5b267bd10f08671e513790690233c76a9ffd73aa915d78f894a8912e", 2_176_768_976)
    parameters = inspect.signature(glove.download_glove).parameters.values()
    defaults = {parameter.name: parameter.default for parameter in parameters
                if parameter.default is not inspect.Parameter.empty}
    assert defaults == {"dest": None, "url": glove.URL, "expected_bytes": glove.EXPECTED_BYTES, "sha256": glove.SHA256}


def test_a_download_of_the_right_size_but_another_sha256_is_discarded_and_a_resumed_one_is_hashed_whole(tmp_path):
    payload = bytes(range(256)) * 40
    handler = type("H", (_RangeHandler,), {"payload": payload})
    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    out, part = tmp_path / "glove.840B.300d.zip", tmp_path / "glove.840B.300d.zip.part"
    try:
        url = f"http://127.0.0.1:{server.server_port}/g.zip"
        pinned = _sha256(payload[:-1] + b"Z")  # another file of the same size
        with pytest.raises(ValueError, match=f"SHA-256.*{pinned}.*{_sha256(payload)}") as refused:
            glove.download_glove(tmp_path, url=url, expected_bytes=len(payload), sha256=pinned)
        assert "call again" in str(refused.value) and not out.exists() and not part.exists()
        # an earlier part that does not hold the file's first bytes: resumed to the full size, it is not the file
        part.write_bytes(b"X" * 3000)
        with pytest.raises(ValueError, match="SHA-256"):
            glove.download_glove(tmp_path, url=url, expected_bytes=len(payload), sha256=_sha256(payload))
        assert not out.exists() and not part.exists()
        part.write_bytes(payload[:3000])  # the file's own first bytes: resumed, the whole file is the pinned one
        assert glove.download_glove(tmp_path, url=url, expected_bytes=len(payload), sha256=_sha256(payload)) == out
        assert out.read_bytes() == payload and not part.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_a_zip_already_there_is_checked_by_its_sha256_and_kept_when_it_is_not_the_pinned_one(tmp_path):
    out = tmp_path / "glove.840B.300d.zip"
    out.write_bytes(b"a made-up zip")
    never = "http://127.0.0.1:1/never"  # no network: the file there is checked, not downloaded again
    assert glove.download_glove(tmp_path, url=never, expected_bytes=out.stat().st_size,
                                sha256=_sha256(b"a made-up zip")) == out
    pinned = _sha256(b"another file!")  # of the same size
    with pytest.raises(ValueError, match=f"{_sha256(b'a made-up zip')}.*not the pinned {pinned}") as refused:
        glove.download_glove(tmp_path, url=never, expected_bytes=out.stat().st_size, sha256=pinned)
    assert str(out) in str(refused.value) and "delete it" in str(refused.value)
    assert out.read_bytes() == b"a made-up zip"  # kept: the file is the user's to delete


def test_faithful_off_by_one():
    vx, vy = _vec(1), _vec(2)
    v = build_vocab([["x", "y"]], {"x": vx, "y": vy, "unk": _vec(3)}, "faithful")
    assert v.stoi == {"x": 1, "y": 2, "<pad>": 0}
    assert v.itos == {1: "x", 2: "y", 0: "<pad>"}
    assert v.embeddings.shape == (3, DIM)
    np.testing.assert_array_equal(v.embeddings[0], vx)  # id 0 (pad) carries the vector of "x"
    np.testing.assert_array_equal(v.embeddings[1], vy)  # id 1 ("x") carries the vector of "y"
    assert not v.embeddings[2].any()  # id 2 ("y") carries zeros


def test_paper_aligned():
    vx, vy = _vec(1), _vec(2)
    v = build_vocab([["x", "y"]], {"x": vx, "y": vy, "unk": _vec(3)}, "paper")
    assert v.stoi == {"x": 1, "y": 2, "<pad>": 0}
    assert not v.embeddings[0].any()
    np.testing.assert_array_equal(v.embeddings[1], vx)
    np.testing.assert_array_equal(v.embeddings[2], vy)


def test_unknown_words_become_unk_and_encode():
    vu = _vec(3)
    v = build_vocab([["x", "zzz", "qqq", "x"]], {"x": _vec(1), "unk": vu}, "paper")
    assert v.stoi == {"x": 1, "unk": 2, "<pad>": 0}
    np.testing.assert_array_equal(v.embeddings[2], vu)
    assert encode(["x", "zzz", "never_seen", "unk"], v) == [1, 2, 2, 2]
    assert isinstance(v, Vocab)


def test_invalid_mode():
    with pytest.raises(ValueError):
        build_vocab([["x"]], {"x": _vec(1), "unk": _vec(3)}, "bogus")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_original_vocab(seed):
    rng = np.random.default_rng(seed)
    pool = [f"w{i}" for i in range(40)]
    model = {w: _vec(100 + i) for i, w in enumerate(pool[:25])}  # dict raises KeyError like gensim
    model["unk"] = _vec(999)
    texts = [[pool[j] for j in rng.integers(0, len(pool), size=int(rng.integers(1, 12)))] for _ in range(30)]
    orig = Vocab_own(pd.DataFrame({"Text": texts}), model)
    orig.create_vocab()
    ours = build_vocab(texts, model, "faithful")
    assert ours.stoi == orig.stoi
    assert ours.itos == orig.itos
    assert ours.embeddings.shape == orig.embeddings.shape
    np.testing.assert_array_equal(ours.embeddings, orig.embeddings)
    # encoding agrees with encodeData's non-BERT branch, including unseen words
    probe = pd.DataFrame({"Text": [texts[0] + ["never_seen_word"], pool[30:33]],
                          "Attention": [None, None], "Label": [0, 1]})
    expected = [t[0] for t in encodeData(probe, orig, {"bert_tokens": False})]
    assert [encode(t, ours) for t in probe["Text"]] == expected


@pytest.mark.data("word_cache", "glove")
@pytest.mark.slow
def test_vocab_size_close_to_original():
    from hxrepro.data.align import load_cache

    train = [list(p.tokens) for p in load_cache("word").values() if p.split == "train"]
    words = {w for t in train for w in t}
    vectors = glove.cached_subset(words)
    n_vocab = len(build_vocab(train, vectors).stoi)  # a count: on failure pytest prints no post word
    # bestModel_birnnatt.json records vocab_size 21674
    assert abs(n_vocab - 21674) <= 217, f"vocab size {n_vocab}"
