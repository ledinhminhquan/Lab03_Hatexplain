import numpy as np
import pytest
import torch

from hxrepro.data.align import AlignedPost
from hxrepro.data.batching import Example, encode_label, make_examples, make_loader
from hxrepro.data.gt_attention import gt_attention
from hxrepro.data.vocab import Vocab
from _original.attention_cal import softmax as original_softmax


def test_pad_truncate_post():
    ex = Example("p", list(range(1, 201)), [1 / 200] * 200, 0)
    b = next(iter(make_loader([ex], batch_size=1)))
    assert b["input_ids"].shape == (1, 128) and b["mask"].sum() == 128
    assert torch.allclose(b["att_vals"][0], torch.full((128,), 1 / 200))


def test_short_padding_and_mask():
    b = next(iter(make_loader([Example("p", [5, 6], [0.5, 0.5], 2)], batch_size=1)))
    assert b["mask"][0].tolist() == [True, True] + [False] * 126 and b["labels"].item() == 2
    assert b["input_ids"].dtype == torch.long and b["att_vals"].dtype == torch.float32
    assert b["mask"].dtype == torch.bool and b["post_ids"] == ["p"]


def test_label_order():
    assert encode_label("normal", 3) == 1 and encode_label("toxic", 2) == 1
    assert [encode_label(x, 3) for x in ("hatespeech", "normal", "offensive")] == [0, 1, 2]
    assert encode_label("non-toxic", 2) == 0
    with pytest.raises(ValueError):
        encode_label("toxic", 3)


def test_shuffle_is_seeded():
    exs = [Example(str(i), [i + 1], [1.0], 0) for i in range(20)]

    def order(seed):
        return [p for b in make_loader(exs, 4, shuffle=True, seed=seed) for p in b["post_ids"]]

    assert order(1) == order(1) and order(1) != order(2)
    assert sorted(order(1), key=int) == [str(i) for i in range(20)]
    seq = [p for b in make_loader(exs, 4) for p in b["post_ids"]]
    assert seq == [str(i) for i in range(20)]


def _post(pid, label3, tokens, masks):
    label2 = "non-toxic" if label3 == "normal" else "toxic"
    return AlignedPost(pid, "train", label3, label2, tuple(tokens), tuple(tuple(m) for m in masks), 3)


def test_make_examples_word_and_bert():
    masks = [[0, 1, 0]] * 3
    vocab = Vocab({"a": 1, "unk": 2, "<pad>": 0}, {1: "a", 2: "unk", 0: "<pad>"}, np.zeros((3, 300), np.float32))
    p = _post("w", "hatespeech", ["a", "zzz", "a"], masks)
    (ex,) = make_examples([p], 3, "faithful", "word", vocab)
    assert ex.input_ids == [1, 2, 1] and ex.label == 0
    assert np.allclose(ex.att_vals, gt_attention(masks, "hatespeech", "faithful"))
    # 2 classes uses label2
    (ex2,) = make_examples([p], 2, "faithful", "word", vocab)
    assert ex2.label == 1

    pn = _post("b", "normal", [101, 7, 8, 102], [[0, 0, 0, 0]] * 3)
    (exb,) = make_examples([pn], 3, "paper", "bert", None)
    assert exb.input_ids == [101, 7, 8, 102] and exb.label == 1
    assert exb.att_vals == [0.0, 0.5, 0.5, 0.0]  # special positions (0, n-1) excluded in paper mode
    with pytest.raises(ValueError):
        make_examples([p], 3, "faithful", "word", None)


TWO_RATIONALES = [[0, 1, 1, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]]  # the third mask is the zero padding


def _aligned(label3, tokens, masks, n_rationales):
    label2 = "non-toxic" if label3 == "normal" else "toxic"
    return AlignedPost(label3, "test", label3, label2, tuple(tokens), tuple(tuple(m) for m in masks), n_rationales)


def test_faithful_ground_truth_ignores_rationale_count_and_special_positions():
    # normal: 1/n at every position, [CLS] and [SEP] included, although make_examples passes them as special
    normal = _aligned("normal", [101, 7, 8, 9, 102], [[0] * 5] * 3, 0)
    (ex,) = make_examples([normal], 3, "faithful", "bert", None)
    assert ex.att_vals == [1 / 5] * 5
    # toxic with 2 real rationales: the softmax of the mean of all 3 masks, the zero row included
    want = original_softmax(np.mean(TWO_RATIONALES, axis=0)).tolist()
    toxic = _aligned("offensive", [101, 7, 8, 9, 102], TWO_RATIONALES, 2)
    (ex,) = make_examples([toxic], 3, "faithful", "bert", None)
    assert ex.att_vals == want
    vocab = Vocab({"a": 1, "unk": 2, "<pad>": 0}, {1: "a", 2: "unk", 0: "<pad>"}, np.zeros((3, 300), np.float32))
    toxic_words = _aligned("offensive", ["a", "zzz", "a", "a", "zzz"], TWO_RATIONALES, 2)
    (ex,) = make_examples([toxic_words], 3, "faithful", "word", vocab)
    assert ex.att_vals == want


def test_paper_ground_truth_uses_the_real_rationales_and_tau():
    toxic = _aligned("offensive", [101, 7, 8, 9, 102], TWO_RATIONALES, 2)
    # paper mode drops the zero row of the missing rationale and the [CLS]/[SEP] positions (audit C7)
    mean_of_real = np.mean(TWO_RATIONALES[:2], axis=0)[1:-1]
    (paper,) = make_examples([toxic], 3, "paper", "bert", None)
    assert paper.att_vals == [0.0, *original_softmax(mean_of_real).tolist(), 0.0]
    (sharp,) = make_examples([toxic], 3, "paper", "bert", None, tau=0.2)
    assert sharp.att_vals == [0.0, *original_softmax(mean_of_real / 0.2).tolist(), 0.0]
    assert sharp.att_vals != paper.att_vals
    # faithful GT divides the mean of all three masks by tau too (variance = 1 / tau), over every position
    faithful = [make_examples([toxic], 3, "faithful", "bert", None, tau=tau)[0].att_vals for tau in (1.0, 0.2)]
    assert faithful[0] == original_softmax(np.mean(TWO_RATIONALES, axis=0)).tolist()
    assert faithful[1] == original_softmax(np.mean(TWO_RATIONALES, axis=0) / 0.2).tolist()


def test_paper_ground_truth_of_a_toxic_post_without_rationale_names_the_post():
    no_rationale = _aligned("hatespeech", [101, 7, 8, 9, 102], [[0] * 5] * 3, 0)
    with pytest.raises(ValueError, match="^hatespeech: .*n_rationales=0"):  # _aligned names a post by its label
        make_examples([no_rationale], 3, "paper", "bert", None)
    (faithful,) = make_examples([no_rationale], 3, "faithful", "bert", None)  # the original averages the 3 rows
    assert faithful.att_vals == [1 / 5] * 5


@pytest.mark.data("word_cache")
def test_longest_word_post_truncated():
    from hxrepro.data.align import load_cache

    cache = load_cache("word")
    p = max(cache.values(), key=lambda a: len(a.tokens))
    n = len(p.tokens)
    assert n > 128, f"expected longest post to exceed 128 tokens, got {n} ({p.post_id})"
    att = gt_attention(p.masks, p.label3, "faithful")
    ex = Example(p.post_id, list(range(1, n + 1)), att.tolist(), 0)
    b = next(iter(make_loader([ex], batch_size=1)))
    assert b["input_ids"].shape == (1, 128)
    assert torch.allclose(b["att_vals"][0], torch.tensor(att[:128], dtype=torch.float32))


def test_paper_gt_zero_on_specials_for_toxic_bert_post():
    toxic = _aligned("offensive", [101, 7, 8, 9, 102], TWO_RATIONALES, 2)
    (ex,) = make_examples([toxic], 3, "paper", "bert", None)
    assert ex.att_vals[0] == 0.0 and ex.att_vals[-1] == 0.0
    assert sum(ex.att_vals) == pytest.approx(1.0)
    inner = np.mean(TWO_RATIONALES[:2], axis=0)[1:-1]  # the softmax runs over the three other positions
    assert ex.att_vals[1:-1] == original_softmax(inner).tolist()


def test_paper_gt_sums_to_one_after_truncation():
    n = 10
    masks = [[0, 0, 1, 0, 0, 0, 0, 0, 0, 1]] * 3
    toxic = _aligned("offensive", [101] + list(range(7, 7 + n - 2)) + [102], masks, 3)
    (full,) = make_examples([toxic], 3, "paper", "bert", None)
    (cut,) = make_examples([toxic], 3, "paper", "bert", None, max_length=6)
    assert len(cut.input_ids) == 6 and len(cut.att_vals) == 6 and sum(cut.att_vals) == pytest.approx(1.0)
    assert cut.att_vals[0] == 0.0  # [CLS] is kept, [SEP] was cut off
    assert cut.att_vals != full.att_vals[:6]
    # word posts: the softmax of the visible window only
    vocab = Vocab({"a": 1, "unk": 2, "<pad>": 0}, {1: "a", 2: "unk", 0: "<pad>"}, np.zeros((3, 300), np.float32))
    words = _aligned("offensive", ["a"] * n, masks, 3)
    (w,) = make_examples([words], 3, "paper", "word", vocab, max_length=6)
    assert sum(w.att_vals) == pytest.approx(1.0) and len(w.att_vals) == 6
    # normal posts too, and faithful mode keeps cutting after the softmax, as the original
    normal = _aligned("normal", [101] + list(range(7, 7 + n - 2)) + [102], [[0] * n] * 3, 0)
    (nc,) = make_examples([normal], 3, "paper", "bert", None, max_length=6)
    assert nc.att_vals == [0.0] + [1 / 5] * 5
    (fc,) = make_examples([toxic], 3, "faithful", "bert", None, max_length=6)
    (ff,) = make_examples([toxic], 3, "faithful", "bert", None)
    assert fc.att_vals == ff.att_vals and len(fc.att_vals) == n
