import numpy as np
import pytest

from hxrepro.data.gt_attention import gt_attention
from _original.attention_cal import aggregate_attention
from _original.attention_cal import softmax as original_softmax

M = [[0, 1, 1, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]]  # 2 real rationales and the zero row that pads them


def test_faithful_known_values():
    np.testing.assert_allclose(gt_attention(M, "offensive"),
                               [0.158, 0.307, 0.220, 0.158, 0.158], atol=1e-3)


def test_faithful_normal_uniform():
    np.testing.assert_allclose(gt_attention(M, "normal"), [0.2] * 5)
    np.testing.assert_allclose(gt_attention(M, "non-toxic"), [0.2] * 5)


def test_faithful_matches_original():
    rng = np.random.default_rng(0)
    labels = ["hatespeech", "normal", "offensive", "toxic", "non-toxic"]
    params = {"type_attention": "softmax", "variance": 1, "decay": False}
    for _ in range(500):
        n = int(rng.integers(1, 41))
        masks = rng.integers(0, 2, size=(3, n)).tolist()
        label = labels[int(rng.integers(0, len(labels)))]
        expected = np.asarray(aggregate_attention(masks, {"final_label": label}, params))
        got = gt_attention(masks, label)
        assert got.dtype == np.float64
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(got.sum(), 1.0, atol=1e-12)


@pytest.mark.parametrize("label", ["offensive", "normal"])
def test_faithful_ignores_the_paper_arguments(label):
    # honouring n_rationales=2 would drop M's zero row from the toxic mean; honouring the special
    # positions would take [CLS]/[SEP] out of the uniform normal vector (tau is no paper-only argument: it
    # sharpens faithful ground truth too, see test_faithful_tau_sharpens_like_variance_five)
    paper_args = gt_attention(M, label, "faithful", n_rationales=2, special_positions=(0, 4))
    np.testing.assert_array_equal(paper_args, gt_attention(M, label))


def test_faithful_tau_one_is_bit_identical():
    # tau 1 (the default) is the original's ground truth bit for bit, as faithful mode computed it before tau
    # reached it: x / 1.0 is exact
    rng = np.random.default_rng(1)
    labels = ["hatespeech", "normal", "offensive", "toxic", "non-toxic"]
    params = {"type_attention": "softmax", "variance": 1, "decay": False}
    for _ in range(500):
        n = int(rng.integers(1, 41))
        masks = rng.integers(0, 2, size=(3, n)).tolist()
        label = labels[int(rng.integers(0, len(labels)))]
        old = np.asarray(aggregate_attention(masks, {"final_label": label}, params))
        assert np.array_equal(gt_attention(masks, label, "faithful", tau=1.0), old)
        assert np.array_equal(gt_attention(masks, label), old)


@pytest.mark.data("word_cache", "bert_cache")
def test_faithful_tau_one_is_bit_identical_on_the_cached_posts(word_posts):
    from hxrepro.data.align import load_cache

    params = {"type_attention": "softmax", "variance": 1, "decay": False}
    for cache in (word_posts, load_cache("bert")):
        for post in cache.values():
            for label in (post.label3, post.label2):
                old = np.asarray(aggregate_attention(post.masks, {"final_label": label}, params))
                assert np.array_equal(gt_attention(post.masks, label, "faithful", tau=1.0), old), post.post_id


def test_faithful_tau_sharpens_like_variance_five():
    # every best_model_json sets variance 5, but the original's int(variance) * at_mask repeats the Python list of
    # masks, which leaves their mean, and so the ground truth, unchanged (bug B2)
    row = {"final_label": "offensive"}
    as_run = aggregate_attention(M, row, {"type_attention": "softmax", "variance": 5, "decay": False})
    np.testing.assert_array_equal(as_run, gt_attention(M, "offensive"))
    # tau = 1 / variance applies it as meant: the softmax of 5 x the mean of the three masks
    sharp = gt_attention(M, "offensive", "faithful", tau=0.2)
    np.testing.assert_allclose(sharp, original_softmax(5 * np.mean(M, axis=0)), rtol=1e-12, atol=0)
    assert sharp.dtype == np.float64 and sharp.sum() == pytest.approx(1.0, abs=1e-12)
    assert sharp.max() > 2 * as_run.max()
    # a normal post stays uniform over every position, [CLS]/[SEP] included
    np.testing.assert_array_equal(gt_attention(M, "normal", "faithful", tau=0.2), gt_attention(M, "normal"))


@pytest.mark.parametrize("n_masks", [2, 4])
def test_faithful_needs_the_three_padded_masks(n_masks):
    # the original always averages 3 rows, the zero rows of missing rationales included
    masks = (M + [[0] * 5])[:n_masks]
    for label in ("offensive", "normal"):
        with pytest.raises(ValueError, match="3"):
            gt_attention(masks, label)


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="unknown mode"):
        gt_attention(M, "offensive", "bogus")


@pytest.mark.parametrize("label", ["hatespeech", "normal"])
@pytest.mark.parametrize("kwargs", [{}, {"tau": 0.2, "n_rationales": 2}, {"special_positions": (0, 4)}])
def test_paper_outputs_are_float64_distributions(label, kwargs):
    out = gt_attention(M, label, "paper", **kwargs)
    assert out.dtype == np.float64
    assert out.sum() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("n_rationales", [0, -1])
def test_paper_needs_a_rationale_of_a_toxic_post(n_rationales):
    with pytest.raises(ValueError, match=f"n_rationales={n_rationales}"):
        gt_attention(M, "offensive", "paper", n_rationales=n_rationales)
    # a normal post has no rationale and needs none
    np.testing.assert_allclose(gt_attention(M, "normal", "paper", n_rationales=n_rationales), [0.2] * 5)


def test_paper_tau_and_annotators():
    np.testing.assert_allclose(gt_attention(M, "hatespeech", "paper", tau=0.2, n_rationales=2),
                               [0.00611, 0.90720, 0.07447, 0.00611, 0.00611], atol=1e-4)


def test_paper_normal_skips_specials():
    out = gt_attention([[0] * 5] * 3, "normal", "paper", special_positions=[0, 4])
    np.testing.assert_allclose(out, [0, 1 / 3, 1 / 3, 1 / 3, 0])
