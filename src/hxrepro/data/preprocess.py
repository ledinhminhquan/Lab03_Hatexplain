"""ekphrasis preprocessing with the configuration of the original ``Preprocess/preProcess.py``.

The settings are the original's, the library version is not: the original pins
ekphrasis 0.5.1 (its ``requirements.txt``), this package uses 0.5.4, so the same
configuration need not give the same tokens (0.5.4 ignores ``fix_html``, for one).

``ek_words`` is ``text_processor.pre_process_doc`` followed by the
``remove_words`` filter of ``ek_extra_preprocess`` (``include_special`` is False
in every original config). ``word_tokens`` and ``bert_ids`` are its two output
branches (``bert_tokens`` False / True).
"""
from __future__ import annotations

import re
import string
from functools import lru_cache

from hxrepro import paths

#: Tags and leftovers dropped by the original ``ek_extra_preprocess``.
REMOVE_WORDS = ("<allcaps>", "</allcaps>", "<hashtag>", "</hashtag>",
                "<elongated>", "<emphasis>", "<repeated>", "'", "s")

#: The tokenizer the original loads as ``bert-base-uncased`` (same files on the Hub).
BERT_NAME = "google-bert/bert-base-uncased"
#: The commit of ``BERT_NAME`` that its tokenizer (``load_bert_tokenizer``) and BERT (``models.factory.build_model``)
#: are loaded at: the snapshot in ``data/hf_cache``, so that a run or a cache build that downloads it (Colab) starts
#: from the same files.
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"


@lru_cache(maxsize=1)
def _text_processor():
    """The original ekphrasis ``TextPreProcessor``, built once on first use.

    Building it loads the ekphrasis word statistics, which ekphrasis downloads
    to ``~/.ekphrasis`` the first time.
    """
    from ekphrasis.classes.preprocessor import TextPreProcessor
    from ekphrasis.classes.tokenizer import SocialTokenizer
    from ekphrasis.dicts.emoticons import emoticons

    return TextPreProcessor(
        normalize=["url", "email", "percent", "money", "phone", "user",
                   "time", "date", "number"],
        fix_html=True,  # not read by ekphrasis 0.5.4; kept as in the original
        annotate={"hashtag", "allcaps", "elongated", "repeated", "emphasis", "censored"},
        segmenter="twitter",
        unpack_hashtags=True,
        unpack_contractions=True,
        spell_correct_elong=False,
        tokenizer=SocialTokenizer(lowercase=True).tokenize,
        dicts=[emoticons],
    )


def ek_words(text: str) -> list[str]:
    """ekphrasis tokens of ``text`` without the entries of ``REMOVE_WORDS``."""
    return [w for w in _text_processor().pre_process_doc(text) if w not in REMOVE_WORDS]


def word_tokens(text: str) -> list[str]:
    """Word-level tokens: ``ek_words`` minus punctuation (``bert_tokens=False`` branch).

    As in the original, ``token not in string.punctuation`` is a substring test,
    so it also drops multi-character runs of ``string.punctuation`` such as ``"()"``.
    """
    return [t for t in ek_words(text) if t not in string.punctuation]


def bert_ids(text: str, tokenizer) -> list[int]:
    """WordPiece ids of ``text`` without [CLS]/[SEP] (``bert_tokens=True`` branch).

    ``<``, ``*`` and ``>`` become spaces first, so tags such as ``<user>`` reach
    the tokenizer as plain words. (The original's ``ValueError`` fallback in
    ``custom_tokenize`` cannot trigger for a ``str`` input.)
    """
    sent = re.sub(r"[<\*>]", " ", " ".join(ek_words(text)))
    return tokenizer.encode(sent, add_special_tokens=False)


def load_bert_tokenizer(name: str = BERT_NAME):
    """``BertTokenizer`` with ``do_lower_case=False``, as the original loads it: ``BERT_NAME`` at ``BERT_REVISION``,
    any other name (e.g. a local folder) at its default revision.

    Sets ``HF_HOME`` (``paths.ensure_hf_home``) before importing transformers.
    """
    paths.ensure_hf_home()
    from transformers import BertTokenizer

    pinned = {"revision": BERT_REVISION} if name == BERT_NAME else {}
    return BertTokenizer.from_pretrained(name, **pinned, do_lower_case=False)
