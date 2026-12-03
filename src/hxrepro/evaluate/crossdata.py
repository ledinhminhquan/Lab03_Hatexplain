"""Cross-dataset evaluation: a finished run scored on the test split of Davidson et al. (2017), without training.

``cross_evaluate`` scores the Davidson test tweets with the model of a run directory, read the way the run reads
its own inputs:

- the model is the run's configuration with its ``model.pt``, or for R0 (variant ``bert_hatexplain_released``,
  which ``hx r0`` evaluates and which has no ``model.pt``) the released checkpoint, loaded by ``r0_checkpoint.load``;
- a word model encodes the tweets with the run's own vocabulary, which ``train.prepare`` rebuilds from the run's
  training data: HateXplain's train split, or Davidson's for a run trained on Davidson, which is thus scored on its
  own test split. A BERT model reads Davidson's WordPiece cache, which must have been cut with the run's tokenizer;
- Davidson has no rationales, so the examples carry the faithful-mode ground truth with tau 1, which any tweet has
  and nothing here uses: the run's configuration still drives the model, the vocabulary and the explanations.

The rebuilt vocabulary is checked before any tweet is scored: a word that moved in the training data maps to another
row of ``model.pt``'s embedding without any error, so the run's own test split, encoded with it, must give the test
scores of its ``result.json`` again (and the cache it is rebuilt from must be the one ``result.json`` names, when it
names one).

Faithfulness is ERASER's comprehensiveness and sufficiency computed directly (``eraser_faithfulness``) from the
records of ``explain.explanation_records``, with their empty-input and NaN rules: without human rationales, the
ERASER scorer ``metrics.py`` has no ground truth to run on.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Collection, Mapping, Sequence

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support

from hxrepro import paths
from hxrepro.config import TrainConfig
from hxrepro.data import davidson
from hxrepro.data.align import AlignedPost
from hxrepro.data.batching import LABELS, make_examples, make_loader
from hxrepro.evaluate import explain
from hxrepro.evaluate.performance import performance, performance_ci
from hxrepro.models.factory import build_model

CROSS_FILE = "davidson_eval.json"
CROSS_PREDICTIONS = "test_predictions_davidson.jsonl"
#: The variant ``hx r0`` records for the released BERT-HateXplain checkpoint (``r0_checkpoint.run``).
R0_VARIANT = "bert_hatexplain_released"
#: What an evaluation file says of comparing its numbers with HateXplain's: Davidson's label definitions, platform,
#: period and sampling differ.
NOTE = "not directly equivalent"
FAITHFULNESS = ("comprehensiveness", "sufficiency")
#: The test metrics that a word model's own test split, encoded with the rebuilt vocabulary, must give back from its
#: ``result.json``, and how closely.
VOCABULARY_CHECK = ("acc", "macro_f1", "auroc")
VOCABULARY_TOLERANCE = 1e-9


def faithfulness_drops(record: dict) -> dict[str, float]:
    """The ``comprehensiveness`` and ``sufficiency`` drops of one explanation record (``explain.explanation_records``):
    the probability of its predicted class (``classification``) on the whole post minus that class's probability on
    the comprehensiveness input (the post without its top-k tokens) or on the sufficiency input (those tokens alone)."""
    predicted = record["classification"]
    return {name: record["classification_scores"][predicted] - record[f"{name}_classification_scores"][predicted]
            for name in FAITHFULNESS}


def eraser_faithfulness(records: Sequence[dict]) -> dict[str, float]:
    """ERASER's ``comprehensiveness`` and ``sufficiency`` of explanation ``records`` (``explain.explanation_records``).

    As ``score_classifications`` of the ERASER ``metrics.py`` computes them (L297-306): the mean over the records of
    their ``faithfulness_drops``. No human rationale is read. Raises ``ValueError`` when ``records`` is empty.
    """
    if not records:
        raise ValueError("no explanation record to average")
    drops = [faithfulness_drops(record) for record in records]
    return {name: float(np.average([drop[name] for drop in drops])) for name in FAITHFULNESS}


def without_empty(records: Sequence[dict], empty_post_ids: Collection[str]) -> dict[str, float] | None:
    """``eraser_faithfulness`` of the ``records`` whose post is not in ``empty_post_ids`` (the posts whose
    comprehensiveness or sufficiency input was empty: ``explain.explanation_records``' statistics); the mean of every
    record when none is empty, None when no record is left."""
    empty = set(empty_post_ids)
    kept = [record for record in records if record["annotation_id"] not in empty]
    return eraser_faithfulness(kept) if kept else None


def cross_evaluate(run_dir: Path) -> dict:
    """Score the finished run in ``run_dir`` on Davidson's test split; write ``CROSS_FILE`` and ``CROSS_PREDICTIONS``.

    The model and the encoding of the tweets are the run's own (module docstring). With ``limit`` (a smoke run) only
    the first ``limit`` test tweets are scored, as ``train.prepare`` cuts every split. Class probabilities are the
    softmax of the logits, as the run's test split was scored (``train.evaluate``).

    ``CROSS_PREDICTIONS`` holds a line per tweet, in the cache's order, as ``test_predictions.jsonl`` does: ``post_id``,
    ``label`` (the class index in the model's ``LABELS``) and ``probs``. For a 3-class model, the line of a tweet not
    labelled normal (whose explanation the faithfulness averages) also holds its ``comprehensiveness_drop`` and
    ``sufficiency_drop`` (``faithfulness_drops``, full precision), ``empty_contrast`` (its comprehensiveness or
    sufficiency input was empty) and ``nan_guarded`` (the NaN guard replaced one of its probability rows), so that the
    faithfulness of a run whose model is gone can still be resampled tweet by tweet. ``CROSS_FILE``, also returned,
    holds:

    - ``run_id``; ``trained_on`` (the run's ``dataset``); ``note`` (``NOTE``); ``data``, the SHA-256 of the Davidson
      CSV (``source_sha256``), of its ``divisions.json`` and of the cache read, with its ``token_mode`` and
      ``dataset``, and for a word model ``vocab``, where its vocabulary was rebuilt from: the ``cache_sha256`` and
      ``dataset`` of the training cache and the vocabulary's ``size``; ``env`` (as a ``result.json`` records it:
      versions, device, code, and for a fine-tuned BERT the ``bert_revision`` it was loaded at); ``n_test``, the
      tweets scored;
    - ``three_class`` (3-class models): ``classes`` (``LABELS[3]``, the order of the confusion matrix),
      ``performance`` (``performance.performance``; confusion matrix as nested lists, rows true, columns predicted),
      ``ci`` (95% bootstrap CIs of acc, macro-F1 and AUROC, ``performance.performance_ci``) and ``per_class``
      (precision, recall, F1 and support of each class, the predicted class being the argmax);
    - ``binary``, toxic against non-toxic: ``classes`` (``LABELS[2]``), ``p_toxic``, ``performance`` and ``ci``.
      ``p_toxic`` names the toxic probability: ``p_hatespeech + p_offensive`` for a 3-class model (whose non-toxic
      probability is ``p_normal``), ``model`` for a 2-class model;
    - ``faithfulness`` (3-class models), on the tweets not labelled normal: ``comprehensiveness`` and ``sufficiency``
      (``eraser_faithfulness`` of their records, the run's top 5 [Attn] tokens), the record statistics ``n_posts``,
      ``n_empty_contrast`` and ``n_nan_guarded``, and ``without_empty``, the two means over the tweets whose contrast
      inputs are not empty (``without_empty``: the means themselves when none is, None when every one is). Nothing
      per tweet: ``hx crosseval`` prints this block;
    - ``oov_rate`` (word models): the share of the tweets' tokens outside the run's vocabulary (encoded as ``unk``).

    Everything is computed before anything is written. Then an earlier ``CROSS_FILE`` is removed, so that it never
    sits beside other predictions, and ``CROSS_PREDICTIONS`` and, last, ``CROSS_FILE`` are written atomically with
    ``\\n`` line ends. Raises ``FileNotFoundError`` when ``run_dir`` holds no ``result.json`` or the Davidson cache is
    missing, ``ValueError`` when the BERT cache was cut with another tokenizer than the run's ``bert_name``, the cache
    holds no test tweet, or a word model's vocabulary is not the run's: rebuilt from another cache than its
    ``result.json`` names (``train.check_run_cache``), or giving its own test split other scores than ``result.json``
    (``VOCABULARY_CHECK``, within ``VOCABULARY_TOLERANCE``; a run cut by ``limit`` against its limited test split).
    """
    from hxrepro import train  # here, not at the top: train imports CROSS_FILE and CROSS_PREDICTIONS from this module

    run_dir = Path(run_dir)
    result_path = run_dir / train.RESULT_FILE
    if not result_path.is_file():
        raise FileNotFoundError(f"{result_path} not found; cross-dataset evaluation needs a finished run")
    result = json.loads(result_path.read_text(encoding="utf8"))
    cfg = TrainConfig(**result["config"])
    token_mode = "bert" if cfg.model == "bert" else "word"
    posts, report = _davidson_test(token_mode, cfg.limit)
    if token_mode == "bert":
        train._check_cache_tokenizer(report, cfg)
    prepared = vocab = None
    if token_mode == "word":  # the run's own vocabulary, from its training data
        prepared = train.prepare(cfg)
        train.check_run_cache(result, prepared)
        vocab = prepared.vocab
    examples = make_examples(posts, cfg.num_classes, "faithful", token_mode, vocab, tau=1.0)  # never needs rationales
    device = train.resolve_device(cfg.device)
    if cfg.variant == R0_VARIANT:
        from hxrepro import r0_checkpoint  # imports transformers

        model = r0_checkpoint.HFBertAdapter(r0_checkpoint.load()[0]).to(device)
    else:
        model = build_model(cfg, None if vocab is None else vocab.embeddings).to(device)
        model.load_state_dict(torch.load(run_dir / train.MODEL_FILE, map_location=device))
    if prepared is not None:
        own = train.evaluate(model, prepared.loaders["test"], cfg.num_classes, device)
        _check_vocabulary(own.metrics, result.get("test", {}), cfg.run_id)
    test = train.evaluate(model, make_loader(examples, cfg.batch_size, cfg.max_length), cfg.num_classes, device)

    data = {"source_sha256": report["source_sha256"], "divisions_sha256": report["divisions_sha256"],
            "cache_sha256": report["cache_sha256"], "token_mode": token_mode, "dataset": "davidson"}
    if prepared is not None:
        data["vocab"] = {"cache_sha256": prepared.data_provenance["cache_sha256"], "dataset": cfg.dataset,
                         "size": len(vocab.stoi)}
    scores = {
        "run_id": cfg.run_id,
        "trained_on": cfg.dataset,
        "note": NOTE,
        "data": data,
        "env": train._environment(device, None if cfg.variant == R0_VARIANT else cfg),
        "n_test": len(examples),
    }
    per_tweet: dict[str, dict] = {}  # the explained tweets' drops and flags, added to their prediction lines
    if cfg.num_classes == 3:
        scores["three_class"] = {**_scored(test.labels, test.probs, 3), "per_class": _per_class(test.labels, test.probs)}
        scores["binary"] = _scored(*_merged_binary(test.labels, test.probs), 2, p_toxic="p_hatespeech + p_offensive")
        normal = LABELS[3].index("normal")
        records, stats = explain.explanation_records(model, cfg, [e for e in examples if e.label != normal])
        scores["faithfulness"] = {**eraser_faithfulness(records),
                                  **{key: stats[key] for key in ("n_posts", "n_empty_contrast", "n_nan_guarded")},
                                  "without_empty": without_empty(records, stats["empty_post_ids"])}
        empty, guarded = set(stats["empty_post_ids"]), set(stats["nan_guarded_post_ids"])
        for record in records:
            post_id = record["annotation_id"]
            per_tweet[post_id] = {**{f"{name}_drop": drop for name, drop in faithfulness_drops(record).items()},
                                  "empty_contrast": post_id in empty, "nan_guarded": post_id in guarded}
    else:
        scores["binary"] = _scored(test.labels, test.probs, 2, p_toxic="model")
    if vocab is not None:
        tokens = [token for post in posts for token in post.tokens]
        scores["oov_rate"] = sum(token not in vocab.stoi for token in tokens) / len(tokens)

    (run_dir / CROSS_FILE).unlink(missing_ok=True)
    lines = "".join(json.dumps({"post_id": pid, "label": label, "probs": [float(p) for p in row],
                                **per_tweet.get(pid, {})}) + "\n"
                    for pid, label, row in zip(test.post_ids, test.labels, test.probs))
    paths.write_atomic(run_dir / CROSS_PREDICTIONS, lines.encode("utf8"))
    paths.write_atomic(run_dir / CROSS_FILE, (json.dumps(scores, indent=2) + "\n").encode("utf8"))
    return scores


def _check_vocabulary(own: Mapping[str, float], recorded: Mapping, run_id: str) -> None:
    """Raise ``ValueError`` unless the metrics ``own`` of a word model's own test split, encoded with the rebuilt
    vocabulary, give the ``VOCABULARY_CHECK`` scores of its ``result.json`` (``recorded``, its ``test`` block) within
    ``VOCABULARY_TOLERANCE``; a score ``result.json`` lacks differs."""
    def same(name: str) -> bool:
        value = recorded.get(name)
        return isinstance(value, (int, float)) and math.isclose(own[name], value, rel_tol=0.0,
                                                                abs_tol=VOCABULARY_TOLERANCE)

    differ = [name for name in VOCABULARY_CHECK if not same(name)]
    if differ:
        details = ", ".join(f"{name} {recorded.get(name)!r} in result.json, {own[name]!r} now" for name in differ)
        raise ValueError(f"the rebuilt vocabulary does not reproduce the run's test scores ({run_id}: {details}): the "
                         "word cache or the vocabulary code changed since the run was trained, so its words would map "
                         "to other rows of model.pt; restore the run's cache or train the run again")


def _davidson_test(token_mode: str, limit: int | None) -> tuple[list[AlignedPost], dict]:
    """The Davidson test tweets of ``token_mode``'s cache, in its order (the first ``limit`` when set), and the
    cache's report."""
    cache = davidson.load_cache(token_mode)  # first: a missing cache names davidson.build_command() too
    report_path = davidson._report_path(token_mode)
    if not report_path.exists():
        raise FileNotFoundError(f"{report_path} not found; run `{davidson.build_command()}`")
    posts = [post for post in cache.values() if post.split == "test"]
    if limit is not None:
        posts = posts[:limit]
    if not posts:
        raise ValueError(f"{davidson.cache_path(token_mode)} holds no test tweet to score")
    return posts, json.loads(report_path.read_text(encoding="utf8"))


def _scored(labels: Sequence[int], probs: np.ndarray, num_classes: int, **described) -> dict:
    """``classes``, then ``described``, then the ``performance`` of ``probs`` (confusion matrix as nested lists)
    and its ``ci`` (``performance_ci``)."""
    metrics = performance(labels, probs, num_classes)
    metrics["confusion"] = metrics["confusion"].tolist()
    return {"classes": list(LABELS[num_classes]), **described, "performance": metrics,
            "ci": performance_ci(labels, probs)}


def _per_class(labels: Sequence[int], probs: np.ndarray) -> dict[str, dict]:
    """Precision, recall, F1 and support of each class of ``LABELS[3]``, the predicted class being the argmax."""
    names = LABELS[3]
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, np.asarray(probs).argmax(axis=1), labels=list(range(len(names))), zero_division=0)
    return {name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                   "support": int(support[i])} for i, name in enumerate(names)}


def _merged_binary(labels: Sequence[int], probs: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Labels and probabilities ``[N, 2]`` (columns ``LABELS[2]``) of toxic against non-toxic, from a 3-class model's.

    Each class goes to its two-class label (``davidson.LABEL2``, the map that gives every post its ``label2``), so
    p_toxic = p_hatespeech + p_offensive and p_non-toxic = p_normal.
    """
    to_binary = [LABELS[2].index(davidson.LABEL2[name]) for name in LABELS[3]]
    merged = np.zeros((len(probs), len(LABELS[2])))
    for column, binary_column in enumerate(to_binary):
        merged[:, binary_column] += probs[:, column]
    return [to_binary[label] for label in labels], merged
