"""R0: score the released BERT-HateXplain checkpoint with the same data and explanation pipeline as our runs.

The checkpoint ``Hate-speech-CNERG/bert-base-uncased-hatexplain`` is a plain ``BertForSequenceClassification``.
``run`` wraps it in :class:`HFBertAdapter` so that ``train.evaluate`` and ``explain.explanation_records``
treat it like ``SupervisedAttentionBert``: performance on the 1,924 test posts, then [Attn] explanations
and ERASER scores on the 1,142 toxic ones. The WordPiece ids come from the aligned BERT cache (the
checkpoint shares the ``bert-base-uncased`` vocabulary), cut and padded at 128 tokens as for our runs.
"""
from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor, nn

from hxrepro import paths
from hxrepro.config import TrainConfig
from hxrepro.data import align
from hxrepro.data.batching import LABELS
from hxrepro.evaluate import eraser, explain
from hxrepro.evaluate.performance import performance_ci
from hxrepro.models import ModelOutput
from hxrepro.train import (PREDICTIONS_FILE, RESULT_FILE, _environment, evaluate, prepare, remove_run_results,
                           resolve_device)

paths.ensure_hf_home()  # before transformers is imported: huggingface_hub reads HF_HOME only once

from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

CHECKPOINT = "Hate-speech-CNERG/bert-base-uncased-hatexplain"
# The repository's main-branch commit used for R0. It holds the weights as pytorch_model.bin only; the
# model.safetensors on refs/pr/3 is a bot's conversion, never loaded here.
CHECKPOINT_REVISION = "e487c81b768c7532bf474bd5e486dedea4cf3848"
CHECKPOINT_FILE = "pytorch_model.bin"


class HFBertAdapter(nn.Module):
    """``model(input_ids, mask) -> ModelOutput`` around a Hugging Face BERT sequence classifier.

    ``attention`` is ``[B, H, T]``: the ``[CLS]`` row of every head in the last layer, as
    ``SupervisedAttentionBert`` returns it for ``supervised_layer_pos`` = 11.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.config = model.config
        self.supervised_layer_pos = model.config.num_hidden_layers - 1

    def forward(self, input_ids: Tensor, mask: Tensor) -> ModelOutput:
        out = self.model(input_ids, attention_mask=mask.long(), output_attentions=True, return_dict=True)
        if not out.attentions or any(a is None for a in out.attentions):
            raise RuntimeError("the checkpoint returned no attention weights; load it with attn_implementation='eager'")
        return ModelOutput(logits=out.logits, attention=out.attentions[-1][:, :, 0, :])


def load(name: str = CHECKPOINT, revision: str | None = CHECKPOINT_REVISION):
    """``(model, tokenizer)`` of a BERT checkpoint at ``revision``, the model read from its
    ``pytorch_model.bin`` with eager attention and ``output_attentions``.

    Raises ``ValueError`` unless ``id2label`` lists ``hatespeech``, ``normal``, ``offensive`` by index
    (spaces ignored, so the checkpoint's ``hate speech`` counts).
    """
    model = AutoModelForSequenceClassification.from_pretrained(
        name, revision=revision, use_safetensors=False, attn_implementation="eager", output_attentions=True)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    labels = [str(model.config.id2label[i]).replace(" ", "") for i in range(model.config.num_labels)]
    if labels != LABELS[3]:
        raise ValueError(f"{name}: id2label by index is {labels}, expected {LABELS[3]}")
    return model, tokenizer


def checkpoint_provenance(model: nn.Module) -> dict[str, str | None]:
    """The released checkpoint's name, the commit its weights were loaded from and their file."""
    return {
        "checkpoint": CHECKPOINT,
        "checkpoint_revision": getattr(model.config, "_commit_hash", None),
        "checkpoint_file": CHECKPOINT_FILE,
    }


def run(out_dir: Path) -> dict:
    """Evaluate the released checkpoint and write ``result.json``, ``explanations_top5.jsonl``,
    ``eraser_scores.json`` (and ``test_predictions.jsonl``) into ``out_dir``.

    Returns what ``result.json`` holds: ``run_id``; ``checkpoint``, ``checkpoint_revision`` and
    ``checkpoint_file`` (``checkpoint_provenance``); ``config``; ``env`` (code version included); ``data``
    (SHA-256 of the data files and of the BERT cache); ``test`` (``performance`` on every test post);
    ``test_ci`` (bootstrap CIs of its accuracy, macro-F1 and AUROC, ``performance_ci``); ``n_toxic_test``;
    ``eraser`` (the ``summarize`` block of the ERASER scores on the toxic test posts) and ``explanation_stats``.
    The results of an earlier evaluation in ``out_dir`` are removed right before the first new file is
    written (``train.remove_run_results``), so they stay whole if the evaluation stops before.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig(variant="bert_hatexplain_released", model="bert", learning_rate=0.0, batch_size=32)
    device = resolve_device(cfg.device)
    model, _ = load()
    adapter = HFBertAdapter(model).to(device)
    data = prepare(cfg)

    test = evaluate(adapter, data.loaders["test"], cfg.num_classes, device)
    toxic = [e for e in data.examples["test"] if e.label != LABELS[3].index("normal")]
    records, stats = explain.explanation_records(adapter, cfg, toxic)
    remove_run_results(out_dir)
    with tempfile.TemporaryDirectory() as tmp:
        eraser.write_ground_truth(list(align.load_cache("bert").values()), Path(tmp))
        scores = eraser.score_explanations(records, stats, Path(tmp), out_dir)

    lines = "".join(
        json.dumps({"post_id": pid, "label": label, "probs": [float(p) for p in row]}) + "\n"
        for pid, label, row in zip(test.post_ids, test.labels, test.probs)
    )
    paths.write_atomic(out_dir / PREDICTIONS_FILE, lines.encode("utf8"))
    result = {
        "run_id": cfg.run_id,
        **checkpoint_provenance(model),
        "config": asdict(cfg),
        "env": _environment(device),
        "data": data.data_provenance,
        "test": test.metrics,
        "test_ci": performance_ci(test.labels, test.probs),
        "n_toxic_test": len(toxic),
        "eraser": scores["summary"],
        "explanation_stats": scores["explanation_stats"],
    }
    paths.write_atomic(out_dir / RESULT_FILE, (json.dumps(result, indent=2) + "\n").encode("utf8"))
    return result
