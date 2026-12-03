"""Training loop with model selection on the validation split only (spec section 5.4).

Port of ``train_model`` (``manual_training_inference.py`` L195-414): AdamW (``eps`` 1e-8, no weight
decay), gradient norm clipped to 1.0 for every model, a linear schedule with 10% warmup for BERT,
and after every epoch a pass over val; the state with the best val macro-F1 is kept (strictly
greater, so of equal scores the first wins). Deliberate differences from the original:

- the seed is set right before the model is built, so it also fixes the initial weights (the
  original seeds only after building the model and the optimiser);
- test is scored once, at the end, with the kept state (the original scores test after every
  epoch and reports the epoch chosen on val: the same numbers, without looking at test early);
- ``balanced`` class weights come from the train split (``class_weights: test`` gives the
  original's weights from the test split); the train split is not re-scored after every epoch;
- training batches are shuffled by a generator seeded with ``cfg.seed``, and the 2-class AUROC is
  computed (the original reports 0).

``run`` writes ``model.pt`` (the kept state dict), ``test_predictions.jsonl`` and, last and
atomically, ``result.json`` into the run directory, and removes the files derived there from an
earlier model (explanations, the normal posts' attention, ERASER and bias scores, the Davidson evaluation).
"""
from __future__ import annotations

import json
import logging
import math
import os
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from hxrepro import paths, provenance
from hxrepro.config import TrainConfig
from hxrepro.data import align, davidson, glove
from hxrepro.data.batching import Example, make_examples, make_loader
from hxrepro.data.vocab import Vocab, build_vocab
from hxrepro.evaluate.bias import BIAS_FILE
from hxrepro.evaluate.crossdata import CROSS_FILE, CROSS_PREDICTIONS
from hxrepro.evaluate.eraser import EXPLANATIONS_FILE, SCORES_FILE
from hxrepro.evaluate.explain import NORMAL_ATTENTION_FILE
from hxrepro.evaluate.performance import performance, performance_ci, softmax_np
from hxrepro.losses import total_loss
from hxrepro.models.factory import bert_revision, build_model

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
ADAM_EPS = 1e-8
GRAD_CLIP_NORM = 1.0
RESULT_FILE = "result.json"
PREDICTIONS_FILE = "test_predictions.jsonl"
MODEL_FILE = "model.pt"
COLAB_LOG = "colab.log"  # what the Colab notebook printed while it made a GPU run (scripts/colab_gpu.py)
# What hx explain, hx bias and hx crosseval write from a run's model, and the Colab log of its making: stale once the
# run is trained again.
DERIVED_FILES = (EXPLANATIONS_FILE, NORMAL_ATTENTION_FILE, SCORES_FILE, BIAS_FILE, CROSS_FILE, CROSS_PREDICTIONS,
                 COLAB_LOG)


@dataclass
class PreparedData:
    """Model inputs of one configuration.

    ``examples`` and ``loaders`` per split (``train``, ``val``, ``test``), in dataset order; the
    train loader reshuffles every epoch. ``vocab`` belongs to the word-level models (``None`` for
    BERT). ``data_provenance`` names the data read: for HateXplain ``dataset_sha256`` and
    ``divisions_sha256``, the SHA-256 of the ``dataset.json`` and ``post_id_divisions.json`` the aligned cache
    was built from; for Davidson ``source_sha256`` (the CSV) and ``divisions_sha256`` (its ``divisions.json``);
    for both ``cache_sha256``, the SHA-256 of that cache's content (from its report), ``token_mode``
    (``word`` or ``bert``), the cache read, and ``dataset``.
    """

    examples: dict[str, list[Example]]
    loaders: dict[str, DataLoader]
    vocab: Vocab | None
    data_provenance: dict[str, str]


@dataclass
class Evaluation:
    """One pass over a split: ``performance`` metrics (confusion matrix as nested lists) and, per
    post in loader order, its ``post_id``, true class index and class probabilities ``[N, C]``."""

    metrics: dict
    post_ids: list[str]
    labels: list[int]
    probs: np.ndarray


def _check_cache_tokenizer(report: dict, cfg: TrainConfig) -> None:
    """Raise ``ValueError`` naming both tokenizers unless the BERT cache was cut with ``cfg.bert_name``'s (a report
    that records no tokenizer is refused, naming the configured one), and naming both revisions when the cache's report
    records the tokenizer's revision (reports written since it was pinned) and that is not the revision BERT is loaded
    at (``bert_revision``)."""
    if report.get("tokenizer") is None:
        raise ValueError(f"the report of the BERT cache records no tokenizer, so it cannot show that the cache was cut "
                         f"by the tokenizer of the configuration's bert_name={cfg.bert_name!r}; rebuild the cache")
    if report["tokenizer"] != cfg.bert_name:
        raise ValueError(f"the BERT cache was built with the tokenizer {report['tokenizer']!r}, but the "
                         f"configuration uses bert_name={cfg.bert_name!r}; rebuild the cache or change bert_name")
    if "tokenizer_revision" in report and report["tokenizer_revision"] != bert_revision(cfg):
        raise ValueError(f"the BERT cache was cut by the tokenizer of {cfg.bert_name} at revision "
                         f"{report['tokenizer_revision']}, but this configuration loads {cfg.bert_name} at revision "
                         f"{bert_revision(cfg)}; rebuild the cache with this code")


def prepare(cfg: TrainConfig, vectors: Mapping[str, np.ndarray] | None = None) -> PreparedData:
    """Examples and loaders of every split for ``cfg``, read from the aligned cache.

    BERT reads the WordPiece cache, the other models the word cache; their vocabulary comes from
    the train split in dataset order (as in the original) and ``vectors``, by default the cached
    GloVe subset of the training words (``glove.cached_subset``). Ground-truth attention follows
    ``cfg.mode`` and ``cfg.tau`` (in both modes), the embedding matrix ``cfg.mode``. ``cfg.dataset``
    ``davidson`` reads the Davidson caches (``davidson.load_cache``) instead; its posts have no rationales
    and its runs no attention supervision, so its ground truth is the faithful-mode one (never fails) and
    its BERT cache is checked against ``cfg.bert_name`` as HateXplain's is. With
    ``cfg.limit`` every split keeps its first ``limit`` posts, and the vocabulary comes from the
    training posts kept.
    """
    token_mode = "bert" if cfg.model == "bert" else "word"
    if cfg.dataset == "davidson":
        cache = davidson.load_cache(token_mode)  # first: a missing cache names the same command
        report_path = davidson._report_path(token_mode)
        hint = davidson.build_command()  # the safe rebuild: the HateXplain caches already there are kept
    else:
        cache = align.load_cache(token_mode)  # first: a missing cache says "run `hx data`"
        # the report, written next to the cache by build_cache (or installed with it), names its inputs and content
        report_path = paths.cache_dir() / f"aligned_{token_mode}.report.json"
        hint = "hx data"
    if not report_path.exists():
        raise FileNotFoundError(f"{report_path} not found; run `{hint}`")
    report = json.loads(report_path.read_text(encoding="utf8"))
    if token_mode == "bert":
        _check_cache_tokenizer(report, cfg)
    posts: dict[str, list[align.AlignedPost]] = {split: [] for split in SPLITS}
    for post in cache.values():
        if post.split in posts:
            posts[post.split].append(post)
    if cfg.limit is not None:
        posts = {split: kept[: cfg.limit] for split, kept in posts.items()}
    vocab = None
    if token_mode == "word":
        train_tokens = [post.tokens for post in posts["train"]]
        if vectors is None:
            vectors = glove.cached_subset({word for tokens in train_tokens for word in tokens})
        vocab = build_vocab(train_tokens, vectors, cfg.mode)
    gt_mode, gt_tau = (cfg.mode, cfg.tau) if cfg.dataset == "hatexplain" else ("faithful", 1.0)
    examples = {
        split: make_examples(kept, cfg.num_classes, gt_mode, token_mode, vocab, tau=gt_tau,
                             max_length=cfg.max_length)
        for split, kept in posts.items()
    }
    loaders = {
        split: make_loader(ex, cfg.batch_size, cfg.max_length, shuffle=split == "train", seed=cfg.seed)
        for split, ex in examples.items()
    }
    if cfg.dataset == "davidson":
        data_provenance = {"source_sha256": report["source_sha256"], "divisions_sha256": report["divisions_sha256"]}
    else:
        hashes = report["data_sha256"]
        data_provenance = {"dataset_sha256": hashes["dataset.json"],
                           "divisions_sha256": hashes["post_id_divisions.json"]}
    data_provenance |= {"cache_sha256": report["cache_sha256"], "token_mode": token_mode, "dataset": cfg.dataset}
    return PreparedData(examples, loaders, vocab, data_provenance)


def check_run_cache(result: Mapping, data: PreparedData) -> None:
    """Raise ``ValueError`` when the run whose ``result.json`` is ``result`` was trained on another cache than the one
    ``data`` was prepared from now (their ``cache_sha256`` differ): its inputs, and a word model's vocabulary, which maps
    each word to a row of ``model.pt``, would not be rebuilt as they were. A ``result.json`` that records no
    ``cache_sha256`` (written before runs recorded it, as R1's) has nothing to compare."""
    recorded = result.get("data", {}).get("cache_sha256")
    now = data.data_provenance["cache_sha256"]
    if recorded is not None and recorded != now:
        raise ValueError(f"run {result.get('run_id')} was trained on the {data.data_provenance['dataset']} "
                         f"{data.data_provenance['token_mode']} cache of cache_sha256 {recorded} (its result.json), but "
                         f"the cache now has cache_sha256 {now}: its inputs and vocabulary cannot be rebuilt from it; "
                         "restore the run's cache or train the run again")


def class_weight_vector(labels: Sequence[int], num_classes: int, source: str) -> list[float] | None:
    """``balanced`` class weights ``n / (K * n_k)`` of ``labels``; ``None`` when ``source`` is ``"none"``.

    ``source`` names the split ``labels`` come from: ``"train"``, or ``"test"`` as in the original
    code (``compute_class_weight('balanced', ...)`` over the test labels).
    """
    if source == "none":
        return None
    if source not in ("train", "test"):
        raise ValueError(f"source must be 'train', 'test' or 'none', got {source!r}")
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)
    if len(counts) > num_classes:
        raise ValueError(f"labels must be below num_classes={num_classes}")
    for k, n_k in enumerate(counts):
        if n_k == 0:
            raise ValueError(f"class {k} has no example in the {source} labels")
    return [len(labels) / (num_classes * int(n_k)) for n_k in counts]


def select_best(val_scores: Sequence[float]) -> int:
    """Index of the epoch to keep: the epoch with the highest val macro-F1; ties keep the earliest
    (a later epoch must be strictly better to replace it).

    Like the original's ``if val_fscore > best_val_fscore``.
    """
    if len(val_scores) == 0:
        raise ValueError("no validation scores to select from")
    best = 0
    for i, score in enumerate(val_scores):
        if score > val_scores[best]:
            best = i
    return best


def seed_everything(seed: int) -> None:
    """Seed ``random``, NumPy and PyTorch and switch PyTorch to deterministic algorithms (process-wide).

    ``warn_only``: an operation without a deterministic version warns instead of failing. cuBLAS is
    deterministic on CUDA only with ``CUBLAS_WORKSPACE_CONFIG``, set here unless already set (it has
    no effect once CUDA has been used in the process).
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(name: str) -> torch.device:
    """``"auto"`` is CUDA when available, else CPU; any other name goes to ``torch.device``."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, num_classes: int, device: torch.device) -> Evaluation:
    """Class probabilities (softmax of the logits) and ``performance`` metrics over ``loader``."""
    model.eval()
    post_ids: list[str] = []
    labels: list[int] = []
    logits = []
    for batch in loader:
        out = model(batch["input_ids"].to(device), batch["mask"].to(device))
        logits.append(out.logits.float().cpu().numpy())
        labels += batch["labels"].tolist()
        post_ids += batch["post_ids"]
    probs = softmax_np(np.concatenate(logits))
    metrics = performance(labels, probs, num_classes)
    metrics["confusion"] = metrics["confusion"].tolist()
    return Evaluation(metrics, post_ids, labels, probs)


def run(cfg: TrainConfig, out_dir: Path, *, vectors: Mapping[str, np.ndarray] | None = None) -> dict:
    """Train ``cfg``, keep the epoch chosen on val, score test once and write the run artifacts.

    ``vectors`` replaces the cached GloVe subset (see ``prepare``). Returns what ``result.json``
    holds: ``run_id``; ``config``; ``env`` (``_environment``: library versions, CUDA, ``device``,
    ``hardware`` = CPU or GPU name, torch's thread count, ``code`` = ``provenance.code_version``, and for
    BERT loaded at a pinned revision its ``bert_revision``); ``data``
    (``PreparedData.data_provenance``: SHA-256 of the data files and of the aligned cache); ``epochs``,
    numbered from 1, each with the mean training loss ``train_loss``, its classification part
    ``train_loss_cls`` and unweighted attention part ``train_loss_att`` (so ``train_loss`` = ``train_loss_cls``
    + ``att_lambda`` x ``train_loss_att``), and the val metrics; ``best_epoch``, the number
    of the kept epoch; ``test``, the metrics of its state; ``test_ci``, bootstrap CIs of its test
    accuracy, macro-F1 and AUROC (``performance_ci``); ``test_probs_path``, the predictions file
    relative to ``out_dir``; ``seconds``. Sets the seeds and deterministic mode (``seed_everything``).

    An epoch whose mean training loss (or one of its parts) is not finite raises ``FloatingPointError``
    before its model is scored: a diverged run writes nothing.
    """
    start = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.device)
    data = prepare(cfg, vectors)
    seed_everything(cfg.seed)  # before the model is built, unlike the original (see module docstring)
    model = build_model(cfg, None if data.vocab is None else data.vocab.embeddings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, eps=ADAM_EPS, weight_decay=0.0)
    scheduler = None
    if cfg.model == "bert":
        paths.ensure_hf_home()  # before transformers is imported
        # transformers.get_linear_schedule_with_warmup, imported from the module that defines it
        from transformers.optimization import get_linear_schedule_with_warmup

        total_steps = len(data.loaders["train"]) * cfg.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(total_steps / 10), num_training_steps=total_steps)
    weight_labels = [] if cfg.class_weights == "none" else [e.label for e in data.examples[cfg.class_weights]]
    weights = class_weight_vector(weight_labels, cfg.num_classes, cfg.class_weights)
    class_weights = None if weights is None else torch.tensor(weights, dtype=torch.float32, device=device)

    epochs: list[dict] = []
    val_scores: list[float] = []
    best_state: dict[str, torch.Tensor] = {}
    for epoch in range(1, cfg.epochs + 1):
        losses = _train_epoch(model, data.loaders["train"], optimizer, scheduler, cfg, class_weights, device)
        if not all(math.isfinite(value) for value in losses.values()):
            raise FloatingPointError(
                f"{cfg.run_id}: epoch {epoch} ended with a non-finite training loss (total {losses['total']}, "
                f"classification {losses['cls']}, attention {losses['att']}); the run is stopped, nothing is written")
        val = evaluate(model, data.loaders["val"], cfg.num_classes, device)
        epochs.append({"epoch": epoch, "train_loss": losses["total"], "train_loss_cls": losses["cls"],
                       "train_loss_att": losses["att"], "val": val.metrics})
        val_scores.append(val.metrics["macro_f1"])
        if select_best(val_scores) == len(val_scores) - 1:
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        log.info("%s epoch %d/%d: train loss %.4f, val macro-F1 %.4f",
                 cfg.run_id, epoch, cfg.epochs, losses["total"], val.metrics["macro_f1"])
    best_epoch = select_best(val_scores) + 1
    model.load_state_dict(best_state)
    test = evaluate(model, data.loaders["test"], cfg.num_classes, device)  # the only pass over test
    log.info("%s: kept epoch %d, test macro-F1 %.4f", cfg.run_id, best_epoch, test.metrics["macro_f1"])

    result = {
        "run_id": cfg.run_id,
        "config": asdict(cfg),
        "env": _environment(device, cfg),
        "data": data.data_provenance,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "test": test.metrics,
        "test_ci": performance_ci(test.labels, test.probs),
        "test_probs_path": PREDICTIONS_FILE,
        "seconds": round(time.perf_counter() - start, 1),
    }
    _write_artifacts(out_dir, best_state, test, result)
    return result


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    cfg: TrainConfig,
    class_weights: torch.Tensor | None,
    device: torch.device,
) -> dict[str, float]:
    """One pass over ``loader``; returns the mean batch loss ``total`` (the original's ``avg_train_loss``)
    and the means of its parts (``total_loss``): ``cls``, the classification loss, and ``att``, the
    attention loss before ``att_lambda`` (0 without attention supervision)."""
    model.train()
    sums = {"total": 0.0, "cls": 0.0, "att": 0.0}
    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        optimizer.zero_grad()
        loss, parts = total_loss(model(batch["input_ids"], batch["mask"]), batch, cfg, class_weights)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        for name in sums:
            sums[name] += parts[name]
    return {name: value / len(loader) for name, value in sums.items()}


def remove_run_results(out_dir: Path) -> None:
    """Remove ``result.json`` and the files derived from its model (``DERIVED_FILES``) from ``out_dir``.

    Called right before new run files are written there: ``result.json`` marks a finished run, so
    without it the directory never passes for finished while old and new files sit side by side.
    """
    for name in (RESULT_FILE, *DERIVED_FILES):
        (Path(out_dir) / name).unlink(missing_ok=True)


def _write_artifacts(out_dir: Path, state: dict, test: Evaluation, result: dict) -> None:
    """``model.pt``, ``test_predictions.jsonl`` and, last, ``result.json``, each written atomically,
    after the results of an earlier model are removed (``remove_run_results``)."""
    remove_run_results(out_dir)
    paths.write_atomic_with(out_dir / MODEL_FILE, lambda tmp: torch.save(state, tmp))
    lines = "".join(
        json.dumps({"post_id": pid, "label": label, "probs": [float(p) for p in row]}) + "\n"
        for pid, label, row in zip(test.post_ids, test.labels, test.probs)
    )
    paths.write_atomic_with(out_dir / PREDICTIONS_FILE, lambda tmp: tmp.write_text(lines, encoding="utf8", newline="\n"))
    text = json.dumps(result, indent=2) + "\n"
    paths.write_atomic_with(out_dir / RESULT_FILE, lambda tmp: tmp.write_text(text, encoding="utf8", newline="\n"))


def _environment(device: torch.device, cfg: TrainConfig | None = None) -> dict:
    """What a ``result.json`` (and an evaluation file) records of where it was computed: the versions of Python, torch,
    transformers, numpy, scipy, scikit-learn (ERASER's AUPRC and every metric) and pandas, torch's CUDA version (None
    in a CPU build), the device, the hardware (CPU or GPU name), torch's intra-op thread count (on CPU the numbers
    depend on it) and the code version. With ``cfg``, the configuration of a model ``build_model`` loaded, also
    ``bert_revision`` when BERT was loaded at a pinned revision (``factory.bert_revision``)."""
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "scikit_learn": version("scikit-learn"),
        "pandas": version("pandas"),
        "cuda": torch.version.cuda,
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else _cpu_name(),
        "torch_threads": torch.get_num_threads(),
        "code": provenance.code_version(),
    }
    revision = None if cfg is None else bert_revision(cfg)
    if revision is not None:
        env["bert_revision"] = revision
    return env


def _cpu_name() -> str:
    """The CPU's model name where the OS reports it, else ``platform.processor()``."""
    try:
        if sys.platform == "win32":
            import winreg

            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
                return str(winreg.QueryValueEx(handle, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text(encoding="utf8").splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()
