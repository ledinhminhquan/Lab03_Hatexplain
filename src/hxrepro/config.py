"""Training configuration: one YAML file per model variant (``configs/``) plus keyword overrides."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal, get_args, get_origin, get_type_hints

import yaml

# The attention loss each mode trains with when ``att_loss`` is ``auto`` (``TrainConfig.attention_loss_kind``).
DEFAULT_ATTENTION_LOSS = {"faithful": "faithful", "paper": "ce"}
# Suffix that ``TrainConfig.run_id`` appends, from its value, for each setting a run does not take from the plan;
# a faithful loss in paper mode is "_attfaithful", as "_faithful" would read as the mode.
_RUN_ID_SUFFIX = {"limit": "_lim{}".format, "epochs": "_ep{}".format, "mode": "_{}".format,
                  "att_loss": {"ce": "_ce", "faithful": "_attfaithful"}.__getitem__,
                  "tau": "_tau{:g}".format, "class_weights": "_cw{}".format, "dataset": "_{}".format}


def planned_class_weights(variant: str) -> str:
    """Class weights the plan trains ``variant`` with, by the original's ``auto_weights`` rule: none for plain
    BERT (its ``best_model_json`` has ``auto_weights`` False), ``balanced`` weights from train for every other
    variant."""
    return "none" if variant == "bert" else "train"


@dataclass(kw_only=True)
class TrainConfig:
    """Everything one training run depends on.

    The YAML files set the architecture and optimiser values of the original
    ``best_model_json/*.json``; every other field keeps its default here (``faithful`` mode,
    3 classes, 5 epochs, 128 tokens, seed 42). ``att_loss`` is the attention loss of each supervised
    head (``attention_loss_kind``): ``faithful``, the original's log-softmax of the attention, or ``ce``,
    the true cross entropy; ``auto`` takes the loss of ``mode``. ``tau`` (> 0) is the temperature of the
    ground-truth softmax: ``paper`` mode divides the mean of the real rationale masks by it (spec section
    5.3: chosen on val), ``faithful`` mode the mean of the three padded masks (``variance = 1 / tau``,
    which every ``best_model_json`` sets to 5 but the original code never applies; 1 reproduces the
    original). ``att_lambda`` other than 0, ``att_loss`` other than ``auto`` and a faithful-mode ``tau``
    other than 1 need ``train_att``, and ``train_att`` needs ``att_lambda`` other than 0 (with 0 the run
    would take the ablation's run id). The numbers are bounded: ``att_lambda`` finite and >= 0,
    ``epochs``, ``batch_size`` and a ``limit`` >= 1, ``max_length`` >= 2 and ``0 <= seed < 2**32``;
    ``ValueError`` names a setting out of its bounds. ``class_weights`` names the split the
    ``balanced`` class weights are computed from (``test`` is what the original code does) or ``none``.
    ``device="auto"`` picks CUDA when available. ``dataset`` names the data trained and tested on;
    Davidson has no rationales, so it needs ``train_att`` False. ``limit`` keeps only the first
    ``limit`` posts of every split (smoke tests).
    """

    variant: str
    model: Literal["birnn", "birnn_attn", "cnn_gru", "bert"]
    num_classes: int = 3
    mode: Literal["faithful", "paper"] = "faithful"
    att_loss: Literal["auto", "faithful", "ce"] = "auto"
    tau: float = 1.0
    train_att: bool = False
    att_lambda: float = 0.0
    learning_rate: float
    batch_size: int
    epochs: int = 5
    max_length: int = 128
    seed: int = 42
    hidden_size: int | None = None
    seq_model: str = "lstm"
    drop_embed: float = 0.0
    drop_fc: float = 0.0
    drop_hidden: float = 0.0
    train_embed: bool = False
    dropout_bert: float = 0.1
    bert_name: str = "google-bert/bert-base-uncased"  # the files of "bert-base-uncased", as cached
    num_supervised_heads: int = 6
    supervised_layer_pos: int = 11
    class_weights: Literal["train", "test", "none"] = "train"
    dataset: Literal["hatexplain", "davidson"] = "hatexplain"
    device: str = "auto"
    limit: int | None = None

    def __post_init__(self) -> None:
        hints = get_type_hints(type(self))
        for f in fields(self):
            value, hint = getattr(self, f.name), hints[f.name]
            if hint is float:
                # YAML gives 100 for 100.0, and PyYAML reads an exponent without a dot (1e-3) as a string
                setattr(self, f.name, float(value))
            elif get_origin(hint) is Literal and value not in get_args(hint):
                raise ValueError(f"{f.name} must be one of {get_args(hint)}, got {value!r}")
        if not self.tau > 0:  # also rejects NaN
            raise ValueError(f"tau must be > 0, got {self.tau!r}")
        if not (math.isfinite(self.att_lambda) and self.att_lambda >= 0):
            raise ValueError(f"att_lambda must be a finite number >= 0, got {self.att_lambda!r}")
        for name, least in (("epochs", 1), ("batch_size", 1), ("max_length", 2)):  # max_length: [CLS] and [SEP]
            if getattr(self, name) < least:
                raise ValueError(f"{name} must be >= {least}, got {getattr(self, name)!r}")
        if self.limit is not None and self.limit < 1:  # a negative limit would cut posts off the end of every split
            raise ValueError(f"limit must be None or >= 1, got {self.limit!r}")
        if not 0 <= self.seed < 2 ** 32:  # the seeds numpy takes
            raise ValueError(f"seed must be >= 0 and < 2**32, got {self.seed!r}")
        if self.dataset == "davidson" and self.train_att:
            raise ValueError("dataset='davidson' cannot have train_att: Davidson has no rationales to supervise "
                             "the attention with")
        if self.att_lambda != 0 and not self.train_att:
            raise ValueError(f"att_lambda={self.att_lambda:g} needs train_att: without attention supervision the "
                             "attention loss is never added, and the run would be named after a weight it does not use")
        if self.att_lambda == 0 and self.train_att:
            raise ValueError("train_att with att_lambda=0 would take the run id of the ablation (train_att false, "
                             "att_lambda 0: the presets ablation_birnn and ablation_bert) with another configuration: "
                             "train the ablation with scripts/run_matrix.py --preset ablation_birnn (or ablation_bert), "
                             "or a YAML with train_att false (hx train has no option for it); else set att_lambda > 0")
        if self.att_loss != "auto" and not self.train_att:
            raise ValueError(f"att_loss={self.att_loss!r} needs train_att: without attention supervision no "
                             "attention loss is computed, and the run would be named after a loss it does not use")
        if self.mode == "faithful" and self.tau != 1 and not self.train_att:
            raise ValueError(f"tau={self.tau:g} needs train_att in faithful mode: only attention supervision uses the "
                             "ground truth it sharpens, and the run would be named after a temperature it does not use")

    @property
    def attention_loss_kind(self) -> Literal["faithful", "ce"]:
        """The attention loss of each supervised head: ``att_loss``, or for ``auto`` the loss of ``mode``
        (``DEFAULT_ATTENTION_LOSS``: ``faithful`` for faithful mode, ``ce`` for paper mode)."""
        return DEFAULT_ATTENTION_LOSS[self.mode] if self.att_loss == "auto" else self.att_loss

    def nondefault_settings(self) -> dict[str, object]:
        """The settings, by field name, in which this run departs from the plan (spec section 6), each with
        its value, in this order: ``limit`` when set, ``epochs`` other than 5, ``mode`` other than
        ``faithful``, ``att_loss`` when ``attention_loss_kind`` (its value here) is not the loss of ``mode``,
        ``tau`` other than 1, ``class_weights`` other than ``planned_class_weights(variant)`` and ``dataset``
        other than ``hatexplain``. Empty for a
        planned run."""
        settings = {"limit": self.limit, "epochs": self.epochs, "mode": self.mode,
                    "att_loss": self.attention_loss_kind, "tau": self.tau, "class_weights": self.class_weights,
                    "dataset": self.dataset}
        planned = {"limit": None, "epochs": 5, "mode": "faithful", "att_loss": DEFAULT_ATTENTION_LOSS[self.mode],
                   "tau": 1.0, "class_weights": planned_class_weights(self.variant),
                   "dataset": "hatexplain"}
        return {name: value for name, value in settings.items() if value != planned[name]}

    @property
    def is_smoke(self) -> bool:
        """A shortened run (``limit`` set or ``epochs`` other than 5), e.g. a smoke test."""
        return bool({"limit", "epochs"} & self.nondefault_settings().keys())

    @property
    def run_id(self) -> str:
        """Name of the run, e.g. ``bert_hatexplain_2c_lam0.001_s43`` for a planned run; every setting in
        ``nondefault_settings`` adds a suffix, in this order: ``_lim{limit}``, ``_ep{epochs}``, ``_paper``,
        ``_ce`` or ``_attfaithful`` (the attention loss), ``_tau{tau}``, ``_cw{class_weights}``, ``_davidson`` (e.g.
        ``birnn_attn_3c_lam0_s42_lim200_ep1``, ``birnn_hatexplain_3c_lam100_s42_ce_tau0.2``), so that a run of
        other settings never takes the directory of a planned run."""
        suffix = "".join(_RUN_ID_SUFFIX[name](value) for name, value in self.nondefault_settings().items())
        return f"{self.variant}_{self.num_classes}c_lam{self.att_lambda:g}_s{self.seed}{suffix}"


def load_config(path: Path, **overrides) -> TrainConfig:
    """``TrainConfig`` from the YAML mapping in ``path``, with ``overrides`` applied on top.

    A key that is not a ``TrainConfig`` field, in the file or in ``overrides``, raises ``ValueError``.
    """
    with open(path, "r", encoding="utf8") as fh:
        values = yaml.safe_load(fh) or {}
    values.update(overrides)
    unknown = sorted(set(values) - {f.name for f in fields(TrainConfig)})
    if unknown:
        raise ValueError(f"unknown config keys {unknown} (config file {path})")
    return TrainConfig(**values)


def config_differences(stored: Mapping, cfg: TrainConfig) -> list[str]:
    """``field=stored value (planned value)`` for every field in which the config ``stored`` (as a ``result.json``
    holds it) differs from ``cfg``; empty when both describe the same run.

    ``device`` is left out: it does not change what a run computes. ``att_loss`` is compared as the loss it stands
    for (``attention_loss_kind``): ``auto`` and the mode's own loss named are one run, with one run id. A field
    missing from ``stored`` (a run written before the field existed) takes its default. When ``stored`` is no
    mapping, or no valid ``TrainConfig``, the one entry says so. ``scripts/run_matrix.py`` and
    ``hxrepro.report.collect`` both compare runs with this.
    """
    if not isinstance(stored, Mapping):
        return ["its result.json holds no config"]
    try:
        held_cfg = TrainConfig(**stored)
    except (TypeError, ValueError) as err:
        return [f"its config is not a valid TrainConfig: {err}"]
    held = {**asdict(held_cfg), "att_loss": held_cfg.attention_loss_kind}
    planned = {**asdict(cfg), "att_loss": cfg.attention_loss_kind}
    return [f"{name}={held[name]!r} (planned {planned[name]!r})" for name in planned
            if name != "device" and held[name] != planned[name]]
