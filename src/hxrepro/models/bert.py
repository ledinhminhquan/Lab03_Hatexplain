"""BERT classifier that also returns attention: port of ``SC_weighted_BERT`` (``Models/bertModels.py``).

``BertModel`` -> pooled output (``tanh(W h_[CLS])``) -> dropout ``hidden_dropout_prob`` (set to the
config's ``dropout_bert`` when loading) -> ``Linear(hidden_size, C)``. The original's class-weighted
loss and attention loss live in ``hxrepro.losses``.
"""
from __future__ import annotations

from torch import Tensor, nn

from hxrepro import paths
from hxrepro.models import ModelOutput

paths.ensure_hf_home()  # before transformers is imported: huggingface_hub reads HF_HOME only once

from transformers import BertModel, BertPreTrainedModel  # noqa: E402


class SupervisedAttentionBert(BertPreTrainedModel):
    """BERT classifier whose output carries the ``[CLS]`` attention rows of one layer.

    ``ModelOutput.attention`` is ``[B, H, T]``: query position 0 of every head in layer
    ``supervised_layer_pos`` (0-based), the rows the original supervises (``outputs[1][11][:, h, 0, :]``).
    Load with ``from_pretrained(name, num_labels=C, hidden_dropout_prob=dropout_bert,
    attn_implementation="eager", supervised_layer_pos=...)``: other attention implementations
    return no weights, and ``forward`` then raises instead of silently training unsupervised.
    """

    def __init__(self, config, supervised_layer_pos: int = 11):
        super().__init__(config)
        if not 0 <= supervised_layer_pos < config.num_hidden_layers:
            raise ValueError(
                f"supervised_layer_pos must be in [0, {config.num_hidden_layers}), got {supervised_layer_pos}"
            )
        self.supervised_layer_pos = supervised_layer_pos
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids: Tensor, mask: Tensor) -> ModelOutput:
        outputs = self.bert(input_ids, attention_mask=mask.long(), output_attentions=True, return_dict=True)
        attentions = outputs.attentions
        if not attentions or len(attentions) != self.config.num_hidden_layers or any(a is None for a in attentions):
            raise RuntimeError(
                "BERT returned no attention weights (attention implementation "
                f"{getattr(self.config, '_attn_implementation', None)!r}); load it with "
                "attn_implementation='eager' so attention supervision and [Attn] explanations work"
            )
        logits = self.classifier(self.dropout(outputs.pooler_output))
        return ModelOutput(logits=logits, attention=attentions[self.supervised_layer_pos][:, :, 0, :])
