# Seed pairing of the compared arms

Written by `python scripts/check_seed_pairing.py`; do not edit. For each comparison of the sensitivity analysis (Table A2; `scripts/report_tables.py`), each family and number of classes, the model of every run of both sides is rebuilt on the CPU with the code of the commit that trained it (`git archive` of 878d4cc, bbc2a0c): `train.prepare`, `train.seed_everything(seed)` and `build_model`, as `train.run` does before it moves the model to its device. "same": the runs of each seed, on both sides, give one SHA-256 of the initial state (every tensor of the state dict) and one of the post ids of the first epoch's batches, in order (no id is written). The runs: archived ones with their `result.json` configuration and commit; planned ones (`analysis_tables.planned_config`, seeds 42, 43, 44) at 878d4cc, the commit of the GPU bundle, for a family that results/ does not hold yet. BERT: google-bert/bert-base-uncased at revision 86b5e09, from the cache, offline. Libraries of this check: torch 2.9.0+cpu, transformers 5.16.1.

| Model | Comparison (b - a) | Classes | Side a | Side b | Seeds | Initial state | First epoch |
|---|---|---|---|---|---|---|---|
| BiRNN-HateXplain | main comparison: proposed - as_run | 3 | `as_run`, λ = 100: r1 (bbc2a0c) | `proposed`, λ = 100: opt2_birnn (878d4cc) | 42, 43, 44 | same | same |
| BiRNN-HateXplain | main comparison: proposed - as_run | 2 | `as_run`, λ = 100: r1 (bbc2a0c) | `proposed`, λ = 100: opt2_birnn (878d4cc) | 42, 43, 44 | same | same |
| BiRNN-HateXplain | secondary comparison: proposed - as_run | 3 | `as_run`, λ = 10: opt2_birnn (878d4cc), opt2_birnn_best (878d4cc) | `proposed`, λ = 1: opt2_birnn (878d4cc), opt2_birnn_best (878d4cc) | 42, 43, 44 | same | same |
| BiRNN-HateXplain | secondary comparison: proposed - as_run | 2 | `as_run`, λ = 10: opt2_birnn_best (878d4cc) | `proposed`, λ = 1: opt2_birnn_best (878d4cc) | 42, 43, 44 | same | same |
| BiRNN-HateXplain | lambda-0 ablation: as_run - unsupervised | 3 | `unsupervised`, λ = 0: ablation_birnn (878d4cc) | `as_run`, λ = 100: r1 (bbc2a0c) | 42, 43, 44 | same | same |
| BiRNN-HateXplain | lambda-0 ablation: as_run - unsupervised | 2 | `unsupervised`, λ = 0: ablation_birnn (878d4cc) | `as_run`, λ = 100: r1 (bbc2a0c) | 42, 43, 44 | same | same |
| BiRNN-HateXplain | 2x2 simple effect b1_at_tau1: b1_only - as_run | 3 | `as_run`, λ = 100: r1 (bbc2a0c) | `b1_only`, λ = 100: opt2_birnn (878d4cc) | 42, 43, 44 | same | same |
| BiRNN-HateXplain | 2x2 simple effect b1_at_tau0.2: proposed - b2_only | 3 | `b2_only`, λ = 100: opt2_birnn (878d4cc) | `proposed`, λ = 100: opt2_birnn (878d4cc) | 42, 43, 44 | same | same |
| BiRNN-HateXplain | 2x2 simple effect b2_with_faithful: b2_only - as_run | 3 | `as_run`, λ = 100: r1 (bbc2a0c) | `b2_only`, λ = 100: opt2_birnn (878d4cc) | 42, 43, 44 | same | same |
| BiRNN-HateXplain | 2x2 simple effect b2_with_ce: proposed - b1_only | 3 | `b1_only`, λ = 100: opt2_birnn (878d4cc) | `proposed`, λ = 100: opt2_birnn (878d4cc) | 42, 43, 44 | same | same |
| BERT-HateXplain | main comparison: proposed - as_run | 3 | `as_run`, λ = 100: r2 (878d4cc) | `proposed`, λ = 100: opt2_bert (878d4cc) | 42, 43, 44 | same | same |
| BERT-HateXplain | main comparison: proposed - as_run | 2 | `as_run`, λ = 100: r2 (878d4cc) | `proposed`, λ = 100: opt2_bert (878d4cc) | 42, 43, 44 | same | same |
| BERT-HateXplain | secondary comparison: proposed - as_run | 3 | `as_run`, λ = 10: opt2_bert_best (878d4cc), opt2_bert_lambda (878d4cc) | `proposed`, λ = 10: opt2_bert_best (878d4cc), opt2_bert_lambda (878d4cc) | 42, 43, 44 | same | same |
| BERT-HateXplain | secondary comparison: proposed - as_run | 2 | `as_run`, λ = 10: opt2_bert_best (878d4cc) | `proposed`, λ = 10: opt2_bert_best (878d4cc) | 42, 43, 44 | same | same |
| BERT-HateXplain | lambda-0 ablation: as_run - unsupervised | 3 | `unsupervised`, λ = 0: ablation_bert (878d4cc) | `as_run`, λ = 100: r2 (878d4cc) | 42, 43, 44 | same | same |
| BERT-HateXplain | lambda-0 ablation: as_run - unsupervised | 2 | `unsupervised`, λ = 0: ablation_bert (878d4cc) | `as_run`, λ = 100: r2 (878d4cc) | 42, 43, 44 | same | same |
| BERT-HateXplain | 2x2 simple effect b1_at_tau1: b1_only - as_run | 3 | `as_run`, λ = 100: r2 (878d4cc) | `b1_only`, λ = 100: opt2_bert_2x2 (878d4cc) | 42, 43, 44 | same | same |
| BERT-HateXplain | 2x2 simple effect b1_at_tau0.2: proposed - b2_only | 3 | `b2_only`, λ = 100: opt2_bert_2x2 (878d4cc) | `proposed`, λ = 100: opt2_bert (878d4cc) | 42, 43, 44 | same | same |
| BERT-HateXplain | 2x2 simple effect b2_with_faithful: b2_only - as_run | 3 | `as_run`, λ = 100: r2 (878d4cc) | `b2_only`, λ = 100: opt2_bert_2x2 (878d4cc) | 42, 43, 44 | same | same |
| BERT-HateXplain | 2x2 simple effect b2_with_ce: proposed - b1_only | 3 | `b1_only`, λ = 100: opt2_bert_2x2 (878d4cc) | `proposed`, λ = 100: opt2_bert (878d4cc) | 42, 43, 44 | same | same |

Different seeds, different starts (the first side of the first comparison): BiRNN-HateXplain, 3 classes: 3 seeds, 3 initial states, 3 first epochs; BiRNN-HateXplain, 2 classes: 3 seeds, 3 initial states, 3 first epochs; BERT-HateXplain, 3 classes: 3 seeds, 3 initial states, 3 first epochs; BERT-HateXplain, 2 classes: 3 seeds, 3 initial states, 3 first epochs.
