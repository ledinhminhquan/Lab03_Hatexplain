# Provenance of vendored code

- Upstream: https://github.com/hate-alert/HateXplain
- Commit: `01d742279dac941981f53806154481c0e15ee686` (short: `01d7422`)
- Source archive: https://codeload.github.com/hate-alert/HateXplain/zip/01d742279dac941981f53806154481c0e15ee686
- Archive SHA-256: `34002fe8d464aded746f409fc8d2b40ed32ad962ebbf14e323073ea2320664e3`
- Licence: MIT (repository root `LICENSE`); `eraserbenchmark/` is Apache-2.0 (`eraserbenchmark/LICENSE`).
- Modifications: none. These files are copied verbatim and must never be edited;
  version-compatibility fixes belong on the `hxrepro` side.
- Excluded on purpose: `Data/*.json` (fetched separately with pinned SHA-256 hashes),
  figures, shell scripts, LIME script, `parameters_selection.py`, `convert_to_word2vec.py`,
  `Example_HateExplain.ipynb`, ERASER params/models/notebooks.

## Files

- `Bias_Calculation_NB.ipynb`
- `Explainability_Calculation_NB.ipynb`
- `LICENSE`
- `Models/__init__.py`
- `Models/attentionLayer.py`
- `Models/bertModels.py`
- `Models/otherModels.py`
- `Models/utils.py`
- `Preprocess/__init__.py`
- `Preprocess/attentionCal.py`
- `Preprocess/dataCollect.py`
- `Preprocess/preProcess.py`
- `Preprocess/spanMatcher.py`
- `Preprocess/utils.py`
- `README.md`
- `TensorDataset/__init__.py`
- `TensorDataset/dataLoader.py`
- `TensorDataset/datsetSplitter.py`
- `best_model_json/bestModel_bert_base_uncased_Attn_train_FALSE.json`
- `best_model_json/bestModel_bert_base_uncased_Attn_train_TRUE.json`
- `best_model_json/bestModel_birnn.json`
- `best_model_json/bestModel_birnnatt.json`
- `best_model_json/bestModel_birnnscrat.json`
- `best_model_json/bestModel_cnn_gru.json`
- `eraserbenchmark/LICENSE`
- `eraserbenchmark/rationale_benchmark/__init__.py`
- `eraserbenchmark/rationale_benchmark/metrics.py`
- `eraserbenchmark/rationale_benchmark/utils.py`
- `manual_training_inference.py`
- `testing_for_bias.py`
- `testing_with_rational.py`
