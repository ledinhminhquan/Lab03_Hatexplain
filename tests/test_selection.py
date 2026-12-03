"""Option 2's arms and the choice of the attention-loss weight lambda on val only (``hxrepro.selection``).

The runs are made up: a ``result.json`` per run of the lambda grid, holding the configuration the plan gives that
run and per epoch a val macro-F1; no model is trained and no data file is read.
"""
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from hxrepro import selection
from hxrepro.config import TrainConfig, load_config

REPO = Path(__file__).resolve().parents[1]
YAML = REPO / "configs" / "birnn_hatexplain.yaml"
BERT = "bert_hatexplain"
# The arm table of the plan's Global Constraints, written out here so that the tests do not take it from the module.
ARM_TABLE = {"as_run": ("auto", 1.0), "b1_only": ("ce", 1.0), "b2_only": ("auto", 0.2), "proposed": ("ce", 0.2)}
# Where the runs of each variant's grid come from, as the error of an incomplete grid must say (spec section 4.3).
GRID_HINTS = {"birnn_hatexplain": "scripts/run_matrix.py --preset opt2_birnn; lambda 100 of as_run: --preset r1",
              "bert_hatexplain": "scripts/run_matrix.py --preset opt2_bert_lambda; lambda 100 of as_run: --preset r2; "
                                 "lambda 100 of proposed: --preset opt2_bert"}


def _arm_config(arm, att_lambda, num_classes=3, seed=42, variant="birnn_hatexplain", **overrides):
    att_loss, tau = ARM_TABLE[arm]
    return load_config(REPO / "configs" / f"{variant}.yaml", att_loss=att_loss, tau=tau, att_lambda=att_lambda,
                       num_classes=num_classes, seed=seed, **overrides)


def _finished(run_dir, cfg, val, best_epoch, test=True):
    """A ``result.json`` of ``cfg`` in ``run_dir``: an epoch per val macro-F1 of ``val``, epoch ``best_epoch`` kept,
    and, when ``test``, test scores far from every val score (with ``test=False``, no ``test`` key at all)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    epochs = [{"epoch": i, "train_loss": 1.0, "train_loss_cls": 1.0, "train_loss_att": 0.0,
               "val": {"acc": score, "macro_f1": score, "auroc": score}} for i, score in enumerate(val, 1)]
    result = {"run_id": cfg.run_id, "config": asdict(cfg), "epochs": epochs, "best_epoch": best_epoch}
    if test:
        result["test"] = {"acc": 0.99, "macro_f1": 0.99, "auroc": 0.99}
    (run_dir / "result.json").write_text(json.dumps(result), encoding="utf8")


def _grid(runs, arm, scores, test=True, **overrides):
    """Seed-42 3-class runs of ``arm``, one per lambda of ``scores`` (lambda -> val macro-F1 of the kept epoch, which is
    the second of three); returns their run ids by lambda."""
    ids = {}
    for att_lambda, score in scores.items():
        cfg = _arm_config(arm, att_lambda, **overrides)
        _finished(runs / cfg.run_id, cfg, [score - 0.2, score, score - 0.1], best_epoch=2, test=test)
        ids[att_lambda] = cfg.run_id
    return ids


def test_the_arms_are_the_plan_table():
    assert selection.ARMS == {name: {"att_loss": loss, "tau": tau} for name, (loss, tau) in ARM_TABLE.items()}
    for name, (loss, tau) in ARM_TABLE.items():
        cfg = load_config(YAML, **selection.ARMS[name])
        assert (cfg.mode, cfg.att_lambda, cfg.att_loss, cfg.tau) == ("faithful", 100.0, loss, tau)
    assert selection.LAMBDA_ARMS == ("as_run", "proposed")
    assert (selection.GRID, selection.MAIN_LAMBDA, selection.SELECTION_SEED) == ((1.0, 10.0, 100.0), 100.0, 42)


def test_the_grid_runs_are_named_as_the_plan_names_them(tmp_path):
    assert _grid(tmp_path, "as_run", {1.0: 0.5, 10.0: 0.5, 100.0: 0.5}) == {
        1.0: "birnn_hatexplain_3c_lam1_s42", 10.0: "birnn_hatexplain_3c_lam10_s42",
        100.0: "birnn_hatexplain_3c_lam100_s42"}  # lambda 100: R1's run
    assert _grid(tmp_path, "proposed", {1.0: 0.5, 100.0: 0.5}) == {
        1.0: "birnn_hatexplain_3c_lam1_s42_ce_tau0.2", 100.0: "birnn_hatexplain_3c_lam100_s42_ce_tau0.2"}


def test_val_macro_f1_is_the_score_of_the_kept_epoch(tmp_path):
    cfg = _arm_config("as_run", 100.0)
    _finished(tmp_path, cfg, [0.5, 0.7, 0.6], best_epoch=2)  # neither the last epoch nor the test score
    assert selection.val_macro_f1(tmp_path) == 0.7
    _finished(tmp_path, cfg, [0.5, 0.7, 0.6], best_epoch=4)
    with pytest.raises(ValueError, match="best_epoch"):
        selection.val_macro_f1(tmp_path)
    _finished(tmp_path, cfg, [0.5, float("nan")], best_epoch=2)
    with pytest.raises(ValueError, match="not finite"):
        selection.val_macro_f1(tmp_path)


@pytest.mark.parametrize("scores, chosen", [
    ({1.0: 0.60, 10.0: 0.65, 100.0: 0.62}, 10.0),
    ({1.0: 0.70, 10.0: 0.60, 100.0: 0.65}, 1.0),
    ({1.0: 0.60, 10.0: 0.61, 100.0: 0.62}, 100.0),
    ({1.0: 0.62, 10.0: 0.60, 100.0: 0.62}, 100.0),  # a tie goes to lambda 100
    ({1.0: 0.62, 10.0: 0.62, 100.0: 0.62}, 100.0),
    ({1.0: 0.64, 10.0: 0.64, 100.0: 0.62}, 10.0),  # a tie without lambda 100: the larger lambda
])
@pytest.mark.parametrize("arm", ["as_run", "proposed"])
def test_select_lambda_takes_the_best_val_macro_f1(tmp_path, arm, scores, chosen):
    _grid(tmp_path, arm, scores)
    assert selection.select_lambda(tmp_path, arm) == chosen


def test_a_tie_prefers_lambda_100_over_a_larger_lambda(tmp_path):
    _grid(tmp_path, "as_run", {1.0: 0.6, 100.0: 0.6, 1000.0: 0.6})
    assert selection.select_lambda(tmp_path, "as_run", grid=(1.0, 100.0, 1000.0)) == 100.0
    _grid(tmp_path, "as_run", {1.0: 0.6, 10.0: 0.6, 1000.0: 0.6})
    assert selection.select_lambda(tmp_path, "as_run", grid=(1.0, 10.0, 1000.0)) == 1000.0


def test_select_lambda_never_reads_the_test_scores(tmp_path):
    _grid(tmp_path / "no_test", "proposed", {1.0: 0.60, 10.0: 0.66, 100.0: 0.63}, test=False)
    assert selection.select_lambda(tmp_path / "no_test", "proposed") == 10.0
    ids = _grid(tmp_path / "test", "proposed", {1.0: 0.60, 10.0: 0.66, 100.0: 0.63})
    for att_lambda, run_id in ids.items():  # test scores that would choose lambda 1
        result = json.loads((tmp_path / "test" / run_id / "result.json").read_text(encoding="utf8"))
        result["test"]["macro_f1"] = 0.9 if att_lambda == 1.0 else 0.1
        (tmp_path / "test" / run_id / "result.json").write_text(json.dumps(result), encoding="utf8")
    assert selection.select_lambda(tmp_path / "test", "proposed") == 10.0


def test_select_lambda_reads_the_seed_it_is_given(tmp_path):
    for seed, best in ((42, 10.0), (43, 1.0)):
        for att_lambda in selection.GRID:
            cfg = _arm_config("as_run", att_lambda, seed=seed)
            _finished(tmp_path / cfg.run_id, cfg, [0.7 if att_lambda == best else 0.6], best_epoch=1)
    assert selection.select_lambda(tmp_path, "as_run") == 10.0
    assert selection.select_lambda(tmp_path, "as_run", seed=43) == 1.0


def test_a_missing_run_of_the_grid_raises(tmp_path):
    ids = _grid(tmp_path, "as_run", {1.0: 0.6, 10.0: 0.6, 100.0: 0.6})
    (tmp_path / ids[10.0] / "result.json").unlink()  # an unfinished run: its directory without result.json
    with pytest.raises(ValueError, match=ids[10.0]):
        selection.select_lambda(tmp_path, "as_run")
    with pytest.raises(ValueError, match="birnn_hatexplain_3c_lam10_s42_ce_tau0.2"):
        selection.select_lambda(tmp_path, "proposed")  # no run at all


def test_a_run_of_another_config_in_a_grid_directory_raises(tmp_path):
    ids = _grid(tmp_path, "as_run", {1.0: 0.6, 10.0: 0.6, 100.0: 0.6})
    other = _arm_config("as_run", 10.0, seed=43)  # in the directory of the seed-42 run
    _finished(tmp_path / ids[10.0], other, [0.9], best_epoch=1)
    with pytest.raises(ValueError, match="seed=43"):
        selection.select_lambda(tmp_path, "as_run")
    with pytest.raises(ValueError, match="arm"):
        selection.select_lambda(tmp_path, "best")


def test_an_old_result_without_the_new_fields_is_its_planned_run(tmp_path):
    # R1's lambda-100 run of the as-run arm was written before att_loss and dataset existed: they take their defaults
    ids = _grid(tmp_path, "as_run", {1.0: 0.6, 10.0: 0.6, 100.0: 0.7})
    path = tmp_path / ids[100.0] / "result.json"
    result = json.loads(path.read_text(encoding="utf8"))
    for name in ("att_loss", "dataset"):
        del result["config"][name]
    path.write_text(json.dumps(result), encoding="utf8")
    assert selection.select_lambda(tmp_path, "as_run") == 100.0


def _ids(configs):
    return [cfg.run_id for cfg in configs]


def test_no_conditional_run_when_both_arms_keep_lambda_100(tmp_path):
    _grid(tmp_path, "as_run", {1.0: 0.60, 10.0: 0.61, 100.0: 0.62})
    _grid(tmp_path, "proposed", {1.0: 0.62, 10.0: 0.61, 100.0: 0.62})
    assert selection.conditional_configs(tmp_path) == []
    record = json.loads((tmp_path / selection.SELECTION_FILE).read_text(encoding="utf8"))
    assert {arm: record["arms"][arm]["selected_lambda"] for arm in ("as_run", "proposed")} == {
        "as_run": 100.0, "proposed": 100.0}
    assert record["conditional_runs"] == []


def test_an_arm_whose_lambda_is_not_100_gets_both_class_counts_and_every_seed(tmp_path):
    grid = _grid(tmp_path, "as_run", {1.0: 0.60, 10.0: 0.65, 100.0: 0.62})
    _grid(tmp_path, "proposed", {1.0: 0.60, 10.0: 0.61, 100.0: 0.62})
    configs = selection.conditional_configs(tmp_path)
    assert _ids(configs) == ["birnn_hatexplain_3c_lam10_s42", "birnn_hatexplain_3c_lam10_s43",
                             "birnn_hatexplain_3c_lam10_s44", "birnn_hatexplain_2c_lam10_s42",
                             "birnn_hatexplain_2c_lam10_s43", "birnn_hatexplain_2c_lam10_s44"]
    assert configs == [_arm_config("as_run", 10.0, n, seed) for n in (3, 2) for seed in (42, 43, 44)]
    assert configs[0].run_id == grid[10.0]  # the sensitivity run itself: the matrix finds it done
    raw = (tmp_path / selection.SELECTION_FILE).read_bytes()
    assert b"\r\n" not in raw and raw.endswith(b"\n")
    record = json.loads(raw)
    assert record["arms"]["as_run"] == {"selected_lambda": 10.0, "grid": [
        {"att_lambda": 1.0, "run_id": grid[1.0], "val_macro_f1": 0.60},
        {"att_lambda": 10.0, "run_id": grid[10.0], "val_macro_f1": 0.65},
        {"att_lambda": 100.0, "run_id": grid[100.0], "val_macro_f1": 0.62}]}
    assert record["arms"]["proposed"]["selected_lambda"] == 100.0
    assert (record["variant"], record["num_classes"], record["seed"], record["lambda_grid"]) == (
        "birnn_hatexplain", 3, 42, [1.0, 10.0, 100.0])
    assert "val" in record["criterion"] and record["conditional_runs"] == _ids(configs)


def test_both_arms_off_lambda_100_give_twelve_runs_arm_by_arm(tmp_path):
    _grid(tmp_path, "as_run", {1.0: 0.70, 10.0: 0.65, 100.0: 0.62})
    _grid(tmp_path, "proposed", {1.0: 0.60, 10.0: 0.65, 100.0: 0.62})
    configs = selection.conditional_configs(tmp_path)
    assert len(configs) == 12 and len(set(_ids(configs))) == 12
    assert configs[:6] == [_arm_config("as_run", 1.0, n, seed) for n in (3, 2) for seed in (42, 43, 44)]
    assert configs[6:] == [_arm_config("proposed", 10.0, n, seed) for n in (3, 2) for seed in (42, 43, 44)]
    assert _ids(selection.conditional_configs(tmp_path, seeds=(7,))) == [
        "birnn_hatexplain_3c_lam1_s7", "birnn_hatexplain_2c_lam1_s7",
        "birnn_hatexplain_3c_lam10_s7_ce_tau0.2", "birnn_hatexplain_2c_lam10_s7_ce_tau0.2"]


def test_a_shortened_grid_gives_shortened_conditional_runs(tmp_path):
    _grid(tmp_path, "as_run", {1.0: 0.60, 10.0: 0.65, 100.0: 0.62}, epochs=1, limit=16)
    _grid(tmp_path, "proposed", {1.0: 0.60, 10.0: 0.61, 100.0: 0.62}, epochs=1, limit=16)
    configs = selection.conditional_configs(tmp_path, seeds=(42,), epochs=1, limit=16)
    assert _ids(configs) == ["birnn_hatexplain_3c_lam10_s42_lim16_ep1", "birnn_hatexplain_2c_lam10_s42_lim16_ep1"]
    with pytest.raises(ValueError, match="birnn_hatexplain_3c_lam1_s42,"):  # the runs of the full-length grid
        selection.conditional_configs(tmp_path)


def test_an_incomplete_grid_plans_nothing_and_records_nothing(tmp_path):
    _grid(tmp_path, "as_run", {1.0: 0.60, 10.0: 0.65, 100.0: 0.62})
    _grid(tmp_path, "proposed", {1.0: 0.60, 100.0: 0.62})  # lambda 10 not trained yet
    with pytest.raises(ValueError, match="birnn_hatexplain_3c_lam10_s42_ce_tau0.2"):
        selection.conditional_configs(tmp_path)
    assert not (tmp_path / selection.SELECTION_FILE).exists()


def test_conditional_configs_are_train_configs_of_the_yaml(tmp_path):
    _grid(tmp_path, "as_run", {1.0: 0.70, 10.0: 0.65, 100.0: 0.62})
    _grid(tmp_path, "proposed", {1.0: 0.60, 10.0: 0.61, 100.0: 0.62})
    for cfg in selection.conditional_configs(tmp_path):
        assert isinstance(cfg, TrainConfig) and cfg.variant == "birnn_hatexplain" and cfg.train_att


# --- BERT-HateXplain's lambda block (spec section 4.3, its two rows added in section 12.1) ---------------------------

def test_each_variant_records_its_choice_in_a_file_of_its_own():
    assert selection.VARIANT == "birnn_hatexplain" and selection.SELECTION_FILE == "lambda_selection.json"
    assert selection.SELECTION_FILES == {"birnn_hatexplain": "lambda_selection.json",
                                         "bert_hatexplain": "lambda_selection_bert_hatexplain.json"}


def test_the_bert_grid_runs_are_named_as_the_plan_names_them(tmp_path):
    assert _grid(tmp_path, "as_run", {1.0: 0.5, 10.0: 0.5, 100.0: 0.5}, variant=BERT) == {
        1.0: "bert_hatexplain_3c_lam1_s42", 10.0: "bert_hatexplain_3c_lam10_s42",
        100.0: "bert_hatexplain_3c_lam100_s42"}  # lambda 100: R2's run
    assert _grid(tmp_path, "proposed", {1.0: 0.5, 10.0: 0.5, 100.0: 0.5}, variant=BERT) == {
        1.0: "bert_hatexplain_3c_lam1_s42_ce_tau0.2", 10.0: "bert_hatexplain_3c_lam10_s42_ce_tau0.2",
        100.0: "bert_hatexplain_3c_lam100_s42_ce_tau0.2"}  # lambda 100: opt2_bert's run


@pytest.mark.parametrize("scores, chosen", [
    ({1.0: 0.60, 10.0: 0.65, 100.0: 0.62}, 10.0),
    ({1.0: 0.70, 10.0: 0.60, 100.0: 0.65}, 1.0),
    ({1.0: 0.62, 10.0: 0.60, 100.0: 0.62}, 100.0),  # a tie goes to lambda 100
    ({1.0: 0.64, 10.0: 0.64, 100.0: 0.62}, 10.0),  # a tie without lambda 100: the larger lambda
])
@pytest.mark.parametrize("arm", ["as_run", "proposed"])
def test_the_bert_lambda_is_chosen_by_the_same_rule_on_its_own_grid(tmp_path, arm, scores, chosen):
    _grid(tmp_path, arm, scores, variant=BERT)
    assert selection.select_lambda(tmp_path, arm, variant=BERT) == chosen
    with pytest.raises(selection.GridIncomplete):  # BiRNN's grid is not there
        selection.select_lambda(tmp_path, arm)


def test_the_bert_conditional_block_plans_lambda_star_and_records_it_apart(tmp_path):
    grid = _grid(tmp_path, "as_run", {1.0: 0.60, 10.0: 0.65, 100.0: 0.62}, variant=BERT)
    _grid(tmp_path, "proposed", {1.0: 0.62, 10.0: 0.60, 100.0: 0.62}, variant=BERT)  # a tie: lambda 100, no run
    configs = selection.conditional_configs(tmp_path, variant=BERT)
    assert configs == [_arm_config("as_run", 10.0, n, seed, variant=BERT) for n in (3, 2) for seed in (42, 43, 44)]
    assert configs[0].run_id == grid[10.0] == "bert_hatexplain_3c_lam10_s42"  # opt2_bert_lambda's: done already
    assert not (tmp_path / selection.SELECTION_FILE).exists()  # BiRNN's record is not touched
    raw = (tmp_path / "lambda_selection_bert_hatexplain.json").read_bytes()
    assert b"\r\n" not in raw and raw.endswith(b"\n")
    record = json.loads(raw)
    assert (record["variant"], record["num_classes"], record["seed"], record["lambda_grid"], record["seeds"]) == (
        BERT, 3, 42, [1.0, 10.0, 100.0], [42, 43, 44])
    assert {arm: record["arms"][arm]["selected_lambda"] for arm in selection.LAMBDA_ARMS} == {
        "as_run": 10.0, "proposed": 100.0}
    assert record["arms"]["as_run"]["grid"][2] == {"att_lambda": 100.0, "run_id": grid[100.0], "val_macro_f1": 0.62}
    assert record["conditional_runs"] == _ids(configs)


def test_the_record_names_its_seeds_and_is_written_only_when_asked(tmp_path):
    _grid(tmp_path, "as_run", {1.0: 0.60, 10.0: 0.65, 100.0: 0.62})
    _grid(tmp_path, "proposed", {1.0: 0.60, 10.0: 0.61, 100.0: 0.62})
    assert len(selection.conditional_configs(tmp_path, record=False)) == 6
    assert not (tmp_path / selection.SELECTION_FILE).exists()
    planned = _ids(selection.conditional_configs(tmp_path, seeds=(43,)))
    assert planned == ["birnn_hatexplain_3c_lam10_s43", "birnn_hatexplain_2c_lam10_s43"]
    record = json.loads((tmp_path / selection.SELECTION_FILE).read_text(encoding="utf8"))
    assert record["seeds"] == [43] and record["conditional_runs"] == planned  # a partial list says what it covers


@pytest.mark.parametrize("variant", ["birnn_hatexplain", "bert_hatexplain"])
def test_an_incomplete_grid_raises_grid_incomplete_naming_every_missing_run(tmp_path, variant):
    _grid(tmp_path, "as_run", {1.0: 0.6, 100.0: 0.6}, variant=variant)  # lambda 10 not trained yet
    _grid(tmp_path, "proposed", {10.0: 0.6}, variant=variant)  # lambda 1 and 100 not trained yet
    missing = tuple(_arm_config(arm, lam, variant=variant).run_id
                    for arm, lam in (("as_run", 10.0), ("proposed", 1.0), ("proposed", 100.0)))
    with pytest.raises(selection.GridIncomplete) as incomplete:
        selection.conditional_configs(tmp_path, variant=variant)
    assert isinstance(incomplete.value, ValueError) and incomplete.value.missing == missing
    message = str(incomplete.value)
    assert all(run_id in message for run_id in missing) and str(tmp_path) in message
    assert message.endswith(f"train them first ({GRID_HINTS[variant]})")
    assert not [path for path in tmp_path.iterdir() if path.is_file()]  # nothing recorded
    with pytest.raises(selection.GridIncomplete) as one_arm:
        selection.select_lambda(tmp_path, "as_run", variant=variant)
    assert one_arm.value.missing == missing[:1]


def test_an_unknown_variant_raises(tmp_path):
    with pytest.raises(ValueError, match="variant must be one of .*, got 'bert'"):
        selection.conditional_configs(tmp_path, variant="bert")
    with pytest.raises(ValueError, match="variant must be one of .*, got 'birnn_attn'"):
        selection.select_lambda(tmp_path, "as_run", variant="birnn_attn")
