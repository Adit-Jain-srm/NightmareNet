"""Tests for the measured cycle-budget decision."""

import json
from pathlib import Path

import yaml

from scripts.cycle_budget import REFERENCE_CYCLES, select_cycle


def _record():
    return {
        "source": "cpu_run",
        "model": "distilbert-base-uncased",
        "dataset": "glue/sst2",
        "evaluation_split": "validation",
        "seed": 42,
        "actual_train_samples": 500,
        "actual_eval_samples": 200,
        "history": [
            {"cycle": i, "robustness": score, "clean_accuracy": 0.8, "elapsed_seconds": 10}
            for i, score in enumerate([0.70, 0.75, 0.78, 0.782, 0.783], start=1)
        ],
    }


def test_selects_earliest_quality_prefix_within_budget():
    decision = select_cycle(_record())
    assert decision["selected_cycles"] == 3
    assert not decision["change_default"]
    assert decision["budget_seconds"] == 37.5
    assert decision["rows"][2]["cumulative_seconds"] == 30


def test_selects_earlier_cycle_when_quality_is_already_sufficient():
    record = _record()
    for item in record["history"][1:]:
        item["robustness"] = 0.78
    decision = select_cycle(record)
    assert decision["selected_cycles"] == 2
    assert decision["change_default"]


def test_includes_exact_quality_tolerance_boundary():
    record = _record()
    record["history"] = [
        {"cycle": i, "robustness": score, "clean_accuracy": 0.8, "elapsed_seconds": 10}
        for i, score in enumerate([0.061667, 0.066667, 0.066667, 0.066667], start=1)
    ]
    assert select_cycle(record)["selected_cycles"] == 1


def test_rejects_wrong_or_missing_seed_and_empty_sample_counts():
    for key, value in (
        ("seed", 7),
        ("actual_train_samples", 0),
        ("actual_eval_samples", 0),
        ("actual_eval_samples", -1),
    ):
        record = _record()
        record[key] = value
        assert not select_cycle(record)["change_default"]
        del record[key]
        assert not select_cycle(record)["change_default"]


def test_rejects_calibration_missing_measurements_and_over_budget():
    record = _record()
    record["source"] = "calibrate"
    assert select_cycle(record)["selected_cycles"] == REFERENCE_CYCLES
    record = _record()
    del record["history"][1]["elapsed_seconds"]
    assert "Invalid" in select_cycle(record)["reason"]
    record = _record()
    record["history"][-1]["robustness"] = 0.99
    decision = select_cycle(record)
    assert not decision["change_default"]
    assert "No measured prefix" in decision["reason"]


def test_default_and_explicit_override_remain_consistent(tmp_path):
    from nightmarenet.utils.config import DEFAULT_CONFIG, load_config

    root = Path(__file__).resolve().parents[1]
    default_yaml = yaml.safe_load((root / "configs/default.yaml").read_text(encoding="utf-8"))
    assert default_yaml["training"]["num_cycles"] == REFERENCE_CYCLES
    assert DEFAULT_CONFIG["training"]["num_cycles"] == REFERENCE_CYCLES
    assert (
        load_config(str(root / "configs/default.yaml"))["training"]["num_cycles"]
        == REFERENCE_CYCLES
    )
    override = tmp_path / "override.yaml"
    override.write_text("training:\n  num_cycles: 7\n", encoding="utf-8")
    assert load_config(str(override))["training"]["num_cycles"] == 7
    assert json.loads(json.dumps(select_cycle(_record())))["selected_cycles"] == REFERENCE_CYCLES
