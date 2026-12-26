import csv
import json

import pytest

from scripts.analyze_label_retention import analyze
from scripts.generate_human_eval import (
    ENGINES,
    STRENGTHS,
    build_annotation_records,
    select_fixed_subset,
)


def _write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_subset_is_reproducible_and_balanced():
    rows = [
        {"source_index": index, "text": f"sentence {index}", "label": index % 2}
        for index in range(20)
    ]
    first = select_fixed_subset(rows, seed=4, samples_per_label=3)
    second = select_fixed_subset(rows, seed=4, samples_per_label=3)

    assert first == second
    assert sum(row["label"] == 0 for row in first) == 3
    assert sum(row["label"] == 1 for row in first) == 3


def test_builder_uses_realistic_distortion_registry_double_and_separates_gold():
    class RegistryDouble:
        def __contains__(self, name):
            return name in ENGINES

        def apply(self, name, text, strength, seed):
            return f"{text} [{name} {strength} {seed}]"

    rows = [
        {"source_index": index, "text": f"sentence {index}", "label": index % 2}
        for index in range(20)
    ]

    tasks, mapping = build_annotation_records(rows, RegistryDouble())

    assert len(tasks) == 20 * len(ENGINES) * len(STRENGTHS)
    assert set(tasks[0]) == {"sample_id", "text"}
    assert all("original_label" in row for row in mapping)
    assert all("original_label" not in row for row in tasks)
    assert all("[" in row["text"] for row in tasks)


def test_analysis_separates_preserved_flip_ambiguous_and_unresolved(tmp_path):
    manifest = {
        "protocol": "test",
        "seed": 1,
        "judgments_per_task": 3,
        "private_mapping_file": "master_mapping.csv",
        "response_file": "responses.csv",
    }
    (tmp_path / "preregistration.json").write_text(json.dumps(manifest), encoding="utf-8")
    mapping = [
        {"sample_id": "keep", "original_label": "positive", "engine": "dream", "strength": "0.3"},
        {"sample_id": "flip", "original_label": "negative", "engine": "dream", "strength": "0.3"},
        {"sample_id": "amb", "original_label": "positive", "engine": "dream", "strength": "0.3"},
        {"sample_id": "open", "original_label": "negative", "engine": "dream", "strength": "0.3"},
    ]
    _write_csv(tmp_path / "master_mapping.csv", mapping[0].keys(), mapping)
    responses = [
        {"annotator_id": "a", "sample_id": "keep", "judgment": "positive"},
        {"annotator_id": "b", "sample_id": "keep", "judgment": "positive"},
        {"annotator_id": "c", "sample_id": "keep", "judgment": "positive"},
        {"annotator_id": "a", "sample_id": "flip", "judgment": "positive"},
        {"annotator_id": "b", "sample_id": "flip", "judgment": "positive"},
        {"annotator_id": "c", "sample_id": "flip", "judgment": "negative"},
        {"annotator_id": "a", "sample_id": "amb", "judgment": "ambiguous"},
        {"annotator_id": "b", "sample_id": "amb", "judgment": "ambiguous"},
        {"annotator_id": "c", "sample_id": "amb", "judgment": "positive"},
        {"annotator_id": "a", "sample_id": "open", "judgment": "positive"},
        {"annotator_id": "b", "sample_id": "open", "judgment": "negative"},
    ]
    _write_csv(tmp_path / "responses.csv", responses[0].keys(), responses)
    _write_csv(
        tmp_path / "predictions.csv",
        ("sample_id", "prediction"),
        [
            {"sample_id": "keep", "prediction": "positive"},
            {"sample_id": "flip", "prediction": "negative"},
            {"sample_id": "amb", "prediction": "negative"},
            {"sample_id": "open", "prediction": "negative"},
        ],
    )

    condition = analyze(str(tmp_path), str(tmp_path / "predictions.csv"))["conditions"][0]

    assert condition["confirmed_label_preserving_count"] == 1
    assert condition["label_flip_count"] == 1
    assert condition["ambiguous_consensus_count"] == 1
    assert condition["unresolved_count"] == 1
    assert condition["excluded_from_label_preserving_accuracy"] == 3
    assert condition["model_accuracy_label_preserving"] == 1.0
    assert condition["model_accuracy_denominator"] == 1
    assert condition["unresolved_sample_ids"] == ["open"]
    assert condition["label_flip_rate"] == 0.3333
    assert condition["ambiguous_consensus_rate"] == 0.3333
    assert condition["missing_prediction_count"] == 0


def test_analysis_does_not_resolve_tasks_below_preregistered_vote_minimum(tmp_path):
    manifest = {
        "protocol": "test",
        "seed": 1,
        "judgments_per_task": 3,
        "private_mapping_file": "master_mapping.csv",
        "response_file": "responses.csv",
    }
    (tmp_path / "preregistration.json").write_text(json.dumps(manifest), encoding="utf-8")
    mapping = [
        {"sample_id": "short", "original_label": "positive", "engine": "dream", "strength": "0.3"},
        {
            "sample_id": "resolved",
            "original_label": "negative",
            "engine": "dream",
            "strength": "0.3",
        },
    ]
    _write_csv(tmp_path / "master_mapping.csv", mapping[0].keys(), mapping)
    _write_csv(
        tmp_path / "responses.csv",
        ("annotator_id", "sample_id", "judgment"),
        [
            {"annotator_id": "a", "sample_id": "short", "judgment": "positive"},
            {"annotator_id": "b", "sample_id": "short", "judgment": "positive"},
            {"annotator_id": "a", "sample_id": "resolved", "judgment": "negative"},
            {"annotator_id": "b", "sample_id": "resolved", "judgment": "negative"},
            {"annotator_id": "c", "sample_id": "resolved", "judgment": "negative"},
        ],
    )
    _write_csv(
        tmp_path / "predictions.csv",
        ("sample_id", "prediction"),
        [{"sample_id": "resolved", "prediction": "negative"}],
    )

    condition = analyze(str(tmp_path), str(tmp_path / "predictions.csv"))["conditions"][0]

    assert condition["sample_count"] == 1
    assert condition["confirmed_label_preserving_count"] == 1
    assert condition["model_accuracy_label_preserving"] == 1.0
    assert condition["unresolved_sample_ids"] == ["short"]


def test_analysis_rejects_duplicate_annotator_response(tmp_path):
    manifest = {
        "protocol": "test",
        "seed": 1,
        "private_mapping_file": "master_mapping.csv",
        "response_file": "responses.csv",
    }
    (tmp_path / "preregistration.json").write_text(json.dumps(manifest), encoding="utf-8")
    _write_csv(
        tmp_path / "master_mapping.csv",
        ("sample_id", "original_label", "engine", "strength"),
        [{"sample_id": "x", "original_label": "positive", "engine": "dream", "strength": "0.3"}],
    )
    _write_csv(
        tmp_path / "responses.csv",
        ("annotator_id", "sample_id", "judgment"),
        [
            {"annotator_id": "a", "sample_id": "x", "judgment": "positive"},
            {"annotator_id": "a", "sample_id": "x", "judgment": "negative"},
        ],
    )

    with pytest.raises(ValueError, match="Duplicate response"):
        analyze(str(tmp_path))
