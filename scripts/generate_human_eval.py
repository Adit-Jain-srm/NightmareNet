"""Prepare blinded SST-2 sentiment-retention tasks for human annotation.

This script creates annotation tasks and a separate, label-bearing mapping file.
It never fabricates annotator responses. Keep the mapping file private until
annotation and any adjudication are complete.
"""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Protocol, Sequence, Tuple

SEED = 840
SAMPLES_PER_LABEL = 10
ENGINES = ("dream", "nightmare")
STRENGTHS = (0.3, 0.5, 0.8)
LABEL_NAMES = {0: "negative", 1: "positive"}


class RegistryLike(Protocol):
    """Minimal text-distortion registry contract used by the task builder."""

    def __contains__(self, name: str) -> bool: ...

    def apply(self, name: str, text: str, strength: float, seed: int) -> str: ...


def load_sst2_training_rows() -> List[Dict[str, object]]:
    """Load labeled SST-2 training examples from the canonical GLUE dataset."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Preparing the human evaluation requires the 'datasets' package. "
            "Install the repository's research dependencies first."
        ) from exc

    try:
        dataset = load_dataset("nyu-mll/glue", "sst2", split="train")
    except Exception:
        dataset = load_dataset("glue", "sst2", split="train")
    return [
        {"source_index": index, "text": str(row["sentence"]), "label": int(row["label"])}
        for index, row in enumerate(dataset)
        if int(row["label"]) in LABEL_NAMES and str(row["sentence"]).strip()
    ]


def select_fixed_subset(
    rows: Sequence[Dict[str, object]], seed: int = SEED, samples_per_label: int = SAMPLES_PER_LABEL
) -> List[Dict[str, object]]:
    """Select a reproducible, class-balanced subset from the ordered SST-2 split."""
    by_label = {label: [row for row in rows if row["label"] == label] for label in LABEL_NAMES}
    if any(len(label_rows) < samples_per_label for label_rows in by_label.values()):
        raise ValueError("SST-2 does not contain enough rows for the requested balanced subset.")

    rng = random.Random(seed)
    selected = []
    for label in sorted(by_label):
        selected.extend(rng.sample(by_label[label], samples_per_label))
    return sorted(selected, key=lambda row: int(row["source_index"]))


def _sample_id(source_index: int, engine: str, strength: float) -> str:
    token = f"{SEED}:{source_index}:{engine}:{strength:.1f}".encode()
    return hashlib.sha256(token).hexdigest()[:12]


def build_annotation_records(
    rows: Sequence[Dict[str, object]], registry: RegistryLike
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Build blinded tasks and their separate gold-label mapping."""
    unavailable = [engine for engine in ENGINES if engine not in registry]
    if unavailable:
        raise RuntimeError(f"Required registered distortion engines are unavailable: {unavailable}")

    task_rows: List[Dict[str, str]] = []
    mapping_rows: List[Dict[str, str]] = []
    for row in select_fixed_subset(rows):
        source_index = int(row["source_index"])
        source_text = str(row["text"])
        original_label = LABEL_NAMES[int(row["label"])]
        for engine in ENGINES:
            for strength in STRENGTHS:
                sample_id = _sample_id(source_index, engine, strength)
                distorted_text = registry.apply(
                    engine, source_text, strength=strength, seed=SEED + source_index
                )
                task_rows.append({"sample_id": sample_id, "text": distorted_text})
                mapping_rows.append(
                    {
                        "sample_id": sample_id,
                        "source_index": str(source_index),
                        "original_label": original_label,
                        "engine": engine,
                        "strength": f"{strength:.1f}",
                        "source_text": source_text,
                        "distorted_text": distorted_text,
                    }
                )
    random.Random(SEED).shuffle(task_rows)
    return task_rows, mapping_rows


def generate_evaluation_dataset(output_dir: str = "data/human_eval") -> Tuple[Path, Path]:
    """Create randomized blinded tasks and a separate private gold mapping."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    response_path = output_path / "responses.csv"
    if response_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing responses at {response_path}. "
            "Choose a new study directory to preserve collected judgments."
        )
    rows = load_sst2_training_rows()
    from nightmarenet.distortions.registry import get_registry

    registry = get_registry()
    task_rows, mapping_rows = build_annotation_records(rows, registry)
    blinded_path = output_path / "blinded_tasks.csv"
    mapping_path = output_path / "master_mapping.csv"
    with blinded_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("sample_id", "text"))
        writer.writeheader()
        writer.writerows(task_rows)
    with mapping_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(mapping_rows[0]))
        writer.writeheader()
        writer.writerows(mapping_rows)
    with response_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("annotator_id", "sample_id", "judgment"))
        writer.writeheader()

    manifest = {
        "protocol": "sst2-label-retention-v1",
        "seed": SEED,
        "samples_per_original_label": SAMPLES_PER_LABEL,
        "engines": list(ENGINES),
        "strengths": list(STRENGTHS),
        "expected_task_count": len(task_rows),
        "judgments_per_task": 3,
        "judgment_labels": ["positive", "negative", "ambiguous"],
        "blinded_file": blinded_path.name,
        "private_mapping_file": mapping_path.name,
        "response_file": response_path.name,
        "annotation_order_seed": SEED,
    }
    (output_path / "preregistration.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return blinded_path, mapping_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/human_eval")
    args = parser.parse_args()
    blinded_path, mapping_path = generate_evaluation_dataset(args.output_dir)
    print(f"Created blinded annotation tasks: {blinded_path}")
    print(f"Created private gold mapping (do not share with annotators): {mapping_path}")


if __name__ == "__main__":
    main()
