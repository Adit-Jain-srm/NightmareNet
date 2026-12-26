"""Analyze blinded SST-2 label-retention judgments and recompute accuracy.

The analysis reports independent judgments, majority adjudication, unresolved
items, label-flip and ambiguity rates by distortion condition, and accuracy on
consensus-confirmed label-preserving rows only. The gold-label mapping must be
kept from annotators until responses and adjudication are finalized.
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

VALID_JUDGMENTS = {"positive", "negative", "ambiguous"}


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _percentile_interval(
    values: Sequence[float], seed: int, iterations: int = 4000
) -> Tuple[float, float]:
    """Return a deterministic percentile bootstrap interval for a proportion."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    size = len(values)
    estimates = sorted(
        sum(rng.choice(values) for _ in range(size)) / size for _ in range(iterations)
    )
    return estimates[int(0.025 * (iterations - 1))], estimates[int(0.975 * (iterations - 1))]


def _interval(values: Sequence[float], seed: int) -> List[Optional[float]]:
    low, high = _percentile_interval(values, seed)
    if low != low or high != high:
        return [None, None]
    return [round(low, 4), round(high, 4)]


def _consensus(judgments: Sequence[str], minimum_votes: int = 3) -> Optional[str]:
    """Return strict majority category; ties/no votes remain unresolved."""
    if len(judgments) < minimum_votes:
        return None
    counts = Counter(judgments)
    if not counts:
        return None
    category, count = counts.most_common(1)[0]
    if count <= len(judgments) / 2:
        return None
    return category


def analyze(
    input_dir: str = "data/human_eval", model_predictions: Optional[str] = None
) -> Dict[str, object]:
    """Aggregate judgments and optionally recompute model accuracy by condition."""
    root = Path(input_dir)
    manifest = json.loads((root / "preregistration.json").read_text(encoding="utf-8"))
    mapping_rows = load_csv(root / manifest["private_mapping_file"])
    response_rows = load_csv(root / manifest["response_file"])
    mapping = {row["sample_id"]: row for row in mapping_rows}
    votes: Dict[str, List[str]] = defaultdict(list)
    annotators: Dict[str, set] = defaultdict(set)
    for row in response_rows:
        sample_id = row.get("sample_id", "")
        judgment = row.get("judgment", "").strip().lower()
        annotator_id = row.get("annotator_id", "").strip()
        if sample_id not in mapping:
            raise ValueError(f"Response references unknown sample_id {sample_id!r}.")
        if judgment not in VALID_JUDGMENTS:
            raise ValueError(f"Invalid judgment {judgment!r} for sample {sample_id!r}.")
        if not annotator_id:
            raise ValueError(f"Missing annotator_id for sample {sample_id!r}.")
        if annotator_id in annotators[sample_id]:
            raise ValueError(
                f"Duplicate response from annotator {annotator_id!r} for {sample_id!r}."
            )
        annotators[sample_id].add(annotator_id)
        votes[sample_id].append(judgment)

    predictions: Dict[str, str] = {}
    if model_predictions:
        for row in load_csv(Path(model_predictions)):
            sample_id = row.get("sample_id", "")
            prediction = row.get("prediction", "").strip().lower()
            if sample_id not in mapping:
                raise ValueError(f"Prediction references unknown sample_id {sample_id!r}.")
            if prediction not in {"positive", "negative"}:
                raise ValueError(f"Invalid model prediction {prediction!r} for {sample_id!r}.")
            if sample_id in predictions:
                raise ValueError(f"Duplicate prediction for sample {sample_id!r}.")
            predictions[sample_id] = prediction

    grouped: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    for sample_id, meta in mapping.items():
        grouped[(meta["engine"], meta["strength"])].append(
            {
                "sample_id": sample_id,
                "gold": meta["original_label"],
                "votes": votes.get(sample_id, []),
                "consensus": _consensus(
                    votes.get(sample_id, []), int(manifest.get("judgments_per_task", 3))
                ),
            }
        )

    conditions: List[Dict[str, object]] = []
    for condition_index, ((engine, strength), items) in enumerate(sorted(grouped.items())):
        resolved_items = [item for item in items if item["consensus"] is not None]
        n = len(resolved_items)
        ambiguous_items = [item for item in items if item["consensus"] == "ambiguous"]
        unresolved_items = [item for item in items if item["consensus"] is None]
        confirmed = [item for item in items if item["consensus"] == item["gold"]]
        flips = [
            item
            for item in items
            if item["consensus"] in {"positive", "negative"} and item["consensus"] != item["gold"]
        ]
        judgments = [judgment for item in items for judgment in item["votes"]]
        judgment_n = len(judgments)
        ambiguous_judgments = sum(j == "ambiguous" for j in judgments)
        missing_prediction_ids = (
            sorted(item["sample_id"] for item in confirmed if item["sample_id"] not in predictions)
            if model_predictions
            else []
        )
        prediction_items = [item for item in confirmed if item["sample_id"] in predictions]
        accuracy = (
            sum(predictions[item["sample_id"]] == item["gold"] for item in prediction_items)
            / len(prediction_items)
            if prediction_items
            else None
        )
        conditions.append(
            {
                "engine": engine,
                "strength": float(strength),
                "sample_count": n,
                "judgment_count": judgment_n,
                "label_flip_count": len(flips),
                "label_flip_rate": round(len(flips) / n, 4) if n else None,
                "label_flip_rate_95_ci": _interval(
                    [float(item in flips) for item in resolved_items],
                    manifest["seed"] + condition_index,
                ),
                "ambiguous_consensus_count": len(ambiguous_items),
                "ambiguous_consensus_rate": round(len(ambiguous_items) / n, 4) if n else None,
                "ambiguous_consensus_rate_95_ci": _interval(
                    [float(item in ambiguous_items) for item in resolved_items],
                    manifest["seed"] + 100 + condition_index,
                ),
                "ambiguous_judgment_count": ambiguous_judgments,
                "ambiguous_judgment_rate": (
                    round(ambiguous_judgments / judgment_n, 4) if judgment_n else None
                ),
                "unresolved_count": len(unresolved_items),
                "confirmed_label_preserving_count": len(confirmed),
                "model_accuracy_label_preserving": (
                    round(accuracy, 4) if accuracy is not None else None
                ),
                "model_accuracy_denominator": len(prediction_items),
                "model_accuracy_95_ci": (
                    _interval(
                        [
                            float(predictions[item["sample_id"]] == item["gold"])
                            for item in prediction_items
                        ],
                        manifest["seed"] + 200 + condition_index,
                    )
                    if prediction_items
                    else [None, None]
                ),
                "excluded_from_label_preserving_accuracy": len(items) - len(prediction_items)
                if model_predictions
                else len(items) - len(confirmed),
                "missing_prediction_count": len(missing_prediction_ids),
                "missing_prediction_sample_ids": missing_prediction_ids,
                "unresolved_sample_ids": [item["sample_id"] for item in unresolved_items],
            }
        )

    return {
        "protocol": manifest["protocol"],
        "preregistration": manifest,
        "annotator_count": len(
            {
                annotator
                for sample_annotators in annotators.values()
                for annotator in sample_annotators
            }
        ),
        "response_count": len(response_rows),
        "conditions": conditions,
        "model_accuracy_note": (
            "Accuracy is reported only for strict-majority positive/negative consensus "
            "matching the original label; ambiguous, flipped, and unresolved items are excluded."
        ),
        "adjudication": (
            "Strict majority across independent ratings is the prespecified consensus rule. "
            "Ties and missing-majority cases remain unresolved; no labels are imputed. "
            "Maintain a separate adjudication log before considering any manual resolution."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/human_eval")
    parser.add_argument(
        "--model-predictions",
        help="Optional CSV with sample_id,prediction columns (prediction: positive or negative).",
    )
    parser.add_argument("--output", help="Optional JSON report destination (defaults to stdout).")
    args = parser.parse_args()
    report = analyze(args.input_dir, args.model_predictions)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
