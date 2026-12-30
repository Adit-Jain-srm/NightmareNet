#!/usr/bin/env python3
"""Select a cycle ceiling from a live convergence study artifact."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

SUPPORTED_MODEL = "distilbert-base-uncased"
REFERENCE_CYCLES = 3
QUALITY_TOLERANCE = 0.005
BUDGET_MULTIPLIER = 1.25
STUDY_SEED = 42


def select_cycle(record: dict[str, Any]) -> dict[str, Any]:
    """Select the cheapest qualifying prefix of a measured study.

    Return the current default when evidence is incomplete or no prefix meets
    both the quality tolerance and the reference runtime budget.
    """
    fallback = {"selected_cycles": REFERENCE_CYCLES, "change_default": False}
    if (
        record.get("source") not in {"cpu_run", "gpu_run"}
        or record.get("model") != SUPPORTED_MODEL
        or record.get("dataset") != "glue/sst2"
        or record.get("evaluation_split") != "validation"
        or record.get("seed") != STUDY_SEED
    ):
        return {
            **fallback,
            "reason": "Live DistilBERT SST-2 validation evidence with seed 42 required.",
        }
    for key in ("actual_train_samples", "actual_eval_samples"):
        count = record.get(key)
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            return {**fallback, "reason": "Positive actual training and evaluation counts required."}
    history = record.get("history", [])
    if not isinstance(history, list) or len(history) < REFERENCE_CYCLES + 1:
        return {**fallback, "reason": "Need the reference and at least one longer run prefix."}

    rows = []
    cumulative = 0.0
    for cycle, item in enumerate(history, start=1):
        try:
            quality = float(item["robustness"])
            clean = float(item["clean_accuracy"])
            seconds = float(item["elapsed_seconds"])
            if (
                item["cycle"] != cycle
                or not all(math.isfinite(v) for v in (quality, clean, seconds))
                or not 0 <= quality <= 1
                or not 0 <= clean <= 1
                or seconds <= 0
            ):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            return {**fallback, "reason": "Invalid or incomplete per-cycle measurements."}
        cumulative += seconds
        rows.append(
            {
                "cycle": cycle,
                "robustness": quality,
                "clean_accuracy": clean,
                "cumulative_seconds": cumulative,
            }
        )

    budget = rows[REFERENCE_CYCLES - 1]["cumulative_seconds"] * BUDGET_MULTIPLIER
    target = max(row["robustness"] for row in rows) - QUALITY_TOLERANCE
    eligible = [
        row
        for row in rows
        if row["robustness"] >= target - 1e-12 and row["cumulative_seconds"] <= budget
    ]
    if not eligible:
        return {
            **fallback,
            "reason": "No measured prefix meets both constraints.",
            "budget_seconds": budget,
            "target_robustness": target,
            "rows": rows,
        }
    selected = eligible[0]["cycle"]
    return {
        "selected_cycles": selected,
        "change_default": selected != REFERENCE_CYCLES,
        "reason": "Earliest prefix within quality tolerance and runtime budget.",
        "budget_seconds": budget,
        "target_robustness": target,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path, help="Live convergence study JSON")
    parser.add_argument("--output", type=Path, help="Optional decision JSON path")
    args = parser.parse_args()
    record = json.loads(args.artifact.read_text(encoding="utf-8"))
    decision = select_cycle(record)
    decision["artifact"] = str(args.artifact)
    result = json.dumps(decision, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
