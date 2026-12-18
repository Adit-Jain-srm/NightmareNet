"""Model comparison logic (baseline vs. trained)."""

from __future__ import annotations

from typing import Any

from nightmarenet.evaluation.evaluator.runners import _estimate_robustness_uncertainty


def compare_results(
    evaluator: Any,
    baseline_results: dict[str, Any],
    trained_results: dict[str, Any],
) -> dict[str, Any]:
    """Produce a comparison between baseline and trained model results.

    Args:
        evaluator: The Evaluator instance.
        baseline_results: Evaluation results from the baseline model.
        trained_results: Evaluation results from the DreamPhase-trained model.

    Returns:
        Dict with side-by-side comparison for each metric, including
        statistical significance testing where applicable.
    """
    comparison: dict[str, Any] = {
        "baseline_label": baseline_results.get("label", "baseline"),
        "trained_label": trained_results.get("label", "dreamphase"),
        "metrics": {},
    }

    for metric_name in evaluator.enabled_metrics:
        baseline = baseline_results.get(metric_name, {})
        trained = trained_results.get(metric_name, {})

        if not baseline and not trained:
            continue

        metric_comparison: dict[str, Any] = {
            "baseline": baseline,
            "trained": trained,
        }

        # Compute deltas for key numeric fields. bool is a subtype of int in Python,
        # so it's explicitly excluded here -- otherwise flags like budget_exceeded
        # would silently get a meaningless numeric delta (e.g. True - False == 1).
        deltas = {}
        for key in baseline:
            baseline_val = baseline.get(key)
            trained_val = trained.get(key)
            if (
                isinstance(baseline_val, (int, float))
                and not isinstance(baseline_val, bool)
                and isinstance(trained_val, (int, float))
                and not isinstance(trained_val, bool)
            ):
                deltas[key] = trained_val - baseline_val
        metric_comparison["deltas"] = deltas

        # Estimate robustness uncertainty using paired seeds or paired examples.
        # When only aggregate per-strength scores exist, suppress inferential significance.
        if metric_name == "robustness":
            significance = _estimate_robustness_uncertainty(
                baseline,
                trained,
                alpha=evaluator.significance_alpha,
            )
            if significance is not None:
                metric_comparison["significance"] = significance

        comparison["metrics"][metric_name] = metric_comparison

    # Backward-compatible top-level robustness summary.
    robustness = comparison["metrics"].get("robustness")
    if robustness:
        trained_auc = robustness.get("trained", {}).get("auc_robustness")
        delta_auc = robustness.get("deltas", {}).get("auc_robustness")

        if trained_auc is not None:
            comparison["robustness_score"] = trained_auc

        if delta_auc is not None:
            comparison["robustness_delta"] = delta_auc

    failure_categories = None
    for res in [
        trained_results.get("failure_categories"),
        trained_results.get("robustness", {}).get("failure_categories")
        if isinstance(trained_results.get("robustness"), dict)
        else None,
        baseline_results.get("failure_categories"),
        baseline_results.get("robustness", {}).get("failure_categories")
        if isinstance(baseline_results.get("robustness"), dict)
        else None,
    ]:
        if res is not None:
            failure_categories = res
            break

    if failure_categories is not None:
        comparison["failure_categories"] = failure_categories

    return comparison
