"""Batch processing, accumulation loops, inference execution, and metric runners."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from scipy import stats
from torch.utils.data import DataLoader

from nightmarenet.evaluation.calibration import (
    TemperatureScaler,
    compute_ece,
    reliability_diagram_data,
)
from nightmarenet.evaluation.certification import certify_dataset

logger = logging.getLogger(__name__)


def _bootstrap_ci(
    baseline: list[float],
    trained: list[float],
    n_bootstrap: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
    estimand: str = "mean_paired_difference",
    resampling_unit: str = "observation",
) -> dict[str, Any]:
    """Compute bootstrap confidence interval for paired differences.

    Args:
        baseline: List of baseline metric values.
        trained: List of trained metric values (same length as baseline).
        n_bootstrap: Number of bootstrap samples.
        alpha: Significance level for CI (default 0.05 for 95% CI).
        seed: Random seed for reproducibility (default 42).
        estimand: Human-readable description of the quantity being estimated.
        resampling_unit: Unit of independent replication resampled (e.g. "seed", "example").

    Returns:
        Dict with delta_mean, ci_lower, ci_upper, p_value, significant flag,
        and provenance metadata (estimand, resampling_unit, sample_size).
    """
    if len(baseline) != len(trained) or len(baseline) < 2:
        return {
            "delta_mean": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "p_value": 1.0,
            "significant": False,
            "inferential": False,
            "method": "insufficient_data",
            "estimand": estimand,
            "resampling_unit": resampling_unit,
            "sample_size": len(baseline) if len(baseline) == len(trained) else 0,
        }

    baseline_arr = np.array(baseline, dtype=float)
    trained_arr = np.array(trained, dtype=float)
    deltas = trained_arr - baseline_arr
    delta_mean = float(np.mean(deltas))

    # Bootstrap resampling with seeded RNG for reproducibility
    rng = np.random.default_rng(seed)
    n = len(deltas)
    bootstrap_deltas = np.array(
        [np.mean(deltas[rng.choice(n, size=n, replace=True)]) for _ in range(n_bootstrap)]
    )
    ci_lower = float(np.percentile(bootstrap_deltas, 100 * alpha / 2))
    ci_upper = float(np.percentile(bootstrap_deltas, 100 * (1 - alpha / 2)))

    # Paired t-test p-value
    try:
        _, p_value = stats.ttest_rel(trained_arr, baseline_arr)
        p_value = float(p_value)
        # Handle NaN from identical data (zero variance)
        if np.isnan(p_value) or np.isinf(p_value):
            p_value = 1.0
    except Exception:
        p_value = 1.0

    # Significant if CI doesn't include 0 and p < alpha
    significant = (ci_lower > 0 or ci_upper < 0) and p_value < alpha

    return {
        "delta_mean": delta_mean,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value,
        "significant": significant,
        "inferential": True,
        "method": "bootstrap_ci",
        "alpha": alpha,
        "estimand": estimand,
        "resampling_unit": resampling_unit,
        "sample_size": n,
    }


def _summarize_example_grid(
    values: list[float],
    strengths: list[float] | None = None,
) -> float | None:
    """Summarize one example's scores across a strength grid.

    Returns None when a strength grid is supplied but does not align with
    ``values`` (an incomplete/truncated row), so callers can treat the row as
    unavailable instead of silently substituting an unweighted mean. Duplicate
    strength entries are averaged together so repeating a strength adds no extra
    weight or independent evidence.
    """
    arr = np.asarray(values, dtype=float)
    if strengths is None:
        return float(np.mean(arr))
    if len(strengths) != len(values):
        return None

    # Group by unique strength value (sorted) and average duplicates.
    grouped: dict[float, list[float]] = {}
    for s, v in zip(strengths, arr):
        grouped.setdefault(float(s), []).append(float(v))

    unique_strengths = sorted(grouped.keys())
    averaged_scores = [float(np.mean(grouped[s])) for s in unique_strengths]

    if len(unique_strengths) < 2:
        return averaged_scores[0]

    span = unique_strengths[-1] - unique_strengths[0]
    if span <= 0.0:
        return float(np.mean(averaged_scores))

    _trapz_fn = getattr(np, "trapezoid", None)
    if _trapz_fn is None:
        _trapz_fn = np.trapz  # type: ignore[attr-defined]
    return float(_trapz_fn(averaged_scores, unique_strengths) / span)


def _estimate_robustness_uncertainty(
    baseline: dict[str, Any],
    trained: dict[str, Any],
    *,
    n_bootstrap: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Estimate robustness comparison uncertainty from a valid replication unit.

    Precedence:
      1. Paired training run seeds (`per_seed_scores`: {seed: score}).
      2. Paired held-out example IDs resampled jointly across the strength grid
         (`per_example_scores`: {example_id: [score_at_strength, ...]}).
      3. Descriptive-only summary when only aggregate per-strength scores exist
         (no inferential CI, p-value, or significance verdict).

    Returns None when neither paired nor aggregate robustness scores are present.
    """
    # 1. Run-to-run uncertainty across paired seeds.
    bl_seeds = baseline.get("per_seed_scores")
    tr_seeds = trained.get("per_seed_scores")
    if isinstance(bl_seeds, dict) and isinstance(tr_seeds, dict):
        matched_seeds = sorted(
            (set(bl_seeds.keys()) & set(tr_seeds.keys())),
            key=str,
        )
        bl_vals = [float(bl_seeds[s]) for s in matched_seeds]
        tr_vals = [float(tr_seeds[s]) for s in matched_seeds]
        return _bootstrap_ci(
            bl_vals,
            tr_vals,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
            estimand="mean_delta_robustness_per_seed",
            resampling_unit="seed",
        )

    # 2. Within-run uncertainty by resampling matched example IDs jointly across strengths.
    bl_examples = baseline.get("per_example_scores")
    tr_examples = trained.get("per_example_scores")
    if isinstance(bl_examples, dict) and isinstance(tr_examples, dict):
        matched_ids = sorted(
            (set(bl_examples.keys()) & set(tr_examples.keys())),
            key=str,
        )
        bl_strengths = baseline.get("strengths")
        tr_strengths = trained.get("strengths")
        # A per-example AUC comparison is only valid when both runs share the
        # same complete strength grid; otherwise the estimator must not claim AUC.
        has_grid = bl_strengths is not None or tr_strengths is not None
        grids_match = (
            bl_strengths is not None
            and tr_strengths is not None
            and [float(s) for s in bl_strengths] == [float(s) for s in tr_strengths]
        )
        uses_auc = grids_match and len(set(float(s) for s in bl_strengths)) >= 2
        estimand = (
            "delta_normalized_auc_robustness_per_example"
            if uses_auc
            else "mean_delta_robustness_per_example"
        )

        def _unavailable(reason: str) -> dict[str, Any]:
            return {
                "delta_mean": None,
                "ci_lower": None,
                "ci_upper": None,
                "p_value": None,
                "significant": False,
                "inferential": False,
                "method": "unavailable",
                "estimand": estimand,
                "resampling_unit": "example",
                "sample_size": 0,
                "reason": reason,
            }

        if has_grid and not grids_match:
            return _unavailable("Baseline and trained runs do not share the same strength grid.")

        bl_vals = []
        tr_vals = []
        for ex_id in matched_ids:
            bl_row = bl_examples[ex_id]
            tr_row = tr_examples[ex_id]
            if not bl_row or not tr_row:
                continue
            bl_summary = _summarize_example_grid(bl_row, bl_strengths)
            tr_summary = _summarize_example_grid(tr_row, tr_strengths)
            if bl_summary is None or tr_summary is None:
                # A row does not cover the complete strength grid: refuse
                # inference rather than silently summarizing it with a mean.
                return _unavailable(
                    "Paired example rows do not cover the same complete strength grid."
                )
            bl_vals.append(bl_summary)
            tr_vals.append(tr_summary)

        return _bootstrap_ci(
            bl_vals,
            tr_vals,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
            estimand=estimand,
            resampling_unit="example",
        )

    # 3. Aggregate-only fallback: strengths reuse examples, so suppress inference.
    if "accuracies" in baseline:
        baseline_scores = baseline.get("accuracies", [])
        trained_scores = trained.get("accuracies", [])
    else:
        baseline_perplexities = baseline.get("perplexities", [])
        trained_perplexities = trained.get("perplexities", [])
        baseline_scores = (
            [1.0 / max(p, 1e-8) for p in baseline_perplexities] if baseline_perplexities else []
        )
        trained_scores = (
            [1.0 / max(p, 1e-8) for p in trained_perplexities] if trained_perplexities else []
        )

    if not baseline_scores or not trained_scores:
        return None

    lengths_match = len(baseline_scores) == len(trained_scores)
    # Do not report a zero difference when the score lists disagree in length;
    # an unavailable summary is honest, a fabricated 0.0 is not.
    delta_mean = (
        float(
            np.mean(
                np.asarray(trained_scores, dtype=float) - np.asarray(baseline_scores, dtype=float)
            )
        )
        if lengths_match
        else None
    )
    return {
        "delta_mean": delta_mean,
        "ci_lower": None,
        "ci_upper": None,
        "p_value": None,
        "significant": False,
        "inferential": False,
        "method": "descriptive_only",
        "estimand": "mean_delta_across_strengths",
        "resampling_unit": "none",
        "sample_size": 0,
        "n_strengths": len(baseline_scores) if lengths_match else 0,
        "reason": (
            "Only aggregate per-strength scores are available; strengths reuse "
            "examples and are not independent observations."
        ),
    }


def run_certification(
    model: Any,
    tokenizer: Any,
    device: str,
    base_dataset: Any,
    eval_config: dict[str, Any],
    config: dict[str, Any],
    certify_fn: Any = None,
) -> dict[str, Any]:
    """Run certified-robustness verification (randomized smoothing) on a dataset.

    Budget control: `budget` caps the total forward passes for the *estimation*
    stage across the whole run (n * subset_size). If the configured n and
    subset_size would exceed it, n is reduced proportionally (subset_size is left
    alone, since it controls how many samples get any signal at all) and a warning
    is logged.

    Args:
        model: Model to certify.
        tokenizer: Tokenizer for the model.
        device: Device to run certification on.
        base_dataset: Dataset to certify.
        eval_config: Evaluation configuration dictionary.
        config: Full configuration dictionary.
        certify_fn: Optional callable replacing certify_dataset (for mocking/spying).

    Returns:
        Dict with certification results.
    """
    if certify_fn is None:
        certify_fn = certify_dataset

    cert_config = eval_config.get("certification", {})
    n = cert_config.get("n", 1000)
    n0 = cert_config.get("n0", 100)
    subset_size = cert_config.get("subset_size", 50)
    budget = cert_config.get("budget")

    effective_size = subset_size if subset_size is not None else len(base_dataset)
    budget_exceeded = False
    if budget is not None and effective_size > 0 and n * effective_size > budget:
        reduced_n = max(1, budget // effective_size)
        logger.warning(
            "Certification budget exceeded: n=%d * subset_size=%d = %d > budget=%d; "
            "reducing n to %d",
            n,
            effective_size,
            n * effective_size,
            budget,
            reduced_n,
        )
        n = reduced_n
        budget_exceeded = True

    dataset_config = config.get("dataset", {})
    model_config = config.get("model", {})
    cert_result = certify_fn(
        model,
        tokenizer,
        base_dataset,
        text_column=dataset_config.get("text_column", "text"),
        label_column=cert_config.get("label_column", "label"),
        sigma=cert_config.get("sigma", 0.1),
        n=n,
        n0=n0,
        alpha=cert_config.get("alpha", 0.001),
        subset_size=subset_size,
        batch_size=cert_config.get("batch_size", 100),
        max_length=model_config.get("max_length", 128),
        device=device,
    )

    return {
        "certified_radius_mean": cert_result["certified_radius_mean"],
        "certified_radius_median": cert_result["certified_radius_median"],
        "certification_abstain_rate": cert_result["certification_abstain_rate"],
        "certified_accuracy": cert_result["certified_accuracy"],
        "samples_certified": cert_result["n_samples"],
        "budget_exceeded": budget_exceeded,
    }


def run_calibration(
    model: Any,
    device: str,
    dataloader: DataLoader,
    eval_config: dict[str, Any],
) -> dict[str, Any]:
    """Run ECE computation and temperature scaling on the dataloader.

    Args:
        model: Model to calibrate.
        device: Device to run calibration on.
        dataloader: DataLoader for the dataset.
        eval_config: Evaluation configuration dictionary.

    Returns:
        Dict with calibration results.
    """
    model.eval()
    all_logits = []
    all_labels = []

    try:
        with torch.no_grad():
            for batch in dataloader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs

                if "labels" in batch:
                    labels = batch["labels"]
                elif "label" in batch:
                    labels = batch["label"]
                else:
                    continue

                all_logits.append(logits.cpu())
                all_labels.append(labels.cpu())
    except Exception as e:
        logger.error("Error during calibration metrics forward pass: %s", e)
        raise RuntimeError("Error during calibration metrics forward pass") from e

    if not all_logits:
        raise ValueError("No logits or labels found in dataloader for calibration.")

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    n_samples = len(all_logits)
    if n_samples < 2:
        raise ValueError(f"Too few samples for calibration split: {n_samples}")

    # Split into calibration and test set (50/50 split)
    split_idx = n_samples // 2
    calib_logits = all_logits[:split_idx]
    calib_labels = all_labels[:split_idx]
    test_logits = all_logits[split_idx:]
    test_labels = all_labels[split_idx:]

    calibration_cfg = eval_config.get("calibration", {})
    ece_bins = calibration_cfg.get("ece_bins", 15)
    use_scaling = calibration_cfg.get("temperature_scaling", True)

    # Fit TemperatureScaler if enabled
    optimal_temp = 1.0
    if use_scaling:
        scaler = TemperatureScaler()
        optimal_temp = scaler.fit(calib_logits, calib_labels)
        calib_test_logits = scaler.calibrate(test_logits)
    else:
        calib_test_logits = test_logits

    # Compute uncalibrated ECE on test split
    probs_before = torch.softmax(test_logits, dim=-1)
    conf_before, preds_before = probs_before.max(dim=-1)

    ece_before = compute_ece(
        conf_before.numpy(), preds_before.numpy(), test_labels.numpy(), n_bins=ece_bins
    )

    # Compute calibrated/final ECE and reliability data on test split
    probs_after = torch.softmax(calib_test_logits, dim=-1)
    conf_after, preds_after = probs_after.max(dim=-1)

    ece_after = compute_ece(
        conf_after.numpy(), preds_after.numpy(), test_labels.numpy(), n_bins=ece_bins
    )

    rel_data = reliability_diagram_data(
        conf_after.numpy(), preds_after.numpy(), test_labels.numpy(), n_bins=ece_bins
    )

    return {
        "ece_before": ece_before,
        "ece_after": ece_after,
        "optimal_temperature": optimal_temp,
        "bin_confidences": rel_data["bin_confidences"],
        "bin_accuracies": rel_data["bin_accuracies"],
        "bin_counts": rel_data["bin_counts"],
    }
