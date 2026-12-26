# Pipeline metrics serialization

`PipelineMetrics.to_dict()` returns the live metrics snapshot used by callbacks
and as the base of `PipelineRunner.status()`. The sample
[`pipeline-metrics-example.json`](pipeline-metrics-example.json) is a
representative artifact; `tests/test_pipeline.py` serializes a known metrics
fixture and compares its JSON representation with this file.

## Fields

| Key | Meaning and units |
|---|---|
| `status` | Lifecycle label: `idle`, `ingesting`, `preparing`, `training`, `evaluating`, `complete`, `failed`, or `cancelled`. `Pipeline.run()` currently leaves a successful run at `evaluating`; it does not set `complete`. |
| `current_cycle` | Zero-based current training cycle. Defaults to `0` before training. |
| `total_cycles` | Configured training cycle count. Defaults to `0` before training begins. |
| `current_phase` | Current pipeline/training phase name. Starts as an empty string; values include `ingest`, `optimize`, `prepare`, `wake`, `dream`, `nightmare`, `compress`, and `evaluate`. |
| `phase_loss` | Latest training `avg_loss` scalar; loss has no physical unit. For Wake, Dream, and Nightmare, each phase's `avg_loss` is the arithmetic mean of its per-epoch average batch losses. It is not a sum across batches or epochs and is not rounded by `to_dict()`. It starts at `0.0`; after training, it is taken from the final history item, defaulting to `0.0` if that item (currently `compress`) has no `avg_loss`. |
| `progress_pct` | Pipeline progress in percent, rounded to two decimal places. It starts at `0.0`; training progress is mapped into the 15–85% range and evaluation sets it to 88%. The current successful `run()` path does not update it to 100%. |
| `eta_seconds` | Estimated time remaining in seconds, rounded to one decimal place. It starts at `0.0` and the current pipeline does not calculate a live estimate. |
| `history` | Training phase result dictionaries, in execution order (cycle order, then Wake → Dream → Nightmare → Compress). Each record includes `cycle` and `phase`, plus fields returned by that phase such as `avg_loss` or compression statistics. Failures handled by the phase runner do not add a synthetic history record; already completed records remain. |
| `per_cycle_metrics` | Evaluation metric dictionaries appended when a cycle-end evaluation is available. Each entry is the evaluation output for that cycle; entries are kept in cycle order and are not averaged together by the serializer. Accuracy/robustness scores are fractions in the 0–1 range; nested robustness values are keyed by distortion strength. It remains `[]` when no cycle metrics were produced. |
| `error` | `null` when no handled pipeline error has been recorded; otherwise the failure message string. |
| `has_report` | Boolean indicating whether `report_md` exists. The report body is not included in this snapshot. |

The zero and empty defaults are literal serialized values, not missing keys or
`null` placeholders. Other `PipelineMetrics` attributes such as
`baseline_results`, `trained_results`, `comparison`, `report_md`,
`adaption_quality`, and `quality_feedback` are not included by `to_dict()`.

Failures routed through `Pipeline._fail()` set `status` to `failed` and store
the error message before the corresponding phase exception is raised. An
unexpected exception that bypasses `_fail()` can leave `status`, `error`, and
other serialized metrics at their previous values (for example,
`status="training"` and `error=null`).

## Established status keys and wrappers

The legacy status shape uses `status`, `current_cycle`, `total_cycles`,
`current_phase`, `phase_loss`, `progress_pct`, `eta_seconds`, `history`,
`error`, and `has_report`. Keep these names stable for existing consumers.
`PipelineMetrics.to_dict()` additionally emits `per_cycle_metrics`, which was
added later without removing the earlier keys.

`PipelineRunner.status()` returns the metrics dictionary with these runner
fields added:

- `run_id`: the runner's ID.
- `tags`: the runner's tag list.
- `is_running`: whether its background thread is alive.
- `start_time` and `last_heartbeat`: timestamps, or `null` before
  `start()` initializes them.

The HTTP `PipelineStatusResponse` is a separate schema projection: it adds
`run_id` and `is_running` but does not expose `per_cycle_metrics` or the
runner timestamps. See [`schemas.py`](../../nightmarenet/api/schemas.py).
