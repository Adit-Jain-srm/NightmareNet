"""Background runner for the NightmareNet pipeline.

Executes a ``Pipeline`` in a background thread with event streaming
for WebSocket / SSE integration.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from nightmarenet.exceptions import PipelinePhaseError

if TYPE_CHECKING:
    from nightmarenet.pipeline import Pipeline

try:
    from opentelemetry import context as otel_context  # type: ignore
except ImportError:
    otel_context = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_GPU_SAMPLE_INTERVAL = 30  # seconds

# Tag validation regex: alphanumeric and hyphens only
_TAG_REGEX = re.compile(r"^[a-zA-Z0-9\-]+$")


def _validate_tags(tags: Any) -> list[str]:
    """Validate and normalize run tags.

    Requirements:
    - Must be a list of strings.
    - Max 20 tags per run.
    - Max 50 characters per tag.
    - Alphanumeric + hyphens only.
    """
    if tags is None:
        return []
    if not isinstance(tags, (list, tuple)):
        raise TypeError("Tags must be a list of strings.")

    if len(tags) > 20:
        raise ValueError("A run can have at most 20 tags.")

    validated = []
    for tag in tags:
        if not isinstance(tag, str):
            raise TypeError("Each tag must be a string.")
        if len(tag) > 50:
            raise ValueError("Each tag must be at most 50 characters long.")
        if not _TAG_REGEX.match(tag):
            raise ValueError(
                f"Invalid tag '{tag}': tags may only contain alphanumeric characters and hyphens."
            )
        validated.append(tag)
    return validated


def _gpu_sample_loop(stop_event: threading.Event, interval: float = _GPU_SAMPLE_INTERVAL) -> None:
    """Periodically record GPU utilization until stop_event is set."""
    from nightmarenet.utils.telemetry import _sample_gpu_utilization, record_metric

    while not stop_event.is_set():
        util = _sample_gpu_utilization()
        if util is not None:
            record_metric("gpu_utilization", util)
        stop_event.wait(interval)


class PipelineRunner:
    """Runs a Pipeline in a daemon thread, streaming events via callback.

    Usage::

        runner = PipelineRunner(pipeline, tags=["baseline"])
        runner.start(urls=["https://..."])
        runner.status()  # -> dict
        runner.cancel()

    Args:
        pipeline: Configured Pipeline instance.
        on_event: Optional event callback ``fn(event_dict)`` for WebSocket.
        tags: Optional list of string tags for the run.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        on_event: Optional[Callable[[dict], None]] = None,
        tags: Optional[list[str]] = None,
        parent_run_id: Optional[str] = None,
        resume_from: Optional[str] = None,
    ) -> None:
        self.id = str(uuid.uuid4())
        self.pipeline = pipeline
        self.pipeline.run_id = self.id
        if hasattr(self.pipeline, "set_run_id"):
            self.pipeline.set_run_id(self.id)
        self.parent_run_id = parent_run_id
        self.resume_from = resume_from
        self.on_event = on_event
        self.tags = _validate_tags(tags)
        self._thread: Optional[threading.Thread] = None
        self._cancel_event = threading.Event()

        # Wire event callback into the pipeline
        if on_event:
            self.pipeline.on_event = on_event

    def start(self, **ingest_kwargs: Any) -> str:
        """Launch the pipeline in a background thread.

        Accepts the same keyword arguments as ``Pipeline.ingest()``.

        Returns:
            The run ID.
        """
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("Pipeline is already running.")

        self._cancel_event.clear()
        self._start_time = time.time()
        self._last_heartbeat = self._start_time

        # Persist initial run state with tags
        _persist_run_state(
            self.id,
            self.pipeline.config,
            "running",
            self._start_time,
            self.tags,
            ingest_kwargs=ingest_kwargs,
            parent_run_id=self.parent_run_id,
            resume_from=self.resume_from,
        )
        parent_context = otel_context.get_current() if otel_context is not None else None

        def _run() -> None:
            token = None
            stop_gpu = threading.Event()

            if otel_context is not None and parent_context is not None:
                token = otel_context.attach(parent_context)

            gpu_thread = threading.Thread(
                target=_gpu_sample_loop,
                args=(stop_gpu,),
                daemon=True,
                name=f"gpu-sampler-{self.id}",
            )
            gpu_thread.start()

            try:
                self._last_heartbeat = time.time()
                _update_run_state(self.id, "ingesting", self._last_heartbeat)
                self.pipeline.ingest(**ingest_kwargs)
                if self._cancel_event.is_set():
                    _update_run_state(self.id, "cancelled", time.time())
                    return
                self._last_heartbeat = time.time()
                _update_run_state(self.id, "preparing", self._last_heartbeat)
                self.pipeline.prepare()
                if self._cancel_event.is_set():
                    _update_run_state(self.id, "cancelled", time.time())
                    return
                self._last_heartbeat = time.time()
                _update_run_state(self.id, "training", self._last_heartbeat)
                self.pipeline.train()
                if self._cancel_event.is_set():
                    _update_run_state(self.id, "cancelled", time.time())
                    return
                self._last_heartbeat = time.time()
                _update_run_state(self.id, "evaluating", self._last_heartbeat)
                self.pipeline.evaluate()
                _update_run_state(
                    self.id,
                    "complete",
                    time.time(),
                    self.pipeline.metrics.to_dict(),
                )

            except PipelinePhaseError as e:
                logger.error(
                    "Pipeline run %s failed in phase '%s': %s",
                    self.id,
                    e.phase,
                    e,
                )
                _update_run_state(
                    self.id,
                    "failed",
                    time.time(),
                    self.pipeline.metrics.to_dict(),
                )

            except Exception:
                logger.exception("Pipeline run %s failed unexpectedly", self.id)
                _update_run_state(
                    self.id,
                    "failed",
                    time.time(),
                    self.pipeline.metrics.to_dict(),
                )

            finally:
                stop_gpu.set()
                gpu_thread.join(timeout=2)
                if token is not None:
                    otel_context.detach(token)

        self._thread = threading.Thread(target=_run, daemon=True, name=f"pipeline-{self.id}")
        self._thread.start()
        logger.info("Pipeline %s started.", self.id)
        return self.id

    def cancel(self) -> None:
        """Request cancellation of a running pipeline."""
        self._cancel_event.set()
        self.pipeline.cancel()
        logger.info("Pipeline %s cancellation requested.", self.id)

    def status(self) -> dict:
        """Return the current pipeline metrics and metadata as a dict."""
        data = self.pipeline.metrics.to_dict()
        data["run_id"] = self.id
        data["tags"] = self.tags
        data["is_running"] = self._thread is not None and self._thread.is_alive()
        data["start_time"] = getattr(self, "_start_time", None)
        data["last_heartbeat"] = getattr(self, "_last_heartbeat", None)
        if self.parent_run_id is not None:
            data["parent_run_id"] = self.parent_run_id
            data["resume_from"] = self.resume_from
        return data

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()


# ------------------------------------------------------------------
# Global runner registry (for multi-pipeline API support)
# ------------------------------------------------------------------

_runners: dict[str, PipelineRunner] = {}
_runners_lock = threading.Lock()
_MAX_RUNNERS = int(os.environ.get("NIGHTMARENET_MAX_PIPELINE_RUNNERS", "64"))


def register_runner(runner: PipelineRunner) -> str:
    """Register a runner and return its ID.

    Evicts completed (not running) entries when the registry would exceed
    :envvar:`NIGHTMARENET_MAX_PIPELINE_RUNNERS` (default 64). If the cap is
    reached and every registered run is still active, raises ``RuntimeError``.
    Also evicts runs older than 30 days from disk periodically.
    """
    # Periodically evict old runs from disk
    evict_old_runs()
    with _runners_lock:
        while len(_runners) >= _MAX_RUNNERS:
            for rid, r in list(_runners.items()):
                if not r.is_running:
                    del _runners[rid]
                    logger.info("Evicted completed pipeline runner %s (registry cap).", rid)
                    break
            else:
                msg = (
                    f"Pipeline runner registry at capacity ({_MAX_RUNNERS}) and all "
                    "registered runs are still active"
                )
                raise RuntimeError(msg) from None
        _runners[runner.id] = runner
    return runner.id


def get_runner(run_id: str) -> Optional[PipelineRunner]:
    """Retrieve a runner by ID."""
    with _runners_lock:
        return _runners.get(run_id)


def _resolve_resume_checkpoint(
    run_id: str, config: dict[str, Any], checkpoint_path: Optional[str]
) -> Path:
    """Choose the latest phase checkpoint or use an explicitly supplied path."""
    if checkpoint_path:
        return Path(checkpoint_path)

    root = Path(config.get("training", {}).get("checkpoint_dir", "checkpoints")) / run_id
    phase_order = {"wake": 0, "dream": 1, "nightmare": 2, "compress": 3}
    candidates = []
    if root.is_dir():
        for path in root.iterdir():
            match = re.fullmatch(r"cycle-(\d+)-(wake|dream|nightmare|compress)", path.name)
            if path.is_dir() and match:
                metadata_path = path / "metadata.json"
                if metadata_path.is_file():
                    with metadata_path.open(encoding="utf-8") as f:
                        metadata = json.load(f)
                    if metadata.get("phase_completed") is False:
                        continue
                candidates.append((int(match.group(1)), phase_order[match.group(2)], path))
    if not candidates:
        raise ValueError(f"No phase checkpoint found for run '{run_id}'.")
    return max(candidates, key=lambda item: (item[0], item[1]))[2]


def _validate_resume_checkpoint(path: Path, run_id: str, config: dict[str, Any]) -> None:
    """Validate the saved phase and training state before creating a new run."""
    from nightmarenet.distributed.checkpoint import (
        compute_config_hash,
        validate_checkpoint_integrity,
    )

    try:
        metadata = validate_checkpoint_integrity(str(path), config)
    except FileNotFoundError as exc:
        raise ValueError(f"Checkpoint not found: {path}") from exc
    if metadata.get("run_id") not in (None, run_id):
        raise ValueError("Checkpoint belongs to a different run.")
    if metadata["config_hash"] != compute_config_hash(config):
        raise ValueError("Checkpoint configuration does not match the persisted run.")
    if metadata["phase"] not in ("wake", "dream", "nightmare", "compress"):
        raise ValueError("Checkpoint has an invalid training phase.")
    if not isinstance(metadata["cycle"], int) or metadata["cycle"] < 0:
        raise ValueError("Checkpoint has an invalid training cycle.")
    state_path = path / "training_state.pt"
    if not state_path.is_file() or (
        metadata.get("run_id") is not None
        and "training_state.pt" not in metadata.get("file_hashes", {})
    ):
        raise ValueError("Checkpoint is missing validated training state.")

    import torch

    try:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("Checkpoint training state could not be loaded.") from exc
    if (
        not isinstance(state, dict)
        or state.get("cycle") != metadata["cycle"]
        or state.get("phase") != metadata["phase"]
        or state.get("phase_completed") is False
        or not isinstance(state.get("history"), list)
        or not isinstance(state.get("optimizer_state_dict"), dict)
    ):
        raise ValueError("Checkpoint training state does not match its phase metadata.")


def _create_resume_pipeline(config: dict[str, Any]) -> Pipeline:
    from nightmarenet.pipeline import Pipeline

    return Pipeline(config=config)


def resume_persisted_run(
    run_id: str,
    *,
    checkpoint_path: Optional[str] = None,
    ingest_kwargs: Optional[dict[str, Any]] = None,
) -> PipelineRunner:
    """Start a new run from an interrupted run's latest validated checkpoint.

    The original record and artifacts remain unchanged. Older records without
    ingestion inputs require ``ingest_kwargs``. An explicit checkpoint path can
    be used for older checkpoints stored outside the run's directory.
    """
    if not run_id or Path(run_id).name != run_id or "\\" in run_id:
        raise ValueError("Invalid run ID.")
    run_file = _get_runs_dir() / f"{run_id}.json"
    if not run_file.is_file():
        raise FileNotFoundError(f"Persisted run '{run_id}' not found.")
    with run_file.open(encoding="utf-8") as f:
        state = json.load(f)
    if state.get("run_id") != run_id or state.get("status") != "interrupted":
        raise ValueError("Only persisted interrupted runs can be resumed.")
    active = get_runner(run_id)
    if active is not None and active.is_running:
        raise ValueError("The original run is still running.")
    config = state.get("config")
    if not isinstance(config, dict):
        raise ValueError("Persisted run is missing its configuration.")
    inputs = ingest_kwargs if ingest_kwargs is not None else state.get("ingest_kwargs")
    allowed = {"urls", "file_path", "text_content", "hf_dataset", "hf_subset"}
    sources = {"urls", "file_path", "text_content", "hf_dataset"}
    if (
        not isinstance(inputs, dict)
        or set(inputs) - allowed
        or sum(bool(inputs.get(key)) for key in sources) != 1
    ):
        raise ValueError("Provide the original ingestion inputs to resume this run.")

    checkpoint = _resolve_resume_checkpoint(run_id, config, checkpoint_path)
    _validate_resume_checkpoint(checkpoint, run_id, config)

    # Keep the stored configuration intact and restore through Trainer's existing path.
    resume_config = dict(config)
    resume_config["training"] = dict(config.get("training", {}))
    resume_config["training"]["resume_from"] = str(checkpoint)
    pipeline = _create_resume_pipeline(resume_config)
    runner = PipelineRunner(
        pipeline, tags=state.get("tags"), parent_run_id=run_id, resume_from=str(checkpoint)
    )
    register_runner(runner)
    runner.start(**inputs)
    return runner


def list_runners() -> list[dict]:
    """Return status of all registered runners."""
    with _runners_lock:
        return [r.status() for r in list(_runners.values())]


def list_all_runs(include_historical: bool = True) -> list[dict]:
    """Return status of all runs, including historical ones from disk.

    Args:
        include_historical: If True, include completed/failed runs from disk.

    Returns:
        List of run status dicts.
    """
    with _runners_lock:
        runners_snapshot = list(_runners.values())
        active_ids = set(_runners.keys())

    runs = [r.status() for r in runners_snapshot]

    if include_historical:
        runs_dir = _get_runs_dir()
        if runs_dir.exists():
            for run_file in runs_dir.glob("*.json"):
                run_id = run_file.stem
                # Skip if already in active registry
                if run_id in active_ids:
                    continue
                try:
                    with open(run_file, encoding="utf-8") as f:
                        data = json.load(f)
                    # Ensure backward compatibility for runs without tags field
                    if "tags" not in data:
                        data["tags"] = []
                    # Add is_running=False for historical runs
                    data["is_running"] = False
                    runs.append(data)
                except Exception:
                    logger.debug("Failed to load run state from %s", run_file)

    return runs


def _atomic_write_json(file_path: Path, data: dict) -> None:
    """Atomically write JSON data to a file.

    Uses a temporary file and os.replace to ensure atomic writes,
    preventing corruption if the process crashes mid-write.
    """
    tmp_fd, tmp_path = tempfile.mkstemp(dir=str(file_path.parent), suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, str(file_path))
    except Exception:
        # Clean up temp file on error
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        raise


# ------------------------------------------------------------------
# File-based persistence
# ------------------------------------------------------------------

_RUNS_DIR_ENV = "NIGHTMARENET_RUNS_DIR"
_DEFAULT_RUNS_DIR = "runs"


def _get_runs_dir() -> Path:
    """Get the directory for storing run state files.

    Uses NIGHTMARENET_RUNS_DIR environment variable if set, otherwise
    defaults to './runs' relative to the current working directory.
    In production, set NIGHTMARENET_RUNS_DIR to a persistent location
    (e.g., the same directory as tracking.output_dir).
    """
    runs_dir = Path(os.environ.get(_RUNS_DIR_ENV, _DEFAULT_RUNS_DIR))
    runs_dir.mkdir(parents=True, exist_ok=True)
    return runs_dir


def _persist_run_state(
    run_id: str,
    config: dict,
    status: str,
    timestamp: float,
    tags: Optional[list[str]] = None,
    *,
    ingest_kwargs: Optional[dict[str, Any]] = None,
    parent_run_id: Optional[str] = None,
    resume_from: Optional[str] = None,
) -> None:
    """Persist initial run state to disk with tags."""
    runs_dir = _get_runs_dir()
    run_file = runs_dir / f"{run_id}.json"

    state = {
        "run_id": run_id,
        "status": status,
        "config": config,
        "tags": tags if tags is not None else [],
        "start_time": timestamp,
        "last_heartbeat": timestamp,
        "metrics": {},
    }
    if ingest_kwargs is not None:
        state["ingest_kwargs"] = ingest_kwargs
    if parent_run_id is not None:
        state["parent_run_id"] = parent_run_id
        state["resume_from"] = resume_from

    _atomic_write_json(run_file, state)
    logger.debug("Persisted run state for %s to %s", run_id, run_file)


def _update_run_state(
    run_id: str,
    status: str,
    timestamp: float,
    metrics: Optional[dict] = None,
) -> None:
    """Update run state on disk."""
    runs_dir = _get_runs_dir()
    run_file = runs_dir / f"{run_id}.json"

    if not run_file.exists():
        logger.warning("Run state file %s not found for update", run_file)
        return

    try:
        with open(run_file, encoding="utf-8") as f:
            state = json.load(f)

        state["status"] = status
        state["last_heartbeat"] = timestamp
        if metrics:
            state["metrics"] = metrics

        _atomic_write_json(run_file, state)
    except Exception:
        logger.debug("Failed to update run state for %s", run_id)


def load_persisted_runs() -> None:
    """Load persisted runs from disk and recover state.

    Marks stale 'running' entries as 'interrupted'.
    Evicts runs older than 30 days.
    """
    runs_dir = _get_runs_dir()
    if runs_dir.exists():
        now = time.time()
        stale_threshold = 300  # 5 minutes in seconds
        age_threshold = 30 * 24 * 3600  # 30 days in seconds

        for run_file in runs_dir.glob("*.json"):
            try:
                with open(run_file, encoding="utf-8") as f:
                    state = json.load(f)

                run_id = state.get("run_id")
                status = state.get("status")
                start_time = state.get("start_time", 0)
                last_heartbeat = state.get("last_heartbeat", 0)

                # Evict old runs
                if now - start_time > age_threshold:
                    run_file.unlink()
                    logger.info("Evicted old run %s (age > 30 days)", run_id)
                    continue

                # Ensure backward compatibility for tags field
                if "tags" not in state:
                    state["tags"] = []
                    _atomic_write_json(run_file, state)

                # Detect stale running runs
                active_statuses = {
                    "running",
                    "ingesting",
                    "preparing",
                    "training",
                    "evaluating",
                }
                if status in active_statuses and (now - last_heartbeat > stale_threshold):
                    state["status"] = "interrupted"
                    _atomic_write_json(run_file, state)
                    logger.info("Marked stale run %s as interrupted", run_id)

            except Exception:
                logger.debug("Failed to load run state from %s", run_file)

        logger.info("Loaded persisted runs from %s", runs_dir)


def evict_old_runs() -> None:
    """Evict runs older than 30 days from disk."""
    runs_dir = _get_runs_dir()
    if not runs_dir.exists():
        return

    now = time.time()
    age_threshold = 30 * 24 * 3600  # 30 days in seconds

    for run_file in runs_dir.glob("*.json"):
        try:
            with open(run_file, encoding="utf-8") as f:
                state = json.load(f)

            start_time = state.get("start_time", 0)
            if now - start_time > age_threshold:
                run_file.unlink()
                logger.info("Evicted old run %s (age > 30 days)", state.get("run_id"))
        except Exception:
            logger.debug("Failed to evict run %s", run_file)
