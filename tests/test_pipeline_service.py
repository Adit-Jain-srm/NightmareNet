"""Tests for the hosted pipeline lifecycle service."""

from typing import Any, Optional

import pytest

from nightmarenet.api.pipeline_service import PipelineRunNotFoundError, PipelineService


class _FakeRunner:
    def __init__(self, pipeline: Any, run_id: str = "run-1") -> None:
        self.id = run_id
        self.pipeline = pipeline
        self.state = "created"
        self.start_kwargs: dict[str, Any] = {}

    def start(self, **ingest_kwargs: Any) -> str:
        self.start_kwargs = ingest_kwargs
        self.state = "running"
        return self.id

    def status(self) -> dict[str, Any]:
        return {"run_id": self.id, "status": self.state, "is_running": self.state == "running"}

    def cancel(self) -> None:
        if self.state == "running":
            self.state = "cancelled"


class _FakeBackend:
    def __init__(self) -> None:
        self.runners: dict[str, _FakeRunner] = {}
        self.created: list[Any] = []

    def create_runner(self, pipeline: Any) -> _FakeRunner:
        self.created.append(pipeline)
        return _FakeRunner(pipeline)

    def register_runner(self, runner: _FakeRunner) -> str:
        self.runners[runner.id] = runner
        return runner.id

    def get_runner(self, run_id: str) -> Optional[_FakeRunner]:
        return self.runners.get(run_id)


def test_service_delegates_start_status_and_cancel_to_backend() -> None:
    backend = _FakeBackend()
    service = PipelineService(backend)
    pipeline = object()

    status = service.start(pipeline, {"text_content": "sample"})

    assert backend.created == [pipeline]
    assert status == {"run_id": "run-1", "status": "running", "is_running": True}
    assert backend.runners["run-1"].start_kwargs == {"text_content": "sample"}
    assert service.status("run-1")["status"] == "running"

    cancelled = service.cancel("run-1")

    assert cancelled == {"run_id": "run-1", "status": "cancelled", "is_running": False}


@pytest.mark.parametrize("operation", ["status", "cancel"])
def test_service_raises_for_unknown_run(operation: str) -> None:
    service = PipelineService(_FakeBackend())

    with pytest.raises(PipelineRunNotFoundError, match="missing-run"):
        getattr(service, operation)("missing-run")
