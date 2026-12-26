"""Application service for managing hosted pipeline runs."""

from typing import Any, Mapping, Optional, Protocol


class PipelineRun(Protocol):
    """Runner operations used by the pipeline service."""

    id: str
    pipeline: Any

    def start(self, **ingest_kwargs: Any) -> str: ...

    def status(self) -> dict[str, Any]: ...

    def cancel(self) -> None: ...


class RunnerBackend(Protocol):
    """Backend that creates and looks up concrete pipeline runners."""

    def create_runner(self, pipeline: Any) -> PipelineRun: ...

    def register_runner(self, runner: PipelineRun) -> str: ...

    def get_runner(self, run_id: str) -> Optional[PipelineRun]: ...


class PipelineRunNotFoundError(LookupError):
    """Raised when a requested run ID is absent from the runner backend."""

    def __init__(self, run_id: str) -> None:
        super().__init__(f"Pipeline run '{run_id}' not found")
        self.run_id = run_id


class GlobalRunnerBackend:
    """Adapter for the standalone PipelineRunner registry."""

    def create_runner(self, pipeline: Any) -> PipelineRun:
        from nightmarenet.pipeline_runner import PipelineRunner

        return PipelineRunner(pipeline)

    def register_runner(self, runner: PipelineRun) -> str:
        from nightmarenet.pipeline_runner import register_runner

        return register_runner(runner)  # type: ignore[arg-type]

    def get_runner(self, run_id: str) -> Optional[PipelineRun]:
        from nightmarenet.pipeline_runner import get_runner

        return get_runner(run_id)


class PipelineService:
    """Start and manage pipeline runs through an injected runner backend.

    The service leaves persistence, capacity management, and execution details
    to its backend while providing one lifecycle boundary for API callers.
    """

    def __init__(self, backend: Optional[RunnerBackend] = None) -> None:
        self._backend = backend if backend is not None else GlobalRunnerBackend()

    def start(
        self,
        pipeline: Any,
        ingest_kwargs: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Register and start a pipeline, returning its initial status.

        Raises:
            RuntimeError: If the backend cannot register another run.
        """
        runner = self._backend.create_runner(pipeline)
        self._backend.register_runner(runner)
        runner.start(**dict(ingest_kwargs))
        return runner.status()

    def get_runner(self, run_id: str) -> PipelineRun:
        """Return a run handle or raise ``PipelineRunNotFoundError``."""
        runner = self._backend.get_runner(run_id)
        if runner is None:
            raise PipelineRunNotFoundError(run_id)
        return runner

    def status(self, run_id: str) -> dict[str, Any]:
        """Return the current status for a known run."""
        return self.get_runner(run_id).status()

    def cancel(self, run_id: str) -> dict[str, Any]:
        """Request cancellation and return the runner's current status.

        The backend may finish cancellation asynchronously; callers can poll
        ``status`` until the run reports its terminal cancelled state.
        """
        runner = self.get_runner(run_id)
        runner.cancel()
        return runner.status()
