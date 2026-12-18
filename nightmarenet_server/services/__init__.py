"""Business logic services."""

try:
    from nightmarenet_server.services.experiments import (
        ExperimentNotFoundError,
        ProjectNotFoundError,
        create_experiment,
        get_experiment,
        list_experiments,
        list_project_runs,
        update_experiment,
    )
except ImportError:  # pragma: no cover - optional hosted extras
    ExperimentNotFoundError = None  # type: ignore[assignment,misc]
    ProjectNotFoundError = None  # type: ignore[assignment,misc]
    create_experiment = None  # type: ignore[assignment]
    get_experiment = None  # type: ignore[assignment]
    list_experiments = None  # type: ignore[assignment]
    list_project_runs = None  # type: ignore[assignment]
    update_experiment = None  # type: ignore[assignment]

__all__ = [
    "ExperimentNotFoundError",
    "ProjectNotFoundError",
    "create_experiment",
    "get_experiment",
    "list_experiments",
    "list_project_runs",
    "update_experiment",
]
