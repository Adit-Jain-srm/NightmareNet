"""Project-scoped experiment lifecycle operations and paginated run queries."""

import json
from typing import Any, Dict, List, Optional

try:
    from sqlalchemy import func, select
    from sqlalchemy.orm import Session
except ImportError:
    func = None  # type: ignore[assignment]
    select = None  # type: ignore[assignment]
    Session = Any  # type: ignore[assignment,misc]

try:
    from nightmarenet_server.models.tables import Experiment, Project, Run
except ImportError:
    Experiment = None  # type: ignore[assignment,misc]
    Project = None  # type: ignore[assignment,misc]
    Run = None  # type: ignore[assignment,misc]


class ProjectNotFoundError(LookupError):
    """Raised when the target project does not exist."""


class ExperimentNotFoundError(LookupError):
    """Raised when an experiment is not found within the specified project."""


def _require_sqlalchemy() -> None:
    if select is None or Experiment is None or Project is None or Run is None:
        raise RuntimeError(
            "SQLAlchemy and nightmarenet_server.models are required for experiment services."
        )


def _validate_project_id(project_id: str) -> str:
    if not isinstance(project_id, str) or not project_id.strip():
        raise ValueError("project_id must be a non-empty string.")
    return project_id.strip()


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")
    cleaned = name.strip()
    if len(cleaned) > 255:
        raise ValueError("name must be at most 255 characters.")
    return cleaned


def _validate_status(status: str) -> str:
    if not isinstance(status, str) or not status.strip():
        raise ValueError("status must be a non-empty string.")
    cleaned = status.strip()
    if len(cleaned) > 32:
        raise ValueError("status must be at most 32 characters.")
    return cleaned


def _serialize_config(config: Optional[Dict[str, Any]]) -> str:
    if config is None:
        return "{}"
    if not isinstance(config, dict):
        raise ValueError("config must be a dictionary or None.")
    try:
        return json.dumps(config)
    except (TypeError, ValueError) as exc:
        raise ValueError("config must be JSON-serializable.") from exc


def _validate_pagination(limit: int, offset: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer.")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a non-negative integer.")


def create_experiment(
    session: Session,
    *,
    project_id: str,
    name: str,
    config: Optional[Dict[str, Any]] = None,
    status: str = "idle",
) -> Any:
    """Create a new experiment inside the given project transactionally.

    Raises:
        ProjectNotFoundError: If ``project_id`` does not reference an existing project.
        ValueError: If ``project_id``, ``name``, ``status``, or ``config`` is invalid.
    """
    _require_sqlalchemy()
    scoped_project_id = _validate_project_id(project_id)
    cleaned_name = _validate_name(name)
    cleaned_status = _validate_status(status)
    config_json = _serialize_config(config)

    project = session.execute(
        select(Project.id).where(Project.id == scoped_project_id)
    ).scalar_one_or_none()
    if project is None:
        raise ProjectNotFoundError(f"Project '{scoped_project_id}' not found.")

    experiment = Experiment(
        project_id=scoped_project_id,
        name=cleaned_name,
        config_json=config_json,
        status=cleaned_status,
    )
    try:
        session.add(experiment)
        session.flush()
        session.commit()
        session.refresh(experiment)
        return experiment
    except Exception:
        session.rollback()
        raise


def get_experiment(
    session: Session,
    *,
    project_id: str,
    experiment_id: str,
) -> Optional[Any]:
    """Fetch a single experiment strictly scoped to ``project_id``.

    Returns ``None`` if the experiment does not exist or belongs to another project.
    """
    _require_sqlalchemy()
    scoped_project_id = _validate_project_id(project_id)
    stmt = select(Experiment).where(
        Experiment.id == experiment_id,
        Experiment.project_id == scoped_project_id,
    )
    return session.execute(stmt).scalar_one_or_none()


def list_experiments(
    session: Session,
    *,
    project_id: str,
    status: Optional[str] = None,
    name: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> Dict[str, Any]:
    """Return a paginated list of experiments belonging to ``project_id``."""
    _require_sqlalchemy()
    scoped_project_id = _validate_project_id(project_id)
    _validate_pagination(limit, offset)

    filters = [Experiment.project_id == scoped_project_id]
    if status is not None:
        filters.append(Experiment.status == _validate_status(status))
    if name is not None:
        filters.append(Experiment.name == _validate_name(name))

    total = int(session.execute(select(func.count(Experiment.id)).where(*filters)).scalar_one())
    items: List[Any] = list(
        session.execute(
            select(Experiment)
            .where(*filters)
            .order_by(Experiment.created_at.desc(), Experiment.id.asc())
            .limit(limit)
            .offset(offset)
        ).scalars()
    )
    return {
        "items": items,
        "total": total,
        "limit": limit,
        "offset": offset,
    }


def update_experiment(
    session: Session,
    *,
    project_id: str,
    experiment_id: str,
    name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    status: Optional[str] = None,
) -> Any:
    """Update experiment metadata atomically within ``project_id``.

    All inputs are validated before mutating the ORM row, and any database
    failure rolls back the transaction so previous metadata remains intact.

    Raises:
        ExperimentNotFoundError: If no experiment with ``experiment_id`` exists
            in ``project_id``.
        ValueError: If any supplied field fails validation.
    """
    _require_sqlalchemy()
    scoped_project_id = _validate_project_id(project_id)

    # Validate all supplied fields before touching the row or DB state.
    updates: Dict[str, Any] = {}
    if name is not None:
        updates["name"] = _validate_name(name)
    if status is not None:
        updates["status"] = _validate_status(status)
    if config is not None:
        updates["config_json"] = _serialize_config(config)

    experiment = get_experiment(
        session,
        project_id=scoped_project_id,
        experiment_id=experiment_id,
    )
    if experiment is None:
        raise ExperimentNotFoundError(
            f"Experiment '{experiment_id}' not found in project '{scoped_project_id}'."
        )

    if not updates:
        return experiment

    try:
        for field, value in updates.items():
            setattr(experiment, field, value)
        session.flush()
        session.commit()
        session.refresh(experiment)
        return experiment
    except Exception:
        session.rollback()
        raise


def list_project_runs(
    session: Session,
    *,
    project_id: str,
    experiment_id: Optional[str] = None,
    status: Optional[str] = None,
    phase: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> Dict[str, Any]:
    """Return paginated run history strictly scoped to ``project_id``."""
    _require_sqlalchemy()
    scoped_project_id = _validate_project_id(project_id)
    _validate_pagination(limit, offset)

    filters = [Experiment.project_id == scoped_project_id]
    if experiment_id is not None:
        filters.append(Run.experiment_id == experiment_id)
    if status is not None:
        filters.append(Run.status == _validate_status(status))
    if phase is not None:
        filters.append(Run.phase == phase)

    total = int(
        session.execute(
            select(func.count(Run.id))
            .join(Experiment, Run.experiment_id == Experiment.id)
            .where(*filters)
        ).scalar_one()
    )
    items: List[Any] = list(
        session.execute(
            select(Run)
            .join(Experiment, Run.experiment_id == Experiment.id)
            .where(*filters)
            .order_by(Run.started_at.desc(), Run.id.asc())
            .limit(limit)
            .offset(offset)
        ).scalars()
    )
    return {
        "items": items,
        "total": total,
        "limit": limit,
        "offset": offset,
    }
