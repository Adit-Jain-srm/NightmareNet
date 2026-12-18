"""Isolated database tests for project-scoped experiment lifecycle and run queries."""

import json
from datetime import datetime, timedelta, timezone

import pytest

sqlalchemy = pytest.importorskip("sqlalchemy")
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.exc import IntegrityError  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from nightmarenet_server.models.base import Base  # noqa: E402
from nightmarenet_server.models.tables import Org, Project, Run  # noqa: E402
from nightmarenet_server.services import (  # noqa: E402
    ExperimentNotFoundError,
    ProjectNotFoundError,
    create_experiment,
    get_experiment,
    list_experiments,
    list_project_runs,
    update_experiment,
)


@pytest.fixture()
def db_session():
    """Yield an isolated in-memory SQLite session with all hosted tables."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def seeded_projects(db_session):
    """Seed one org with two projects."""
    org = Org(name="Test Org")
    db_session.add(org)
    db_session.flush()

    project_a = Project(org_id=org.id, name="Alpha")
    project_b = Project(org_id=org.id, name="Beta")
    db_session.add_all([project_a, project_b])
    db_session.commit()
    db_session.refresh(project_a)
    db_session.refresh(project_b)
    return project_a, project_b


class TestExperimentLifecycle:
    def test_create_read_update_transitions(self, db_session, seeded_projects):
        project_a, _ = seeded_projects

        created = create_experiment(
            db_session,
            project_id=project_a.id,
            name="  baseline-run  ",
            config={"lr": 1e-4, "epochs": 3},
            status="idle",
        )
        assert created.id is not None
        assert created.project_id == project_a.id
        assert created.name == "baseline-run"
        assert json.loads(created.config_json) == {"lr": 1e-4, "epochs": 3}
        assert created.status == "idle"

        fetched = get_experiment(
            db_session,
            project_id=project_a.id,
            experiment_id=created.id,
        )
        assert fetched is not None
        assert fetched.id == created.id

        updated = update_experiment(
            db_session,
            project_id=project_a.id,
            experiment_id=created.id,
            name="baseline-v2",
            config={"lr": 5e-5, "epochs": 5},
            status="running",
        )
        assert updated.name == "baseline-v2"
        assert updated.status == "running"
        assert json.loads(updated.config_json) == {"lr": 5e-5, "epochs": 5}

        # Empty update returns the existing row unchanged.
        noop = update_experiment(
            db_session,
            project_id=project_a.id,
            experiment_id=created.id,
        )
        assert noop.name == "baseline-v2"
        assert noop.status == "running"

    def test_create_missing_project_raises(self, db_session):
        with pytest.raises(ProjectNotFoundError):
            create_experiment(
                db_session,
                project_id="nonexistent-project",
                name="orphan-exp",
            )

    def test_cross_project_isolation_with_overlapping_names(self, db_session, seeded_projects):
        project_a, project_b = seeded_projects

        exp_a1 = create_experiment(
            db_session,
            project_id=project_a.id,
            name="shared-name",
            config={"owner": "alpha"},
            status="idle",
        )
        exp_a2 = create_experiment(
            db_session,
            project_id=project_a.id,
            name="alpha-only",
            status="completed",
        )
        exp_b1 = create_experiment(
            db_session,
            project_id=project_b.id,
            name="shared-name",
            config={"owner": "beta"},
            status="idle",
        )

        # Direct lookup is strictly project-scoped.
        assert get_experiment(db_session, project_id=project_a.id, experiment_id=exp_b1.id) is None
        assert get_experiment(db_session, project_id=project_b.id, experiment_id=exp_a1.id) is None

        # Filtering by overlapping name returns only the scoped project's row.
        res_a = list_experiments(db_session, project_id=project_a.id, name="shared-name")
        res_b = list_experiments(db_session, project_id=project_b.id, name="shared-name")
        assert res_a["total"] == 1
        assert [e.id for e in res_a["items"]] == [exp_a1.id]
        assert json.loads(res_a["items"][0].config_json) == {"owner": "alpha"}

        assert res_b["total"] == 1
        assert [e.id for e in res_b["items"]] == [exp_b1.id]
        assert json.loads(res_b["items"][0].config_json) == {"owner": "beta"}

        # Cross-project update fails and leaves the target untouched.
        with pytest.raises(ExperimentNotFoundError):
            update_experiment(
                db_session,
                project_id=project_a.id,
                experiment_id=exp_b1.id,
                name="hijacked",
            )
        refreshed_b = get_experiment(
            db_session,
            project_id=project_b.id,
            experiment_id=exp_b1.id,
        )
        assert refreshed_b is not None
        assert refreshed_b.name == "shared-name"

        # Status filtering + pagination are scoped to project A.
        all_a = list_experiments(db_session, project_id=project_a.id, limit=1, offset=0)
        assert all_a["total"] == 2
        assert len(all_a["items"]) == 1
        completed_a = list_experiments(db_session, project_id=project_a.id, status="completed")
        assert [e.id for e in completed_a["items"]] == [exp_a2.id]

    def test_failed_update_validation_leaves_metadata_intact(self, db_session, seeded_projects):
        project_a, _ = seeded_projects
        exp = create_experiment(
            db_session,
            project_id=project_a.id,
            name="stable-exp",
            config={"seed": 42},
            status="idle",
        )

        # Valid name + invalid non-serializable config must not partially mutate.
        with pytest.raises(ValueError, match="JSON-serializable"):
            update_experiment(
                db_session,
                project_id=project_a.id,
                experiment_id=exp.id,
                name="new-name",
                status="running",
                config={"bad": object()},
            )

        reloaded = get_experiment(db_session, project_id=project_a.id, experiment_id=exp.id)
        assert reloaded is not None
        assert reloaded.name == "stable-exp"
        assert reloaded.status == "idle"
        assert json.loads(reloaded.config_json) == {"seed": 42}

    def test_failed_update_commit_rolls_back_metadata(
        self, db_session, seeded_projects, monkeypatch
    ):
        project_a, _ = seeded_projects
        exp = create_experiment(
            db_session,
            project_id=project_a.id,
            name="original-name",
            config={"k": "v"},
            status="idle",
        )

        def fail_commit():
            raise IntegrityError("UPDATE experiments", {}, Exception("simulated failure"))

        monkeypatch.setattr(db_session, "commit", fail_commit)

        with pytest.raises(IntegrityError):
            update_experiment(
                db_session,
                project_id=project_a.id,
                experiment_id=exp.id,
                name="corrupted-name",
                config={"k": "changed"},
                status="failed",
            )

        monkeypatch.undo()
        reloaded = get_experiment(db_session, project_id=project_a.id, experiment_id=exp.id)
        assert reloaded is not None
        assert reloaded.name == "original-name"
        assert reloaded.status == "idle"
        assert json.loads(reloaded.config_json) == {"k": "v"}

    def test_invalid_inputs_raise_value_error(self, db_session, seeded_projects):
        project_a, _ = seeded_projects
        with pytest.raises(ValueError, match="project_id"):
            create_experiment(db_session, project_id="  ", name="exp")
        with pytest.raises(ValueError, match="name"):
            create_experiment(db_session, project_id=project_a.id, name="   ")
        with pytest.raises(ValueError, match="status"):
            create_experiment(db_session, project_id=project_a.id, name="exp", status="x" * 33)
        with pytest.raises(ValueError, match="config"):
            create_experiment(db_session, project_id=project_a.id, name="exp", config=["not-dict"])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="limit"):
            list_experiments(db_session, project_id=project_a.id, limit=0)
        with pytest.raises(ValueError, match="limit"):
            list_experiments(db_session, project_id=project_a.id, limit=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="offset"):
            list_experiments(db_session, project_id=project_a.id, offset=-1)


class TestProjectRunQueries:
    def test_paginated_filtering_and_project_isolation(self, db_session, seeded_projects):
        project_a, project_b = seeded_projects
        exp_a1 = create_experiment(db_session, project_id=project_a.id, name="shared-exp")
        exp_a2 = create_experiment(db_session, project_id=project_a.id, name="other-a")
        exp_b1 = create_experiment(db_session, project_id=project_b.id, name="shared-exp")

        base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
        run_a1 = Run(
            experiment_id=exp_a1.id,
            status="completed",
            phase="eval",
            started_at=base_time + timedelta(minutes=1),
        )
        run_a2 = Run(
            experiment_id=exp_a1.id,
            status="failed",
            phase="train",
            started_at=base_time + timedelta(minutes=2),
        )
        run_a3 = Run(
            experiment_id=exp_a2.id,
            status="completed",
            phase="train",
            started_at=base_time + timedelta(minutes=3),
        )
        run_b1 = Run(
            experiment_id=exp_b1.id,
            status="completed",
            phase="train",
            started_at=base_time + timedelta(minutes=4),
        )
        db_session.add_all([run_a1, run_a2, run_a3, run_b1])
        db_session.commit()

        # Project A sees only its 3 runs, ordered most-recent started_at first.
        page_1 = list_project_runs(db_session, project_id=project_a.id, limit=2, offset=0)
        page_2 = list_project_runs(db_session, project_id=project_a.id, limit=2, offset=2)
        assert page_1["total"] == 3
        assert [r.id for r in page_1["items"]] == [run_a3.id, run_a2.id]
        assert page_2["total"] == 3
        assert [r.id for r in page_2["items"]] == [run_a1.id]

        # Filtering by status and phase.
        completed_train_a = list_project_runs(
            db_session,
            project_id=project_a.id,
            status="completed",
            phase="train",
        )
        assert completed_train_a["total"] == 1
        assert [r.id for r in completed_train_a["items"]] == [run_a3.id]

        # Passing an experiment_id from project B while scoped to project A returns nothing.
        cross_project = list_project_runs(
            db_session,
            project_id=project_a.id,
            experiment_id=exp_b1.id,
        )
        assert cross_project["total"] == 0
        assert cross_project["items"] == []

        # Project B sees only its own run.
        page_b = list_project_runs(db_session, project_id=project_b.id)
        assert page_b["total"] == 1
        assert [r.id for r in page_b["items"]] == [run_b1.id]
