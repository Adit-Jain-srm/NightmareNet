"""Tests for resuming persisted pipeline runs."""

import json
import time
from pathlib import Path
from typing import Any

import pytest

import nightmarenet.pipeline_runner as runners


class _Metrics:
    def __init__(self) -> None:
        self.status = "idle"

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status}


class _Pipeline:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.metrics = _Metrics()
        self.phases: list[tuple[int, str]] = []
        self.inputs: dict[str, Any] = {}

    def set_run_id(self, run_id: str) -> None:
        self.run_id = run_id

    def ingest(self, **kwargs: Any) -> None:
        self.inputs = kwargs

    def prepare(self) -> None:
        pass

    def train(self) -> None:
        checkpoint = Path(self.config["training"]["resume_from"])
        metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
        phases = ["wake", "dream", "nightmare", "compress"]
        self.phases = [
            (metadata["cycle"], phase) for phase in phases[phases.index(metadata["phase"]) + 1 :]
        ]

    def evaluate(self) -> None:
        self.metrics.status = "complete"

    def cancel(self) -> None:
        pass


def _save_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, Path]:
    monkeypatch.setenv("NIGHTMARENET_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(runners, "_runners", {})
    monkeypatch.setattr(runners, "_gpu_sample_loop", lambda stop: None)
    config = {"training": {"checkpoint_dir": str(tmp_path / "checkpoints"), "num_cycles": 1}}
    runners._persist_run_state(
        "parent",
        config,
        "interrupted",
        time.time(),
        ["baseline"],
        ingest_kwargs={"text_content": "original input"},
    )
    return config, tmp_path / "runs" / "parent.json"


def test_resume_empty_registry_runs_remaining_phases_and_records_lineage(tmp_path, monkeypatch):
    config, record = _save_record(tmp_path, monkeypatch)
    original = record.read_bytes()
    checkpoint = tmp_path / "checkpoints" / "parent" / "cycle-0-dream"
    checkpoint.mkdir(parents=True)
    (checkpoint / "metadata.json").write_text('{"cycle": 0, "phase": "dream"}', encoding="utf-8")
    monkeypatch.setattr(runners, "_validate_resume_checkpoint", lambda *args: None)
    monkeypatch.setattr(runners, "_create_resume_pipeline", _Pipeline)

    runner = runners.resume_persisted_run("parent")
    runner._thread.join(timeout=5)

    assert not runner.is_running
    assert runner.id != "parent"
    assert runner.pipeline.phases == [(0, "nightmare"), (0, "compress")]
    assert runner.pipeline.inputs == {"text_content": "original input"}
    child = json.loads((tmp_path / "runs" / f"{runner.id}.json").read_text(encoding="utf-8"))
    assert child["status"] == "complete"
    assert child["parent_run_id"] == "parent"
    assert child["resume_from"] == str(checkpoint)
    assert child["config"]["training"]["resume_from"] == str(checkpoint)
    assert "resume_from" not in config["training"]
    assert record.read_bytes() == original


def test_resume_rejects_missing_checkpoint_without_changing_record(tmp_path, monkeypatch):
    _, record = _save_record(tmp_path, monkeypatch)
    original = record.read_bytes()
    with pytest.raises(ValueError, match="No phase checkpoint"):
        runners.resume_persisted_run("parent")
    assert record.read_bytes() == original
    assert not runners._runners


def test_resume_rejects_invalid_checkpoint_before_registering(tmp_path, monkeypatch):
    _, record = _save_record(tmp_path, monkeypatch)
    original = record.read_bytes()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()

    def invalid_checkpoint(*args):
        raise ValueError("Checkpoint is incomplete")

    monkeypatch.setattr(runners, "_validate_resume_checkpoint", invalid_checkpoint)
    with pytest.raises(ValueError, match="incomplete"):
        runners.resume_persisted_run("parent", checkpoint_path=str(checkpoint))
    assert record.read_bytes() == original
    assert list(checkpoint.iterdir()) == []
    assert not runners._runners


def test_resume_validated_checkpoint_uses_trainer_phase_offsets(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import nightmarenet.training.trainer as trainer_module
    from nightmarenet.distributed.checkpoint import AtomicCheckpointer, compute_dir_hashes
    from nightmarenet.training.trainer import Trainer

    config, record = _save_record(tmp_path, monkeypatch)
    config["model"] = {"type": "seq_classification", "device": "cpu"}
    config["training"].update({"save_every_phase": True, "log_dir": str(tmp_path / "logs")})
    runners._persist_run_state(
        "parent", config, "interrupted", time.time(), ingest_kwargs={"text_content": "input"}
    )
    original = record.read_bytes()
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    checkpoint = Path(
        AtomicCheckpointer(config["training"]["checkpoint_dir"]).save(
            "parent", 0, "dream", model, optimizer, config
        )
    )
    torch.save(
        {
            "cycle": 0,
            "phase": "dream",
            "optimizer_state_dict": optimizer.state_dict(),
            "history": [{"cycle": 0, "phase": "wake"}, {"cycle": 0, "phase": "dream"}],
        },
        checkpoint / "training_state.pt",
    )
    metadata_path = checkpoint / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["file_hashes"] = compute_dir_hashes(str(checkpoint))
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    phases = []

    class Phase:
        def __init__(self, **kwargs):
            pass

        def run(self, *args, **kwargs):
            return {"avg_loss": 0.5}

    class Tokenizer:
        def save_pretrained(self, path):
            pass

    class TrainingPipeline(_Pipeline):
        def train(self):
            trainer = Trainer(config=self.config, model=model, tokenizer=Tokenizer())
            trainer.run_id = self.run_id
            trainer.train(
                None,
                None,
                None,
                on_progress=lambda event: (
                    phases.append((event["cycle"], event["phase"]))
                    if event["status"] == "phase_end"
                    else None
                ),
            )

    monkeypatch.setattr(trainer_module, "NightmarePhase", Phase)
    monkeypatch.setattr(trainer_module, "CompressionPhase", Phase)
    monkeypatch.setattr(trainer_module, "apply_phase_strategy", lambda **kwargs: kwargs["model"])
    monkeypatch.setattr(runners, "_create_resume_pipeline", TrainingPipeline)
    runner = runners.resume_persisted_run("parent")
    runner._thread.join(timeout=15)
    assert not runner.is_running
    assert runner.status()["status"] == "complete"
    assert phases == [(0, "nightmare"), (0, "compress")]
    assert record.read_bytes() == original

    for failure in ("incomplete", "incompatible"):
        if failure == "incomplete":
            (checkpoint / ".complete").unlink()
            with pytest.raises(ValueError, match="incomplete"):
                runners._validate_resume_checkpoint(checkpoint, "parent", config)
            (checkpoint / ".complete").write_text("complete", encoding="utf-8")
        else:
            changed = {**config, "seed": 123}
            with pytest.raises(ValueError, match="configuration"):
                runners._validate_resume_checkpoint(checkpoint, "parent", changed)
    assert record.read_bytes() == original
