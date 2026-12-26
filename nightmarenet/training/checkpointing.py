"""Training-phase checkpoint and resume coordination."""

from __future__ import annotations

import copy
import json
import logging
import os
import pickle
import time
from typing import Any

import torch
import torch.distributed as dist

from nightmarenet.distributed.checkpoint import AtomicCheckpointer
from nightmarenet.training.trainer_state import TrainerState

logger = logging.getLogger(__name__)


class TrainingCheckpointManager:
    """Coordinate phase checkpoints while leaving storage to AtomicCheckpointer."""

    def __init__(self, checkpointer: AtomicCheckpointer) -> None:
        self.checkpointer = checkpointer

    def save_phase(self, trainer: TrainerState, cycle: int, phase: str) -> None:
        """Save a model, tokenizer, and resumable training state after a phase."""
        if not trainer.training_config.get("save_every_phase", True):
            return
        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return

        run_id = getattr(trainer, "run_id", None) or "default_run"
        metrics = trainer.history[-1] if trainer.history else None
        devices_used = (
            trainer.device_pool.available_devices if hasattr(trainer, "device_pool") else []
        )
        path = self.checkpointer.save(
            run_id=run_id,
            cycle=cycle,
            phase=phase,
            model=trainer.model,
            optimizer=trainer.optimizer,
            config=trainer.config,
            metrics=metrics,
            devices_used=devices_used,
        )

        if trainer.tokenizer is not None:
            trainer.tokenizer.save_pretrained(path)

        state = {
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "lr_scheduler_state_dict": (
                trainer.lr_scheduler.state_dict() if trainer.lr_scheduler is not None else None
            ),
            "scaler_state_dict": (
                trainer.scaler.state_dict() if trainer.scaler is not None else None
            ),
            "cycle": cycle,
            "phase": phase,
            "history": trainer.history,
            "metadata": {
                "timestamp": time.time(),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                "trainer_class": trainer.__class__.__name__,
            },
        }
        torch.save(state, os.path.join(path, "training_state.pt"))
        logger.info("Checkpoint saved: %s (including training state)", path)

        try:
            trainer.tracker.log_artifact(path)
        except Exception as exc:
            logger.warning("Failed to log checkpoint artifact to tracker: %s", exc)

        self._update_and_validate_metadata(path, trainer.config)
        self._register_checkpoint_artifact(path, run_id, trainer.config)

    def restore_training_state(self, trainer: TrainerState, resume_from: str) -> int:
        """Restore optimizer, scheduler, scaler, history, and scheduler offset.

        Returns the number of completed history phases, or zero when the
        checkpoint has no training state or its state file cannot be loaded.
        """
        from nightmarenet.distributed.checkpoint import validate_checkpoint_integrity

        try:
            validate_checkpoint_integrity(resume_from, trainer.config)
        except Exception as val_err:
            logger.error("Checkpoint integrity validation failed: %s", val_err)
            raise ValueError(f"Cannot resume from corrupted checkpoint: {val_err}") from val_err

        state_path = os.path.join(resume_from, "training_state.pt")
        if not os.path.exists(state_path):
            logger.warning(
                "resume_from path specified but training_state.pt not found: %s", state_path
            )
            return 0

        logger.info("Resuming training state from %s", state_path)
        state = None
        try:
            state = torch.load(state_path, map_location=trainer.device)
        except (pickle.PickleError, KeyError, RuntimeError) as exc:
            logger.error(
                "Failed to load training state from %s: %s. Continuing with fresh history.",
                state_path,
                exc,
            )

        if state is None:
            return 0

        self._restore_optimizer(trainer, state)
        self._restore_lr_scheduler(trainer, state)
        self._restore_scaler(trainer, state)
        trainer.history = copy.deepcopy(state.get("history", []))

        start_cycle = state.get("cycle", 0)
        start_phase = state.get("phase")
        valid_phases = self._valid_phases(trainer.scheduler)
        if start_phase not in valid_phases:
            raise ValueError(
                f"Corrupted start_phase '{start_phase}' in checkpoint state. "
                f"Must be one of {valid_phases}"
            )

        if start_phase:
            scheduler = getattr(trainer.scheduler, "base_scheduler", trainer.scheduler)
            scheduler.start_cycle = start_cycle
            scheduler.start_phase = start_phase
            logger.info(
                "Scheduler configured to resume after cycle %d, phase %s",
                start_cycle,
                start_phase,
            )

        return len(trainer.history)

    @staticmethod
    def _restore_optimizer(trainer: TrainerState, state: dict[str, Any]) -> None:
        saved_opt = state.get("optimizer_state_dict")
        if not saved_opt or "param_groups" not in saved_opt:
            return
        saved_groups = len(saved_opt["param_groups"])
        current_groups = len(trainer.optimizer.param_groups)
        if saved_groups != current_groups:
            logger.warning(
                "Optimizer param group count mismatch (saved: %d, current: %d). "
                "Skipping loading optimizer state.",
                saved_groups,
                current_groups,
            )
            return
        try:
            trainer.optimizer.load_state_dict(saved_opt)
        except Exception as opt_err:
            logger.warning("Failed to load optimizer state dict: %s", opt_err)

    @staticmethod
    def _restore_lr_scheduler(trainer: TrainerState, state: dict[str, Any]) -> None:
        scheduler_state = state.get("lr_scheduler_state_dict")
        if trainer.lr_scheduler is None or scheduler_state is None:
            return
        try:
            trainer.lr_scheduler.load_state_dict(scheduler_state)
            logger.info("Resumed learning rate scheduler state.")
        except Exception as lr_err:
            logger.warning("Failed to load learning rate scheduler state dict: %s", lr_err)

    @staticmethod
    def _restore_scaler(trainer: TrainerState, state: dict[str, Any]) -> None:
        scaler_state = state.get("scaler_state_dict")
        if trainer.scaler is None or scaler_state is None:
            return
        try:
            trainer.scaler.load_state_dict(scaler_state)
        except Exception as scaler_err:
            logger.warning("Failed to load scaler state dict: %s", scaler_err)

    @staticmethod
    def _valid_phases(scheduler: Any) -> list[str]:
        if hasattr(scheduler, "PHASE_ORDER"):
            return list(scheduler.PHASE_ORDER)
        base_scheduler = getattr(scheduler, "base_scheduler", None)
        if base_scheduler is not None and hasattr(base_scheduler, "PHASE_ORDER"):
            return list(base_scheduler.PHASE_ORDER)
        return ["wake", "dream", "nightmare", "compress"]

    @staticmethod
    def _update_and_validate_metadata(path: str, config: dict[str, Any]) -> None:
        from nightmarenet.distributed.checkpoint import (
            compute_dir_hashes,
            validate_checkpoint_integrity,
        )

        meta_path = os.path.join(path, "metadata.json")
        try:
            file_hashes = compute_dir_hashes(path)
            metadata = {}
            if os.path.exists(meta_path):
                with open(meta_path, encoding="utf-8") as metadata_file:
                    metadata = json.load(metadata_file)
            metadata["file_hashes"] = file_hashes
            with open(meta_path, "w", encoding="utf-8") as metadata_file:
                json.dump(metadata, metadata_file, indent=2)

            validate_checkpoint_integrity(path, config)
            logger.info("Post-save checkpoint integrity validation passed successfully.")
        except Exception as exc:
            logger.error("Post-save checkpoint integrity validation failed: %s", exc)
            raise

    @staticmethod
    def _register_checkpoint_artifact(path: str, run_id: str, config: dict[str, Any]) -> None:
        try:
            from pathlib import Path

            from nightmarenet.artifacts.manager import ArtifactManager

            manager = ArtifactManager()
            manager.register(
                path=Path(path),
                run_id=run_id,
                artifact_type="checkpoint",
                retention_policy=config.get("artifacts", {}).get("retention", {}).get("checkpoint"),
            )
        except Exception as exc:
            logger.warning("Failed to auto-register checkpoint artifact: %s", exc)
