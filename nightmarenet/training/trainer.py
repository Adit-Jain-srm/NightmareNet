"""Public Trainer API with setup and phase orchestration delegated to helpers."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from torch.utils.data import DataLoader

from nightmarenet.distributed.resume import ResumeManager
from nightmarenet.training.callbacks import CallbackManager
from nightmarenet.training.phases import CompressionPhase, DreamPhase, NightmarePhase, WakePhase
from nightmarenet.training.trainer_loop import TrainerOperations
from nightmarenet.training.trainer_setup import initialize_trainer
from nightmarenet.training.trainer_utils import (
    _MODEL_TYPE_MAP,
    ModelOutput,
    VisionModelWrapper,
    _create_amp_scaler,
    _get_device,
    _set_reproducibility,
    _tokenize_dataset,
    _worker_init_fn,
)

__all__ = [
    "ModelOutput",
    "ResumeManager",
    "Trainer",
    "VisionModelWrapper",
    "CompressionPhase",
    "DreamPhase",
    "NightmarePhase",
    "WakePhase",
    "_MODEL_TYPE_MAP",
    "_create_amp_scaler",
    "_get_device",
    "_set_reproducibility",
    "_tokenize_dataset",
    "_worker_init_fn",
    "create_trainer_from_config",
    "logger",
]

logger = logging.getLogger("nightmarenet.training.trainer")


class Trainer(TrainerOperations):
    """Orchestrate model setup and the full sleep-cycle training pipeline.

    Args:
        config: Full configuration dictionary.
        model: Optional pre-loaded model. If None, loads from config.
        tokenizer: Optional pre-loaded tokenizer. If None, loads from config.
    """

    def __init__(
        self,
        config: dict,
        model=None,
        tokenizer=None,
        distributed: Optional[str] = None,
        resume_dir: Optional[str] = None,
        callback_manager: Optional[CallbackManager] = None,
    ) -> None:
        initialize_trainer(
            self,
            config,
            model=model,
            tokenizer=tokenizer,
            distributed=distributed,
            resume_dir=resume_dir,
            callback_manager=callback_manager,
            resume_manager_factory=ResumeManager,
        )
        self._phase_classes = (WakePhase, DreamPhase, NightmarePhase, CompressionPhase)

    def train(
        self,
        train_dataloader: DataLoader,
        dream_dataloader: DataLoader,
        nightmare_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        on_progress: Optional[Callable[[dict], None]] = None,
        dream_generator: Optional[Any] = None,
        nightmare_generator: Optional[Any] = None,
        dream_base_dataset: Optional[Any] = None,
        nightmare_base_dataset: Optional[Any] = None,
    ) -> list[dict]:
        """Run the full sleep-cycle training pipeline.

        Args:
            train_dataloader: DataLoader for wake phase (real data).
            dream_dataloader: DataLoader for dream phase (mildly distorted).
            nightmare_dataloader: DataLoader for nightmare phase (extreme perturbations).
            val_dataloader: Optional DataLoader for validation.
            on_progress: Optional progress callback.
            dream_generator: Optional generator for dream dataset.
            nightmare_generator: Optional generator for nightmare dataset.
            dream_base_dataset: Optional base dataset for dream.
            nightmare_base_dataset: Optional base dataset for nightmare.

        Returns:
            List of phase result dicts (training history).
        """
        return self._run_training(
            train_dataloader=train_dataloader,
            dream_dataloader=dream_dataloader,
            nightmare_dataloader=nightmare_dataloader,
            val_dataloader=val_dataloader,
            on_progress=on_progress,
            dream_generator=dream_generator,
            nightmare_generator=nightmare_generator,
            dream_base_dataset=dream_base_dataset,
            nightmare_base_dataset=nightmare_base_dataset,
        )


def create_trainer_from_config(config: dict, model=None, tokenizer=None) -> Trainer:
    """Create a Trainer instance from a configuration dictionary.

    Args:
        config: Full configuration dictionary.
        model: Optional pre-loaded model.
        tokenizer: Optional pre-loaded tokenizer.

    Returns:
        Configured Trainer instance.
    """
    return Trainer(config=config, model=model, tokenizer=tokenizer)
