"""Model, optimizer, device, scheduler, and tracking setup for Trainer."""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from nightmarenet.distributed.checkpoint import AtomicCheckpointer
from nightmarenet.distributed.ddp_wrapper import DDPWrapper
from nightmarenet.distributed.device_pool import DevicePool
from nightmarenet.distributed.resume import ResumeManager
from nightmarenet.training.callbacks import CallbackManager
from nightmarenet.training.checkpointing import TrainingCheckpointManager
from nightmarenet.training.scheduler import create_scheduler_from_config
from nightmarenet.training.trainer_state import TrainerState
from nightmarenet.training.trainer_utils import (
    _MODEL_TYPE_MAP,
    VisionModelWrapper,
    _create_amp_scaler,
    _get_device,
)
from nightmarenet.utils.tracking import create_tracker_from_config

logger = logging.getLogger("nightmarenet.training.trainer")


def initialize_trainer(
    trainer: TrainerState,
    config: dict[str, Any],
    model: Any = None,
    tokenizer: Any = None,
    distributed: Optional[str] = None,
    resume_dir: Optional[str] = None,
    callback_manager: Optional[CallbackManager] = None,
    resume_manager_factory: Callable[[str], Any] = ResumeManager,
) -> None:
    trainer.config = config
    trainer.device = _get_device(config)
    trainer.training_config = config.get("training", {})
    trainer.model_config = config.get("model", {})
    trainer.compression_config = config.get("compression", {})

    # Load model and tokenizer
    resume_from = trainer.training_config.get("resume_from")
    model_name = trainer.model_config.get("name", "gpt2")
    trainer.model_type = trainer.model_config.get("type", "causal_lm")
    if model is None:
        logger.info(
            "Loading model base architecture: %s (type=%s)",
            model_name,
            trainer.model_type,
        )
        if trainer.model_type == "image_classification":
            import torchvision.models as torchvision_models

            model_creator = None
            for name in dir(torchvision_models):
                if name.lower() == model_name.lower():
                    model_creator = getattr(torchvision_models, name)
                    break
            if model_creator is None:
                raise ValueError(f"Unknown torchvision model name '{model_name}'.")
            num_classes = trainer.model_config.get("num_labels", 10)
            try:
                base_model = model_creator(num_classes=num_classes)
            except TypeError:
                base_model = model_creator()
            trainer.model = VisionModelWrapper(base_model)
        else:
            model_cls = _MODEL_TYPE_MAP.get(trainer.model_type)
            if model_cls is None:
                raise ValueError(
                    f"Unknown model type '{trainer.model_type}'. Supported: {list(_MODEL_TYPE_MAP)}"
                )
            try:
                kwargs = {}
                if trainer.model_type == "seq_classification":
                    kwargs["num_labels"] = trainer.model_config.get("num_labels", 2)
                trainer.model = model_cls.from_pretrained(model_name, **kwargs)
            except Exception as exc:
                raise RuntimeError(f"Failed to load model '{model_name}': {exc}") from exc
    else:
        trainer.model = model
    trainer.model.to(trainer.device)

    # Load weights from checkpoint if resuming
    if resume_from:
        from nightmarenet.distributed.checkpoint import load_model_weights

        load_model_weights(trainer.model, resume_from, trainer.device)

    if trainer.model_type == "image_classification":
        trainer.tokenizer = None
    elif tokenizer is None:
        has_resume = resume_from and os.path.exists(resume_from)
        tokenizer_load_path = resume_from if has_resume else model_name
        trainer.tokenizer = AutoTokenizer.from_pretrained(tokenizer_load_path)
        if trainer.tokenizer.pad_token is None:
            trainer.tokenizer.pad_token = trainer.tokenizer.eos_token
    else:
        trainer.tokenizer = tokenizer

    # Create optimizer
    trainer.optimizer = torch.optim.AdamW(
        trainer.model.parameters(),
        lr=trainer.training_config.get("learning_rate", 5e-5),
        weight_decay=trainer.training_config.get("weight_decay", 0.01),
    )

    # Mixed-precision training
    trainer.use_amp = trainer.training_config.get("use_amp", False)
    trainer.scaler = _create_amp_scaler(trainer.use_amp, trainer.device)
    if trainer.use_amp:
        if trainer.device.type == "cuda":
            logger.info("Mixed-precision training (AMP) enabled.")
        else:
            logger.warning("use_amp=True but device is %s; AMP disabled.", trainer.device)
            trainer.use_amp = False
            trainer.scaler = None

    # Gradient checkpointing
    if trainer.training_config.get("gradient_checkpointing", False):
        if hasattr(trainer.model, "gradient_checkpointing_enable"):
            trainer.model.gradient_checkpointing_enable()
            logger.info("Gradient checkpointing enabled.")
        else:
            logger.warning("Model does not support gradient checkpointing.")

    # Create scheduler
    trainer.scheduler = create_scheduler_from_config(config)
    trainer.lr_scheduler = None

    # Reference model for KL regularization (created after wake phase)
    trainer.reference_model: Optional[torch.nn.Module] = None

    # Training history
    trainer.history: list[dict] = []

    # Interrupt flag
    trainer._interrupted = False

    # External stop request (e.g. adaptive termination)
    trainer._stop_requested = False

    # Checkpoint directory
    trainer.checkpoint_dir = trainer.training_config.get("checkpoint_dir", "checkpoints")
    os.makedirs(trainer.checkpoint_dir, exist_ok=True)

    # Log directory
    trainer.log_dir = trainer.training_config.get("log_dir", "logs")
    os.makedirs(trainer.log_dir, exist_ok=True)

    # Distributed multi-GPU setup
    override_devices = None
    if distributed and distributed != "auto":
        override_devices = [int(x.strip()) for x in distributed.split(",")]

    trainer.device_pool = DevicePool(override_devices=override_devices)
    trainer.ddp_wrapper = DDPWrapper()

    # Enable distributed training only when explicitly requested
    trainer.use_distributed = trainer.training_config.get("distributed", False)

    # CLI override takes precedence over config
    if distributed is not None:
        trainer.use_distributed = True

    if trainer.use_distributed:
        if trainer.device_pool.should_use_ddp():
            logger.info("Distributed training enabled.")
            trainer.ddp_wrapper.setup()
        else:
            logger.warning(
                "Distributed training requested, but fewer than 2 devices are available. "
                "Falling back to single-device training."
            )
    else:
        logger.info("Distributed training disabled.")

    # Checkpointer and Resume
    trainer.checkpointer = AtomicCheckpointer(trainer.checkpoint_dir)
    trainer.checkpoint_manager = TrainingCheckpointManager(trainer.checkpointer)
    trainer.resume_manager = resume_manager_factory(resume_dir) if resume_dir else None

    # Load from resume if provided
    if trainer.resume_manager:
        metadata = trainer.resume_manager.verify_and_load(
            trainer.model, trainer.optimizer, trainer.config
        )
        trainer._start_cycle = metadata.get("cycle", 0)
        trainer._start_phase = metadata.get("phase", None)
        logger.info(f"Resuming from cycle {trainer._start_cycle}, phase {trainer._start_phase}")
    else:
        trainer._start_cycle = 0
        trainer._start_phase = None

    # Experiment tracker (only on main process)
    if not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0:
        trainer.tracker = create_tracker_from_config(config)
    else:
        trainer.tracker = create_tracker_from_config({})

    trainer.run_id: Optional[str] = None
    trainer._vram_alert_sent = False
    trainer.callback_manager = callback_manager or CallbackManager()
