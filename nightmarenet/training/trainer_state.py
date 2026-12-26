"""Shared typing contract for Trainer setup, orchestration, and recovery."""

from typing import Any, Optional, Protocol


class TrainerState(Protocol):
    """Mutable state shared by the extracted Trainer helpers.

    The concrete objects are created by ``initialize_trainer`` and then used
    by the training loop and checkpoint manager. ``Any`` is intentional for
    model and framework objects whose concrete types vary by configured model.
    """

    config: dict[str, Any]
    training_config: dict[str, Any]
    model_config: dict[str, Any]
    compression_config: dict[str, Any]
    model: Any
    tokenizer: Any
    optimizer: Any
    device: Any
    use_amp: bool
    scaler: Any
    scheduler: Any
    lr_scheduler: Any
    reference_model: Any
    history: list[dict[str, Any]]
    checkpoint_dir: str
    log_dir: str
    device_pool: Any
    ddp_wrapper: Any
    use_distributed: bool
    checkpointer: Any
    checkpoint_manager: Any
    resume_manager: Any
    tracker: Any
    callback_manager: Any
    model_type: str
    run_id: Optional[str]
    _interrupted: bool
    _stop_requested: bool
    _start_cycle: int
    _start_phase: Optional[str]
    _resume_caught_up: bool
    _vram_alert_sent: bool
    _phase_classes: Any
