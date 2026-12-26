"""Configuration loader for robustness transfer learning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class TransferConfig:
    """Configuration for robustness transfer fine-tuning."""

    task_type: str = "seq_classification"
    dataset: str = "sst2"
    num_labels: int = 2
    batch_size: int = 8
    num_epochs: int = 3
    freeze_bottom_n: int = 0
    unfreeze_after_epoch: int = 1
    learning_rate: float = 3e-5
    output_dir: str = "./output/transfer"
    device: str = "cuda"
    strict_layer_freezing: bool = False
    lora_rank: Optional[int] = None
    lora_target_module: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate the opt-in LoRA configuration."""
        if self.lora_rank is None:
            if self.lora_target_module is not None:
                raise ValueError("lora_target_module requires lora_rank to be set.")
            return

        if isinstance(self.lora_rank, bool) or not isinstance(self.lora_rank, int):
            raise ValueError("lora_rank must be a positive integer.")
        if self.lora_rank <= 0:
            raise ValueError("lora_rank must be a positive integer.")
        if not self.lora_target_module or not self.lora_target_module.strip():
            raise ValueError("lora_target_module is required when lora_rank is set.")
        if self.freeze_bottom_n > 0:
            raise ValueError("lora_rank cannot be combined with freeze_bottom_n.")


def load_config(path: str | Path) -> TransferConfig:
    """Load a transfer configuration from a YAML file."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not data:
        data = {}

    return TransferConfig(**data)
