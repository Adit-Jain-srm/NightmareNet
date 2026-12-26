"""Model setup wrappers and training data utility functions."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import torch
from datasets import IterableDataset
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
)

logger = logging.getLogger("nightmarenet.training.trainer")

_MODEL_TYPE_MAP = {
    "causal_lm": AutoModelForCausalLM,
    "masked_lm": AutoModelForMaskedLM,
    "seq_classification": AutoModelForSequenceClassification,
}


@dataclass
class ModelOutput:
    loss: Optional[torch.Tensor]
    logits: torch.Tensor


class VisionModelWrapper(torch.nn.Module):
    def __init__(self, base_model, criterion=None):
        super().__init__()
        self.base_model = base_model
        self.criterion = criterion or torch.nn.CrossEntropyLoss()

    def forward(self, pixel_values, labels=None, **kwargs):
        logits = self.base_model(pixel_values)
        loss = None
        if labels is not None:
            loss = self.criterion(logits, labels)
        return ModelOutput(loss=loss, logits=logits)


def _get_device(config: dict) -> torch.device:
    """Determine the training device from config."""
    device_str = config.get("model", {}).get("device", "auto")
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _create_amp_scaler(use_amp: bool, device: torch.device) -> Optional[torch.amp.GradScaler]:
    """Create a GradScaler for mixed-precision training, or None if disabled."""
    if use_amp and device.type == "cuda":
        return torch.amp.GradScaler("cuda")
    return None


def _worker_init_fn(worker_id: int) -> None:
    """Ensure numpy and Python random are seeded correctly inside DataLoader workers."""
    import random

    import numpy as np

    worker_seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _tokenize_dataset(
    dataset: Any,
    tokenizer: Any,
    text_column: str,
    max_length: int,
    batch_size: int,
    label_column: Optional[str] = None,
) -> DataLoader:
    """Tokenize a dataset and return a DataLoader."""
    if tokenizer is None or not hasattr(dataset, "map"):
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=True, worker_init_fn=_worker_init_fn
        )

    def tokenize_fn(examples):
        tokenized = tokenizer(
            examples[text_column],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        if label_column is not None and label_column in examples:
            tokenized["labels"] = examples[label_column]
        return tokenized

    if isinstance(dataset, IterableDataset):
        tokenized = dataset.map(
            tokenize_fn,
            batched=True,
            remove_columns=dataset.column_names if dataset.column_names else [text_column],
        )
        tokenized = tokenized.with_format("torch")
        return DataLoader(tokenized, batch_size=batch_size, worker_init_fn=_worker_init_fn)

    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )
    tokenized.set_format("torch")
    return DataLoader(
        tokenized, batch_size=batch_size, shuffle=True, worker_init_fn=_worker_init_fn
    )


def _set_reproducibility(seed: int) -> None:
    """Set seeds across Python, NumPy, and PyTorch for full reproducibility."""
    import random

    import numpy as np

    logger.info("Setting reproducibility seed: %d", seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
