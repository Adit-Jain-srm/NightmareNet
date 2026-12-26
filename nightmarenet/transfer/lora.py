"""Low-rank adapters for one explicitly selected linear layer."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional


class LoRALinear(nn.Module):
    """Wrap a linear layer with a trainable low-rank residual.

    The base layer is frozen. The residual uses ``B @ A`` with unit scaling,
    ``A`` initialized with Kaiming uniform values, and ``B`` initialized to
    zero so construction preserves the original layer's output exactly.
    """

    def __init__(self, base_layer: nn.Linear, rank: int) -> None:
        super().__init__()
        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
            raise ValueError("LoRA rank must be a positive integer.")

        self.base_layer = base_layer
        self.rank = rank
        self._merged = False
        self.lora_A = nn.Parameter(
            torch.empty(
                rank,
                base_layer.in_features,
                dtype=base_layer.weight.dtype,
                device=base_layer.weight.device,
            )
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                base_layer.out_features,
                rank,
                dtype=base_layer.weight.dtype,
                device=base_layer.weight.device,
            )
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

    def forward(self, inputs: Tensor) -> Tensor:
        """Return the frozen linear output plus the low-rank residual."""
        output = self.base_layer(inputs)
        if self._merged:
            return output
        return output + functional.linear(functional.linear(inputs, self.lora_A), self.lora_B)

    def merge(self) -> nn.Linear:
        """Merge the learned residual into and return the original layer."""
        if not self._merged:
            with torch.no_grad():
                self.base_layer.weight.add_(self.lora_B @ self.lora_A)
            self._merged = True
        return self.base_layer


def _replace_module(model: nn.Module, module_path: str, replacement: nn.Module) -> None:
    parent_path, _, child_name = module_path.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model

    if isinstance(parent, nn.ModuleDict):
        parent[child_name] = replacement
    elif isinstance(parent, (nn.ModuleList, nn.Sequential)) and child_name.isdigit():
        parent[int(child_name)] = replacement
    else:
        setattr(parent, child_name, replacement)


def apply_lora(model: nn.Module, target_module: str, rank: int) -> LoRALinear:
    """Freeze a model and attach LoRA to one named ``nn.Linear`` module.

    Args:
        model: Model whose named module will be replaced.
        target_module: Exact dotted path from ``model.named_modules()``.
        rank: Positive adapter rank.

    Raises:
        ValueError: If the rank is invalid or the path does not exist.
        TypeError: If the selected module is not an ``nn.Linear``.
    """
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError("LoRA rank must be a positive integer.")
    if not target_module or not target_module.strip():
        raise ValueError("A non-empty target module path is required for LoRA.")

    modules = dict(model.named_modules())
    target = modules.get(target_module)
    if target is None:
        raise ValueError(f"LoRA target module '{target_module}' was not found.")
    if not isinstance(target, nn.Linear):
        raise TypeError(f"LoRA target module '{target_module}' must be nn.Linear.")

    adapter = LoRALinear(target, rank)
    _replace_module(model, target_module, adapter)
    for parameter in model.parameters():
        parameter.requires_grad = False
    adapter.lora_A.requires_grad = True
    adapter.lora_B.requires_grad = True
    return adapter


def merge_lora_layers(model: nn.Module) -> int:
    """Merge all LoRA wrappers in a model and replace them with linear layers.

    Returns:
        Number of LoRA layers merged.
    """
    adapters = [
        (module_path, module)
        for module_path, module in model.named_modules()
        if isinstance(module, LoRALinear)
    ]
    for module_path, adapter in adapters:
        _replace_module(model, module_path, adapter.merge())
    return len(adapters)
