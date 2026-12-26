"""Focused CPU tests for the opt-in transfer LoRA baseline."""

import pytest
import torch
from torch import nn

from nightmarenet.transfer.config import TransferConfig
from nightmarenet.transfer.fine_tune import TransferFineTuner
from nightmarenet.transfer.lora import LoRALinear, apply_lora, merge_lora_layers


class _TinyNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(3, 4)
        self.activation = nn.ReLU()
        self.classifier = nn.Linear(4, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.activation(self.projection(inputs)))


def test_lora_zero_initialization_preserves_model_output() -> None:
    torch.manual_seed(13)
    model = _TinyNetwork()
    inputs = torch.randn(5, 3)
    expected = model(inputs).detach()

    adapter = apply_lora(model, "projection", rank=2)

    torch.testing.assert_close(model(inputs), expected)
    assert isinstance(adapter, LoRALinear)


def test_lora_updates_only_adapter_parameters() -> None:
    torch.manual_seed(17)
    model = _TinyNetwork()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    tuner = TransferFineTuner(
        model,
        optimizer,
        torch.device("cpu"),
        lora_rank=2,
        lora_target_module="projection",
    )
    adapter = model.projection
    assert isinstance(adapter, LoRALinear)
    before = adapter.lora_B.detach().clone()
    optimizer_parameter_ids = {
        id(parameter) for group in optimizer.param_groups for parameter in group["params"]
    }
    assert id(adapter.lora_A) in optimizer_parameter_ids
    assert id(adapter.lora_B) in optimizer_parameter_ids

    loss = model(torch.randn(6, 3)).square().mean()
    loss.backward()

    trainable_names = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    assert trainable_names == {"projection.lora_A", "projection.lora_B"}
    assert adapter.lora_A.grad is not None
    assert adapter.lora_B.grad is not None
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if name not in trainable_names
    )
    optimizer.step()

    assert not torch.equal(adapter.lora_B.detach(), before)
    assert tuner.lora_config == {
        "rank": 2,
        "target_module": "projection",
        "scaling": 1.0,
    }


def test_lora_merge_matches_unmerged_output() -> None:
    torch.manual_seed(23)
    model = _TinyNetwork()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    TransferFineTuner(
        model,
        optimizer,
        torch.device("cpu"),
        lora_rank=2,
        lora_target_module="projection",
    )
    inputs = torch.randn(7, 3)
    model(inputs).square().mean().backward()
    optimizer.step()
    expected = model(inputs).detach()

    assert merge_lora_layers(model) == 1

    assert isinstance(model.projection, nn.Linear)
    torch.testing.assert_close(model(inputs), expected, rtol=1e-5, atol=1e-6)
    assert merge_lora_layers(model) == 0


@pytest.mark.parametrize("rank", [0, -1, True])
def test_lora_rejects_non_positive_or_non_integer_rank(rank: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        LoRALinear(nn.Linear(3, 2), rank)


def test_lora_requires_an_existing_linear_target() -> None:
    model = _TinyNetwork()

    with pytest.raises(ValueError, match="not found"):
        apply_lora(model, "missing", rank=1)
    with pytest.raises(TypeError, match="must be nn.Linear"):
        apply_lora(model, "activation", rank=1)


def test_transfer_config_keeps_freezing_as_the_default_and_validates_lora() -> None:
    config = TransferConfig()
    assert config.freeze_bottom_n == 0
    assert config.lora_rank is None
    assert config.lora_target_module is None

    with pytest.raises(ValueError, match="positive integer"):
        TransferConfig(lora_rank=0, lora_target_module="classifier")
    with pytest.raises(ValueError, match="required"):
        TransferConfig(lora_rank=2)
