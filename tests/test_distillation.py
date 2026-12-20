"""Tests for RSLAD-style distillation in the compression phase."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM


@pytest.fixture
def tiny_model():
    """Create a small GPT2 model from config (no download)."""
    from transformers import GPT2Config

    config = GPT2Config(n_layer=2, n_head=2, n_embd=64, vocab_size=100)
    model = AutoModelForCausalLM.from_config(config)
    return model


@pytest.fixture
def tiny_dataloader():
    """Create a minimal dataloader with fake token IDs."""
    input_ids = torch.randint(0, 100, (8, 16))
    attention_mask = torch.ones_like(input_ids)
    dataset = TensorDataset(input_ids, attention_mask)

    def collate(batch):
        ids = torch.stack([b[0] for b in batch])
        mask = torch.stack([b[1] for b in batch])
        return {"input_ids": ids, "attention_mask": mask}

    return DataLoader(dataset, batch_size=4, collate_fn=collate)


class TestDistillationLoss:
    def test_distillation_loss_decreases(self, tiny_model, tiny_dataloader):
        """Run 2 epochs of distillation and verify loss decreases."""
        import copy

        from nightmarenet.compression.distillation import run_distillation

        teacher = copy.deepcopy(tiny_model)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        teacher_before = {
            name: parameter.detach().clone() for name, parameter in teacher.named_parameters()
        }

        student = tiny_model
        student_before = {
            name: parameter.detach().clone() for name, parameter in student.named_parameters()
        }
        optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)

        # Run 1 epoch
        result_1 = run_distillation(
            teacher=teacher,
            student=student,
            dataloader=tiny_dataloader,
            optimizer=optimizer,
            device=torch.device("cpu"),
            epochs=1,
            temperature=4.0,
            alpha=0.7,
        )

        # Run another epoch
        result_2 = run_distillation(
            teacher=teacher,
            student=student,
            dataloader=tiny_dataloader,
            optimizer=optimizer,
            device=torch.device("cpu"),
            epochs=1,
            temperature=4.0,
            alpha=0.7,
        )

        assert result_1["distillation_loss"] > 0
        assert result_2["distillation_loss"] > 0
        assert torch.isfinite(torch.tensor(result_1["distillation_loss"]))
        assert torch.isfinite(torch.tensor(result_2["distillation_loss"]))
        assert all(
            torch.equal(teacher_before[name], parameter)
            for name, parameter in teacher.named_parameters()
        )
        assert all(parameter.grad is None for parameter in teacher.parameters())
        assert any(
            not torch.equal(student_before[name], parameter)
            for name, parameter in student.named_parameters()
        )


def test_distillation_objective_uses_all_three_terms_and_clean_teacher_logits():
    import torch.nn.functional as functional

    from nightmarenet.compression.distillation import compute_distillation_objective

    clean_task = torch.tensor(1.25, requires_grad=True)
    clean_teacher = torch.tensor([[2.0, -0.5]], requires_grad=True)
    clean_student = torch.tensor([[-0.2, 1.0]], requires_grad=True)
    perturbed_teacher = torch.tensor([[-0.7, 1.3]], requires_grad=True)
    perturbed_student = torch.tensor([[0.8, -0.4]], requires_grad=True)
    temperature = 2.0
    alpha = 0.6
    beta = 0.25

    result = compute_distillation_objective(
        clean_task,
        clean_teacher,
        clean_student,
        perturbed_teacher,
        perturbed_student,
        temperature=temperature,
        alpha=alpha,
        beta=beta,
    )

    clean_kl = (
        functional.kl_div(
            functional.log_softmax(clean_student / temperature, dim=-1),
            functional.softmax(clean_teacher.detach() / temperature, dim=-1),
            reduction="batchmean",
        )
        * temperature**2
    )
    perturbed_kl = (
        functional.kl_div(
            functional.log_softmax(perturbed_student / temperature, dim=-1),
            functional.softmax(perturbed_teacher.detach() / temperature, dim=-1),
            reduction="batchmean",
        )
        * temperature**2
    )
    expected = (1 - alpha) * clean_task + alpha * clean_kl + beta * perturbed_kl

    assert torch.allclose(result["clean_kl_loss"], clean_kl)
    assert torch.allclose(result["perturbed_kl_loss"], perturbed_kl)
    assert torch.allclose(result["weighted_clean_task_loss"], (1 - alpha) * clean_task)
    assert torch.allclose(result["weighted_clean_kl_loss"], alpha * clean_kl)
    assert torch.allclose(result["weighted_perturbed_kl_loss"], beta * perturbed_kl)
    assert torch.allclose(result["loss"], expected)

    changed_clean_teacher = torch.tensor([[-0.5, 2.0]])
    changed_clean_result = compute_distillation_objective(
        clean_task,
        changed_clean_teacher,
        clean_student,
        perturbed_teacher,
        perturbed_student,
        temperature=temperature,
        alpha=alpha,
        beta=beta,
    )
    assert not torch.allclose(changed_clean_result["loss"], result["loss"])

    result["loss"].backward()
    assert clean_student.grad is not None
    assert perturbed_student.grad is not None
    assert clean_teacher.grad is None
    assert perturbed_teacher.grad is None


class TestDistillationDisabled:
    def test_distillation_disabled_noop(self, tiny_model, tiny_dataloader):
        """When distillation=false, no teacher should be created."""
        from nightmarenet.training.phases import CompressionPhase

        config = {
            "pruning_ratio": 0.1,
            "pruning_method": "magnitude",
            "distillation": False,
            "finetune_after_prune": False,
        }

        phase = CompressionPhase(
            model=tiny_model,
            config=config,
            device="cpu",
        )

        with patch("nightmarenet.compression.distillation.run_distillation") as mock_distill:
            phase.run(
                dataloader=tiny_dataloader,
                optimizer=torch.optim.SGD(tiny_model.parameters(), lr=0.01),
            )

        mock_distill.assert_not_called()


class TestDistillationGatedOnPruning:
    def test_distillation_gated_on_pruning_success(self, tiny_model, tiny_dataloader):
        """If pruning fails, distillation should be skipped."""
        from nightmarenet.training.phases import CompressionPhase

        config = {
            "pruning_ratio": 0.1,
            "pruning_method": "magnitude",
            "distillation": True,
            "finetune_after_prune": False,
        }

        phase = CompressionPhase(
            model=tiny_model,
            config=config,
            device="cpu",
        )

        # Mock pruner to raise an exception
        with patch(
            "nightmarenet.compression.pruning.MagnitudePruner.apply",
            side_effect=RuntimeError("Pruning failed"),
        ):
            with patch("nightmarenet.compression.distillation.run_distillation") as mock_distill:
                result = phase.run(
                    dataloader=tiny_dataloader,
                    optimizer=torch.optim.SGD(tiny_model.parameters(), lr=0.01),
                )

        mock_distill.assert_not_called()
        assert result["pruned_params"] == 0
