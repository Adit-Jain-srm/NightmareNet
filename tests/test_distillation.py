"""Tests for RSLAD-style distillation in the compression phase."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoModelForCausalLM,
    DistilBertConfig,
    DistilBertForSequenceClassification,
)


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

        student = tiny_model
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
        # Loss should decrease (or at least not increase significantly)
        assert result_2["distillation_loss"] <= result_1["distillation_loss"] * 1.1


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


def test_reduced_distilbert_student_is_smaller_and_distills_with_live_optimizer():
    """A real offline batch updates a smaller student without mutating its teacher."""
    from nightmarenet.training.phases import CompressionPhase

    torch.manual_seed(19)
    teacher = DistilBertForSequenceClassification(
        DistilBertConfig(
            vocab_size=64,
            max_position_embeddings=16,
            n_layers=2,
            n_heads=2,
            dim=16,
            hidden_dim=32,
            num_labels=2,
            dropout=0.0,
            attention_dropout=0.0,
        )
    )
    teacher_state = {
        name: parameter.detach().clone() for name, parameter in teacher.named_parameters()
    }
    teacher_parameter_count = sum(parameter.numel() for parameter in teacher.parameters())
    input_ids = torch.randint(0, 64, (2, 8))
    batch = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": torch.tensor([0, 1]),
    }
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=0.01)
    phase = CompressionPhase(
        model=teacher,
        config={
            "pruning_method": "magnitude",
            "pruning_ratio": 0.0,
            "distillation": True,
            "smaller_student": True,
            "student_layer_ratio": 0.5,
            "distillation_epochs": 1,
            "finetune_after_prune": False,
        },
        device="cpu",
        model_type="seq_classification",
    )

    from nightmarenet.compression.distillation import run_distillation

    teacher_snapshots = []

    def checked_distillation(**kwargs):
        snapshot = kwargs["teacher"]
        state_before = {
            name: parameter.detach().clone() for name, parameter in snapshot.named_parameters()
        }
        assert all(not parameter.requires_grad for parameter in snapshot.parameters())
        result = run_distillation(**kwargs)
        assert all(
            torch.equal(state_before[name], parameter)
            for name, parameter in snapshot.named_parameters()
        )
        teacher_snapshots.append(snapshot)
        return result

    with patch(
        "nightmarenet.compression.distillation.run_distillation",
        side_effect=checked_distillation,
    ):
        stats = phase.run(dataloader=[batch], optimizer=optimizer)
    student = phase.model

    assert stats["teacher_dense_parameters"] == teacher_parameter_count
    assert stats["student_dense_parameters_before_distillation"] < teacher_parameter_count
    assert stats["student_dense_parameters_after_distillation"] < teacher_parameter_count
    assert stats["student_dense_parameters_before_distillation"] == sum(
        parameter.numel() for parameter in student.parameters()
    )
    assert student.config.num_labels == teacher.config.num_labels
    assert student(**batch).logits.shape == (2, 2)
    student_parameter_ids = {id(parameter) for parameter in student.parameters()}
    optimizer_parameter_ids = {
        id(parameter) for group in optimizer.param_groups for parameter in group["params"]
    }
    assert student_parameter_ids == optimizer_parameter_ids
    assert any(
        not torch.equal(teacher_state[name], parameter)
        for name, parameter in student.named_parameters()
        if name in teacher_state
    )
    assert all(
        torch.equal(teacher_state[name], parameter)
        for name, parameter in teacher.named_parameters()
    )
    assert len(teacher_snapshots) == 1


def test_reduced_student_rejects_unsupported_backbone(tiny_model):
    from nightmarenet.compression.pruning import create_reduced_distilbert_student

    with pytest.raises(ValueError, match="DistilBERT only"):
        create_reduced_distilbert_student(tiny_model)


def test_three_compression_cycles_keep_optimizer_bound_to_live_student():
    """Repeated reduction is guarded before a one-layer student can be reduced again."""
    from nightmarenet.compression.pruning import count_dense_parameters
    from nightmarenet.training.phases import CompressionPhase

    torch.manual_seed(27)
    model = DistilBertForSequenceClassification(
        DistilBertConfig(
            vocab_size=48,
            max_position_embeddings=8,
            n_layers=6,
            n_heads=2,
            dim=16,
            hidden_dim=32,
            num_labels=2,
            dropout=0.0,
            attention_dropout=0.0,
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    batch = {
        "input_ids": torch.randint(0, 48, (2, 6)),
        "attention_mask": torch.ones((2, 6), dtype=torch.long),
        "labels": torch.tensor([0, 1]),
    }
    phase = CompressionPhase(
        model,
        {
            "pruning_method": "magnitude",
            "pruning_ratio": 0.0,
            "distillation": True,
            "smaller_student": True,
            "distillation_epochs": 1,
            "finetune_after_prune": False,
        },
        model_type="seq_classification",
    )

    layer_counts = []
    parameter_counts = []
    for _ in range(2):
        stats = phase.run(dataloader=[batch], optimizer=optimizer)
        layer_counts.append(len(phase.model.distilbert.transformer.layer))
        parameter_counts.append(count_dense_parameters(phase.model))
        optimized_ids = {
            id(parameter) for group in optimizer.param_groups for parameter in group["params"]
        }
        assert optimized_ids == {id(parameter) for parameter in phase.model.parameters()}
        assert stats["student_dense_parameters_after_distillation"] == parameter_counts[-1]

    assert layer_counts == [3, 1]
    with pytest.raises(ValueError, match="must retain fewer layers"):
        phase.run(dataloader=[batch], optimizer=optimizer)
    assert len(phase.model.distilbert.transformer.layer) == 1
    assert count_dense_parameters(phase.model) == parameter_counts[-1]
    optimized_ids = {
        id(parameter) for group in optimizer.param_groups for parameter in group["params"]
    }
    assert optimized_ids == {id(parameter) for parameter in phase.model.parameters()}
