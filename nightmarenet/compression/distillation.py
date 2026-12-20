"""RSLAD-style adversarial robust distillation for the compression phase."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as func
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


def _extract_logits(outputs: Any) -> torch.Tensor:
    return outputs.logits if hasattr(outputs, "logits") else outputs


def _temperature_kl(
    teacher_logits: torch.Tensor, student_logits: torch.Tensor, temperature: float
) -> torch.Tensor:
    """Compute teacher-to-student KL with temperature-squared scaling."""
    return func.kl_div(
        func.log_softmax(student_logits / temperature, dim=-1),
        func.softmax(teacher_logits.detach() / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature**2)


def compute_distillation_objective(
    clean_task_loss: torch.Tensor,
    clean_teacher_logits: torch.Tensor,
    clean_student_logits: torch.Tensor,
    perturbed_teacher_logits: torch.Tensor,
    perturbed_student_logits: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.7,
    beta: float = 0.3,
) -> Dict[str, torch.Tensor]:
    """Combine clean task, clean agreement, and perturbed agreement losses.

    The objective is ``(1-alpha) * clean_task + alpha * clean_KL + beta *
    perturbed_KL``. Both KL terms use teacher-to-student KL divergence and
    temperature-squared scaling.
    """
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between zero and one")
    if beta < 0.0:
        raise ValueError("beta must be non-negative")

    clean_kl = _temperature_kl(clean_teacher_logits, clean_student_logits, temperature)
    perturbed_kl = _temperature_kl(perturbed_teacher_logits, perturbed_student_logits, temperature)
    weighted_task = (1.0 - alpha) * clean_task_loss
    weighted_clean_kl = alpha * clean_kl
    weighted_perturbed_kl = beta * perturbed_kl
    return {
        "loss": weighted_task + weighted_clean_kl + weighted_perturbed_kl,
        "clean_task_loss": clean_task_loss,
        "clean_kl_loss": clean_kl,
        "perturbed_kl_loss": perturbed_kl,
        "weighted_clean_task_loss": weighted_task,
        "weighted_clean_kl_loss": weighted_clean_kl,
        "weighted_perturbed_kl_loss": weighted_perturbed_kl,
    }


def fgsm_perturb(model: nn.Module, batch: dict, epsilon: float = 0.01) -> dict:
    """Generate FGSM adversarial examples from a batch.

    Args:
        model: The student model (used to compute loss for grad).
        batch: Input batch dict with 'input_ids', 'attention_mask', etc. or 'pixel_values'.
        epsilon: Perturbation magnitude (applied to embeddings or images).

    Returns:
        Batch with perturbed inputs.
    """
    model.eval()

    is_vision = "pixel_values" in batch
    if is_vision:
        pixel_values = batch["pixel_values"].clone().detach()
        pixel_values.requires_grad_(True)

        labels = batch.get("labels")
        if labels is None:
            with torch.no_grad():
                outputs = model(pixel_values)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs
                labels = logits.max(1)[1]

        outputs = model(pixel_values, labels=labels)
        loss = outputs.loss

        (pixel_grad,) = torch.autograd.grad(loss, pixel_values)
        perturbed_pixels = (pixel_values + epsilon * pixel_grad.sign()).detach()
        perturbed_pixels = torch.clamp(perturbed_pixels, 0.0, 1.0)

        adv_dict = {k: v for k, v in batch.items()}
        adv_dict["pixel_values"] = perturbed_pixels
        return adv_dict

    input_ids = batch.get("input_ids")
    attention_mask = batch.get("attention_mask")
    labels = batch.get("labels", input_ids)

    embedding_layer = model.get_input_embeddings()
    embeds = embedding_layer(input_ids).detach()
    embeds.requires_grad_(True)

    outputs = model(
        inputs_embeds=embeds,
        attention_mask=attention_mask,
        labels=labels,
    )
    loss = outputs.loss

    # Use autograd.grad to isolate gradient w.r.t. embeds only,
    # avoiding side effects on model parameter gradients.
    (embeds_grad,) = torch.autograd.grad(loss, embeds)
    adv_embeds = (embeds + epsilon * embeds_grad.sign()).detach()

    adv_dict = {k: v for k, v in batch.items() if k not in ("input_ids", "labels")}
    adv_dict["inputs_embeds"] = adv_embeds
    return adv_dict


def run_distillation(
    teacher: nn.Module,
    student: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int = 1,
    temperature: float = 4.0,
    alpha: float = 0.7,
    epsilon: float = 0.01,
    scaler: Optional[torch.amp.GradScaler] = None,
    beta: float = 0.3,
) -> dict:
    """Run RSLAD-style distillation: teacher → student on adversarial inputs.

    Args:
        teacher: Frozen pre-pruned model.
        student: Pruned model to train.
        dataloader: DataLoader for distillation data.
        optimizer: Optimizer for the student.
        device: Device to run on.
        epochs: Number of distillation epochs.
        temperature: Softmax temperature for KL divergence.
        alpha: Weight for clean teacher agreement; clean task weight is ``1 - alpha``.
        beta: Weight for teacher agreement on perturbed inputs.
        epsilon: FGSM perturbation magnitude.
        scaler: Optional GradScaler for AMP.

    Returns:
        Dict with average distillation loss.
    """
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    student.train()
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between zero and one")
    if beta < 0.0:
        raise ValueError("beta must be non-negative")

    total_loss = 0.0
    total_steps = 0

    for epoch in range(epochs):
        for batch in tqdm(dataloader, desc=f"Distillation Epoch {epoch + 1}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            is_vision = "pixel_values" in batch
            model_batch = {key: value for key, value in batch.items() if key != "labels"}

            # Preserve the teacher's clean predictions before perturbing the input.
            with torch.no_grad():
                clean_teacher_out = teacher(**model_batch)
                clean_teacher_logits = _extract_logits(clean_teacher_out)

            # Keep agreement on perturbed inputs as a separate objective term.
            adv_batch = fgsm_perturb(student, batch, epsilon=epsilon)
            adv_batch = {k: v.to(device) for k, v in adv_batch.items()}

            use_amp = scaler is not None
            with torch.amp.autocast("cuda", enabled=use_amp):
                # The supervised task term uses the original clean input.
                if is_vision:
                    clean_student_out = student(**model_batch, labels=batch.get("labels"))
                    clean_task_loss = clean_student_out.loss
                elif getattr(getattr(student, "config", None), "model_type", None) == "distilbert":
                    labels = batch.get("labels")
                    if labels is None:
                        labels = clean_teacher_logits.argmax(dim=-1)
                    clean_student_out = student(**model_batch, labels=labels)
                    clean_task_loss = clean_student_out.loss
                else:
                    clean_student_out = student(**model_batch, labels=batch.get("input_ids"))
                    clean_task_loss = clean_student_out.loss
                clean_student_logits = _extract_logits(clean_student_out)

                # Teacher's perturbed target remains frozen and separate.
                with torch.no_grad():
                    teacher_out = teacher(**adv_batch)
                    perturbed_teacher_logits = _extract_logits(teacher_out)

                # Perturbed student logits are used only for the robustness KL term.
                student.train()
                if is_vision:
                    student_out = student(**adv_batch)
                else:
                    student_out = student(**adv_batch)
                perturbed_student_logits = _extract_logits(student_out)

                objective = compute_distillation_objective(
                    clean_task_loss=clean_task_loss,
                    clean_teacher_logits=clean_teacher_logits,
                    clean_student_logits=clean_student_logits,
                    perturbed_teacher_logits=perturbed_teacher_logits,
                    perturbed_student_logits=perturbed_student_logits,
                    temperature=temperature,
                    alpha=alpha,
                    beta=beta,
                )
                loss = objective["loss"]

            if torch.isnan(loss) or torch.isinf(loss):
                logger.warning("Distillation: NaN/Inf loss, skipping step.")
                optimizer.zero_grad()
                continue

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            total_steps += 1

    avg_loss = total_loss / max(total_steps, 1)
    logger.info("Distillation complete. Avg loss: %.4f", avg_loss)
    return {"distillation_loss": avg_loss}
