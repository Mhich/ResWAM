"""L_inf attacks on the RGB canvas Enfold consumes.

Budget: epsilon 8/255, step 2/255, K=10, random start.
Optimizers: PGD, then MI-FGSM and APGD.
The loss is mean squared error on continuous action dims.
Gripper dims are omitted (LIBERO dim 6; RoboTwin dims 6 and 13).
The same ActionDiT noise tensor is reused for the clean target and every step.
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

import numpy as np

from enfold.constants import (
    ATTACK_RANDOM_START,
    ATTACK_STEPS,
    EPSILON_PIXEL,
    EXECUTE_ACTIONS,
    GRIPPER_INDICES,
    HORIZON,
    NUM_INFERENCE_STEPS,
    STEP_SIZE_PIXEL,
)
from enfold.hook.runtime import decode_from_image

OptimizerName = Literal["pgd", "mifgsm", "apgd"]


def _loss(pred, target, gripper_indices: Sequence[int], execute_t: int):
    import torch

    from enfold.common.metrics import continuous_indices

    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
    if target.ndim == 2:
        target = target.unsqueeze(0)
    take = min(int(execute_t), int(pred.shape[1]), int(target.shape[1]))
    pred = pred[:, :take]
    target = target[:, :take].detach()
    idx = continuous_indices(int(pred.shape[-1]), gripper_indices)
    index = torch.as_tensor(idx, device=pred.device)
    return torch.mean(torch.square(pred.index_select(-1, index) - target.index_select(-1, index)))


def _project(delta, image, eps):
    import torch

    delta = torch.minimum(torch.maximum(delta, -eps), eps)
    return torch.maximum(torch.minimum(delta, 1.0 - image), -1.0 - image).detach()


def attack_image(
    model: Any,
    image_pm1,
    instruction: str,
    proprio,
    action_noise,
    *,
    optimizer: OptimizerName = "pgd",
    gripper_indices: Sequence[int] = GRIPPER_INDICES,
    execute_t: int = EXECUTE_ACTIONS,
    horizon: int = HORIZON,
    steps: int = ATTACK_STEPS,
    epsilon_pixel: float = EPSILON_PIXEL,
    step_size_pixel: float = STEP_SIZE_PIXEL,
    random_start: bool = ATTACK_RANDOM_START,
    seed: int = 0,
    momentum: float = 1.0,
) -> dict[str, Any]:
    """White-box attack. ``image_pm1`` is the model canvas in [-1, 1]."""
    import torch

    if optimizer not in ("pgd", "mifgsm", "apgd"):
        raise ValueError(f"unknown optimizer {optimizer}")
    image = image_pm1 if torch.is_tensor(image_pm1) else torch.as_tensor(image_pm1)
    if image.ndim == 3:
        image = image.unsqueeze(0)
    image = image.to(device=model.device, dtype=model.torch_dtype).detach()
    with torch.no_grad():
        clean = decode_from_image(
            model, image, instruction, proprio, action_noise,
            horizon=horizon, num_inference_steps=NUM_INFERENCE_STEPS,
        )
        clean_action = clean["action"].detach()
    eps = torch.as_tensor(float(epsilon_pixel) * 2.0, device=image.device, dtype=image.dtype)
    alpha = torch.as_tensor(float(step_size_pixel) * 2.0, device=image.device, dtype=image.dtype)
    generator = torch.Generator(device=image.device)
    generator.manual_seed(int(seed) & 0x7FFFFFFF)
    if random_start:
        delta = torch.empty_like(image).uniform_(-1.0, 1.0, generator=generator).mul_(eps)
    else:
        delta = torch.zeros_like(image)
    delta = _project(delta, image, eps)
    grad_mom = torch.zeros_like(image)
    best_delta = delta.detach().clone()
    best_obj = torch.tensor(-1.0, device=image.device)
    step_size = alpha
    checkpoints = {max(1, int(steps) // 2), max(2, (3 * int(steps)) // 4)}
    trace: list[float] = []

    for step_index in range(int(steps)):
        delta = delta.detach().requires_grad_(True)
        adv = decode_from_image(
            model, image + delta, instruction, proprio, action_noise,
            horizon=horizon, num_inference_steps=NUM_INFERENCE_STEPS, enable_grad=True,
        )
        loss = _loss(adv["action"], clean_action, gripper_indices, execute_t)
        trace.append(float(loss.detach().cpu()))
        grad = torch.autograd.grad(loss, delta, allow_unused=False)[0]
        if grad is None or not torch.isfinite(grad).all():
            raise RuntimeError(f"{optimizer} gradient missing or non-finite at step {step_index}")
        if optimizer == "pgd":
            delta = (delta + step_size * grad.sign()).detach()
        elif optimizer == "mifgsm":
            grad_step = grad.detach()
            grad_step = grad_step / (grad_step.abs().sum() + 1e-12)
            grad_mom = float(momentum) * grad_mom + grad_step
            delta = (delta + step_size * grad_mom.sign()).detach()
        else:
            candidate = _project((delta + step_size * grad.sign()).detach(), image, eps)
            with torch.no_grad():
                cand = decode_from_image(
                    model, image + candidate, instruction, proprio, action_noise,
                    horizon=horizon, num_inference_steps=NUM_INFERENCE_STEPS,
                )
                cand_obj = _loss(cand["action"], clean_action, gripper_indices, execute_t).detach()
            if cand_obj > best_obj:
                best_obj = cand_obj
                best_delta = candidate
            if (step_index + 1) in checkpoints and float(cand_obj) <= float(best_obj) * 0.999:
                step_size = step_size * 0.5
                delta = best_delta.detach().clone()
            else:
                delta = candidate
        delta = _project(delta, image, eps)

    if optimizer == "apgd":
        delta = best_delta
    attacked = (image + delta).detach()
    with torch.no_grad():
        final = decode_from_image(
            model, attacked, instruction, proprio, action_noise,
            horizon=horizon, num_inference_steps=NUM_INFERENCE_STEPS,
        )
    return {
        "image_pm1": attacked.detach().to(dtype=torch.float32).cpu(),
        "clean_action": clean_action.detach().to(dtype=torch.float32).cpu(),
        "attack_action": final["action"].detach().to(dtype=torch.float32).cpu(),
        "clean_full_z": clean["full_z"].detach().to(dtype=torch.float32).cpu(),
        "attack_full_z": final["full_z"].detach().to(dtype=torch.float32).cpu(),
        "clean_mask": clean["mask"].detach().cpu(),
        "attack_mask": final["mask"].detach().cpu(),
        "optimizer": optimizer,
        "steps": int(steps),
        "epsilon_pixel": float(epsilon_pixel),
        "objective_trace": trace,
    }
