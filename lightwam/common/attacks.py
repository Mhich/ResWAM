#!/usr/bin/env python3
"""Attack objectives and optimizers.

Optimizers: pgd | mifgsm | apgd.
Objectives: action_mse | position_l2 (continuous xyz DoFs only).
Perturbation budget matches discovery: ε=8/255, α=2/255, K=10, random start.
"""

from __future__ import annotations
from typing import Any, Dict, Literal, Mapping

import torch

from lightwam.hook.paired_attack import (
    _forward,
    _infer_kwargs,
    _load_dependencies,
    _model_dtype_bound,
    _numpy_f32,
    differentiable_backend_name,
)

from lightwam.short.config import (
    ATTACK_RANDOM_START,
    ATTACK_STEPS,
    EPSILON_PIXEL,
    GRIPPER_INDEX,
    HORIZON,
    POSITION_DOFS,
    STEP_SIZE_PIXEL,
    WORLD_INTERFACE_KEY,
)

OptimizerName = Literal["pgd", "mifgsm", "apgd"]
ObjectiveName = Literal["action_mse", "position_l2"]


def _continuous_indices(action_dim: int, gripper_index: int = GRIPPER_INDEX) -> list[int]:
    grip = int(gripper_index) if gripper_index >= 0 else action_dim + int(gripper_index)
    return [i for i in range(action_dim) if i != grip]


def attack_loss(
    adv_raw: torch.Tensor,
    clean_raw: torch.Tensor,
    *,
    objective: ObjectiveName,
    gripper_index: int = GRIPPER_INDEX,
) -> torch.Tensor:
    pred = adv_raw if adv_raw.ndim == 3 else adv_raw.unsqueeze(0)
    target = clean_raw.detach()
    if target.ndim == 2:
        target = target.unsqueeze(0)
    target = target.to(device=pred.device, dtype=pred.dtype)
    if objective == "action_mse":
        idx = _continuous_indices(int(pred.shape[-1]), gripper_index)
        return torch.mean(torch.square(pred[..., idx] - target[..., idx]))
    if objective == "position_l2":
        idx = list(POSITION_DOFS)
        return torch.mean(torch.square(pred[..., idx] - target[..., idx]))
    raise ValueError(f"unknown objective {objective}")


def _project_delta(delta: torch.Tensor, image: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    delta = torch.minimum(torch.maximum(delta, -eps), eps)
    return torch.maximum(torch.minimum(delta, 1.0 - image), -1.0 - image).detach()


def attack_normalized_image(
    raw_obs: Mapping[str, Any],
    instruction: str,
    *,
    optimizer: OptimizerName = "pgd",
    objective: ObjectiveName = "action_mse",
    horizon: int = HORIZON,
    seed: int,
    epsilon_pixel: float = EPSILON_PIXEL,
    step_size_pixel: float = STEP_SIZE_PIXEL,
    steps: int = ATTACK_STEPS,
    random_start: bool = ATTACK_RANDOM_START,
    gripper_index: int = GRIPPER_INDEX,
    device: str = "cuda",
    ckpt: str | None = None,
    momentum: float = 1.0,
) -> Dict[str, Any]:
    """White-box L∞ attack on LightWAM normalized image ([-1,1] scale uses 2ε)."""
    if steps <= 0 or epsilon_pixel <= 0.0 or step_size_pixel <= 0.0:
        raise ValueError("steps/epsilon/step_size must be positive")
    helpers, _ = _load_dependencies()
    model, processor, image, proprio, proprio_norm = helpers._obs_to_model_input(
        dict(raw_obs), device=device, ckpt=ckpt
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    with torch.no_grad():
        clean_raw, _, _ = _forward(
            model=model,
            image=image,
            proprio_norm=proprio_norm,
            instruction=instruction,
            horizon=horizon,
            world_key=WORLD_INTERFACE_KEY,
            device=device,
            capture_world=False,
        )
        official_kwargs = _infer_kwargs(
            model, instruction, image, proprio_norm, horizon=horizon, device=device
        )
        official_raw = model.infer_action(**official_kwargs)["action"]
        official_raw = torch.as_tensor(official_raw, device=clean_raw.device, dtype=clean_raw.dtype)
        if official_raw.ndim == 2:
            official_raw = official_raw.unsqueeze(0)
        if clean_raw.ndim == 2:
            clean_raw = clean_raw.unsqueeze(0)
        parity_error = float(torch.max(torch.abs(clean_raw - official_raw)).cpu())
        if parity_error > 5e-4:
            raise RuntimeError(f"differentiable parity failed: {parity_error}")
    clean_raw = clean_raw.detach()
    eps = _model_dtype_bound(float(epsilon_pixel) * 2.0, image)
    alpha = _model_dtype_bound(float(step_size_pixel) * 2.0, image)
    generator = torch.Generator(device=image.device)
    generator.manual_seed(int(seed) & 0x7FFFFFFF)
    if random_start:
        delta = torch.empty_like(image).uniform_(-1.0, 1.0, generator=generator).mul_(eps)
    else:
        delta = torch.zeros_like(image)
    delta = _project_delta(delta, image, eps)

    gradient_norms: list[float] = []
    objective_trace: list[float] = []
    grad_mom = torch.zeros_like(image)
    # APGD bookkeeping
    best_delta = delta.detach().clone()
    best_obj = torch.tensor(-1.0, device=image.device)
    step_size = alpha
    checkpoints = {max(1, steps // 2), max(2, (3 * steps) // 4)}

    for t in range(int(steps)):
        delta = delta.detach().requires_grad_(True)
        adv_raw, _, _ = _forward(
            model=model,
            image=image + delta,
            proprio_norm=proprio_norm,
            instruction=instruction,
            horizon=horizon,
            world_key=WORLD_INTERFACE_KEY,
            device=device,
            capture_world=False,
        )
        if adv_raw.ndim == 2:
            adv_raw = adv_raw.unsqueeze(0)
        if not bool(adv_raw.requires_grad):
            raise RuntimeError("action has no image gradient")
        loss = attack_loss(adv_raw, clean_raw, objective=objective, gripper_index=gripper_index)
        objective_trace.append(float(loss.detach().cpu()))
        gradient = torch.autograd.grad(loss, delta, only_inputs=True, allow_unused=False)[0]
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError(f"{optimizer} gradient missing/non-finite at step {t}")
        gnorm = float(gradient.detach().abs().mean().cpu())
        gradient_norms.append(gnorm)
        if gnorm == 0.0:
            raise RuntimeError(f"{optimizer} gradient is zero at step {t}")

        if optimizer == "pgd":
            delta = (delta + step_size * gradient.sign()).detach()
        elif optimizer == "mifgsm":
            g = gradient.detach()
            g = g / (g.abs().sum() + 1e-12)
            grad_mom = float(momentum) * grad_mom + g
            delta = (delta + step_size * grad_mom.sign()).detach()
        elif optimizer == "apgd":
            # Maximize loss; keep best-so-far; halve step at checkpoints if no improve.
            g = gradient.detach()
            candidate = (delta + step_size * g.sign()).detach()
            candidate = _project_delta(candidate, image, eps)
            with torch.no_grad():
                cand_raw, _, _ = _forward(
                    model=model,
                    image=image + candidate,
                    proprio_norm=proprio_norm,
                    instruction=instruction,
                    horizon=horizon,
                    world_key=WORLD_INTERFACE_KEY,
                    device=device,
                    capture_world=False,
                )
                if cand_raw.ndim == 2:
                    cand_raw = cand_raw.unsqueeze(0)
                cand_obj = attack_loss(
                    cand_raw, clean_raw, objective=objective, gripper_index=gripper_index
                ).detach()
            if cand_obj > best_obj:
                best_obj = cand_obj
                best_delta = candidate
            if (t + 1) in checkpoints and cand_obj <= best_obj * 0.999:
                step_size = step_size * 0.5
                delta = best_delta.detach().clone()
            else:
                delta = candidate
        else:
            raise ValueError(optimizer)
        delta = _project_delta(delta, image, eps)

    if optimizer == "apgd":
        delta = best_delta

    if not any(v > 0.0 for v in gradient_norms):
        raise RuntimeError(f"{optimizer} all gradients zero")

    with torch.no_grad():
        adv_raw, worlds, meta = _forward(
            model=model,
            image=image + delta,
            proprio_norm=proprio_norm,
            instruction=instruction,
            horizon=horizon,
            world_key=WORLD_INTERFACE_KEY,
            device=device,
        )
    if worlds is None:
        raise RuntimeError("final attack forward missing world interface")
    action = helpers._to_execution_action(adv_raw, processor)
    linf = float(delta.detach().to(dtype=torch.float32).abs().max().cpu() / 2.0)
    if linf > float(epsilon_pixel) + 1e-6:
        raise RuntimeError(f"linf {linf} exceeds epsilon {epsilon_pixel}")

    return {
        "action_raw_normalized": _numpy_f32(adv_raw),
        "action_env": action,
        "world_vec": worlds[WORLD_INTERFACE_KEY],
        "world_candidates": worlds,
        "world_meta": meta,
        "state_vec": proprio,
        "seed": int(seed),
        "optimizer": optimizer,
        "objective": objective,
        "attack_linf_pixel": linf,
        "attack_l2_pixel": float(
            torch.sqrt(torch.mean(torch.square(delta.detach().to(dtype=torch.float32) / 2.0))).cpu()
        ),
        "pgd_steps": int(steps),
        "pgd_step_size_pixel": float(step_size_pixel),
        "pgd_epsilon_pixel": float(epsilon_pixel),
        "pgd_gradient_abs_mean": gradient_norms,
        "objective_trace": objective_trace,
        "objective_final": float(objective_trace[-1]) if objective_trace else None,
        "objective_clean_ref": 0.0,
        "differentiable_backend": differentiable_backend_name(model),
        "official_action_parity_max_abs": parity_error,
        "input_clean_normalized": _numpy_f32(image),
        "input_adv_normalized": _numpy_f32(image + delta),
        "perturbation_normalized": _numpy_f32(delta),
        "position_dofs": list(POSITION_DOFS) if objective == "position_l2" else None,
    }
