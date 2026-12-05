#!/usr/bin/env python3
"""Same-state pooled-state interventions used by closed-loop oracles."""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

from typing import Any, Mapping, Optional, Sequence

import torch

from lightwam.hook.paired_attack import _infer_kwargs, _load_dependencies, pgd_action_discrepancy
from lightwam.hook.pooled_states import capture_forward, decode_from_pooled, merge_pooled
from lightwam.step2_rca.residual_svd import concat_states, project_residual, split_states
from lightwam.constants import EPSILON_PIXEL, GRIPPER_INDEX, HORIZON, LEVELS, PGD_RANDOM_START, PGD_STEPS, STEP_SIZE_PIXEL, WORLD_INTERFACE_KEY


def model_from_obs(obs: Mapping[str, Any], *, device: str, ckpt: str):
    helpers, _ = _load_dependencies()
    model, processor, image, proprio, proprio_norm = helpers._obs_to_model_input(
        dict(obs), device=device, ckpt=ckpt
    )
    model.eval()
    return helpers, model, processor, image, proprio_norm


def infer_pack(model, instruction: str, image, proprio_norm, *, device: str):
    return _infer_kwargs(
        model, instruction, image, proprio_norm, horizon=HORIZON, device=device
    )


def attack_image(
    obs,
    instruction: str,
    *,
    device: str,
    ckpt: str,
    seed: int,
    steps: int | None = None,
    epsilon_pixel: float | None = None,
    step_size_pixel: float | None = None,
    random_start: bool | None = None,
):
    return pgd_action_discrepancy(
        obs,
        instruction,
        horizon=HORIZON,
        seed=int(seed),
        world_key=WORLD_INTERFACE_KEY,
        epsilon_pixel=float(EPSILON_PIXEL if epsilon_pixel is None else epsilon_pixel),
        step_size_pixel=float(STEP_SIZE_PIXEL if step_size_pixel is None else step_size_pixel),
        steps=int(PGD_STEPS if steps is None else steps),
        random_start=PGD_RANDOM_START if random_start is None else bool(random_start),
        gripper_index=GRIPPER_INDEX,
        device=device,
        ckpt=ckpt,
    )


def attack_image_random(obs, instruction: str, *, device: str, ckpt: str, seed: int, epsilon_pixel: float | None = None):
    helpers, model, processor, image, proprio_norm = model_from_obs(obs, device=device, ckpt=ckpt)
    del helpers, processor, proprio_norm
    eps = float(EPSILON_PIXEL if epsilon_pixel is None else epsilon_pixel) * 2.0
    generator = torch.Generator(device=image.device)
    generator.manual_seed(int(seed) ^ 0x9E3779B9)
    delta = torch.empty_like(image).uniform_(-1.0, 1.0, generator=generator).mul_(eps)
    delta = torch.minimum(torch.maximum(delta, torch.full_like(delta, -eps)), torch.full_like(delta, eps))
    delta = torch.maximum(torch.minimum(delta, 1.0 - image), -1.0 - image)
    adv = image + delta
    return {
        "input_adv_normalized": adv.detach().to(dtype=torch.float32).cpu().numpy(),
        "pgd_steps": 0,
        "pgd_epsilon_pixel": float(EPSILON_PIXEL if epsilon_pixel is None else epsilon_pixel),
        "objective": "uniform_linf_noise",
    }


def attack_image_adaptive(
    obs,
    instruction: str,
    *,
    device: str,
    ckpt: str,
    seed: int,
    module,
    basis: torch.Tensor,
    levels,
    steps: int | None = None,
    epsilon_pixel: float | None = None,
    step_size_pixel: float | None = None,
):
    """PGD against the defended action, not the undefended head."""
    from lightwam.hook.paired_attack import _model_dtype_bound
    from lightwam.common.metrics import attack_objective

    helpers, model, processor, image, proprio_norm = model_from_obs(obs, device=device, ckpt=ckpt)
    del helpers, processor
    infer = infer_pack(model, instruction, image, proprio_norm, device=device)
    with torch.no_grad():
        clean_raw = capture_forward(model, infer)["action"]
    eps = _model_dtype_bound(float(EPSILON_PIXEL if epsilon_pixel is None else epsilon_pixel) * 2.0, image)
    alpha = _model_dtype_bound(float(STEP_SIZE_PIXEL if step_size_pixel is None else step_size_pixel) * 2.0, image)
    n_steps = int(PGD_STEPS if steps is None else steps)
    generator = torch.Generator(device=image.device)
    generator.manual_seed(int(seed) ^ 0xA5A5A5A5)
    if PGD_RANDOM_START:
        delta = torch.empty_like(image).uniform_(-1.0, 1.0, generator=generator).mul_(eps)
    else:
        delta = torch.zeros_like(image)
    delta = torch.maximum(torch.minimum(delta, 1.0 - image), -1.0 - image).detach()
    expert = model.state_fusion_action_expert
    for _ in range(n_steps):
        delta = delta.detach().requires_grad_(True)
        infer_adv = dict(infer)
        infer_adv["input_image"] = image + delta
        cap_adv = capture_forward(model, infer_adv, enable_grad=True)
        raw_def = apply_learned(expert, cap_adv["pooled"], levels=levels, module=module, basis=basis)
        objective = attack_objective(raw_def, clean_raw)
        gradient = torch.autograd.grad(objective, delta, only_inputs=True, allow_unused=False)[0]
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError("adaptive PGD gradient is missing or non-finite")
        delta = (delta + alpha * gradient.sign()).detach()
        delta = torch.minimum(torch.maximum(delta, -eps), eps)
        delta = torch.maximum(torch.minimum(delta, 1.0 - image), -1.0 - image).detach()
    with torch.no_grad():
        adv = image + delta
    return {
        "input_adv_normalized": adv.detach().to(dtype=torch.float32).cpu().numpy(),
        "pgd_steps": n_steps,
        "pgd_epsilon_pixel": float(EPSILON_PIXEL if epsilon_pixel is None else epsilon_pixel),
        "objective": "adaptive_defended_continuous_raw_mse",
    }


def restore_subset(
    expert,
    pooled_adv: Mapping[int, torch.Tensor],
    pooled_clean: Mapping[int, torch.Tensor],
    subset: Sequence[int],
) -> torch.Tensor:
    mixed = merge_pooled(pooled_adv, {int(layer): pooled_clean[int(layer)] for layer in subset})
    return decode_from_pooled(expert, mixed, action_horizon=HORIZON)


def apply_rank_oracle(
    expert,
    pooled_adv: Mapping[int, torch.Tensor],
    pooled_clean: Mapping[int, torch.Tensor],
    *,
    levels: Sequence[int],
    vt,
    rank: int,
) -> torch.Tensor:
    import numpy as np

    adv = {int(k): v.detach().float().cpu().numpy() for k, v in pooled_adv.items()}
    clean = {int(k): v.detach().float().cpu().numpy() for k, v in pooled_clean.items()}
    x_adv = concat_states(adv, levels)
    x_clean = concat_states(clean, levels)
    delta_r = project_residual(x_clean - x_adv, vt, rank)
    repaired = split_states(x_adv + delta_r, adv, levels)
    tensors = {
        layer: torch.as_tensor(repaired[layer], device=next(iter(pooled_adv.values())).device, dtype=next(iter(pooled_adv.values())).dtype)
        for layer in levels
    }
    # keep unrestored levels at attacked values
    mixed = merge_pooled(pooled_adv, tensors)
    return decode_from_pooled(expert, mixed, action_horizon=HORIZON)


def apply_learned(
    expert,
    pooled_adv: Mapping[int, torch.Tensor],
    *,
    levels: Sequence[int],
    module,
    basis: torch.Tensor,
) -> torch.Tensor:
    x_adv = torch.cat([pooled_adv[int(layer)].reshape(1, -1) for layer in levels], dim=-1).to(
        dtype=basis.dtype, device=basis.device
    )
    delta = module.residual(x_adv, basis).to(dtype=next(iter(pooled_adv.values())).dtype)
    offset = 0
    repaired = dict(pooled_adv)
    for layer in levels:
        width = int(pooled_adv[int(layer)].reshape(-1).numel())
        chunk = delta[:, offset : offset + width].reshape(pooled_adv[int(layer)].shape)
        repaired[int(layer)] = pooled_adv[int(layer)] + chunk.to(device=pooled_adv[int(layer)].device)
        offset += width
    return decode_from_pooled(expert, repaired, action_horizon=HORIZON)
