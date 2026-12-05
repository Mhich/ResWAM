"""Four arms on one observation: clean, attack, U, full_z."""

from __future__ import annotations

from typing import Any

import numpy as np

from enfold.common.attacks import attack_image
from enfold.common.metrics import restoration_ratios, standardized_distance
from enfold.hook.runtime import decode_from_image, denormalize_action, normalize_proprio
from enfold.step2_rca.basis import load_basis
from enfold.step2_rca.remove import decode_full_z, decode_removed


def score_observation(
    model: Any,
    processor: Any,
    canvas_pm1,
    instruction: str,
    state: np.ndarray,
    action_noise,
    *,
    basis_path,
    suite: str,
    gripper_indices,
    execute_t: int,
    sigma: np.ndarray | None = None,
    optimizer: str = "pgd",
    seed: int = 0,
) -> dict[str, float]:
    proprio = normalize_proprio(processor, state)
    if hasattr(proprio, "to"):
        proprio = proprio.to(device=model.device, dtype=model.torch_dtype)
    loaded = load_basis(basis_path)
    attacked = attack_image(
        model,
        canvas_pm1,
        instruction,
        proprio,
        action_noise,
        optimizer=optimizer,  # type: ignore[arg-type]
        gripper_indices=gripper_indices,
        execute_t=execute_t,
        seed=seed,
    )
    removed = decode_removed(
        model,
        attacked["attack_full_z"].to(device=model.device, dtype=model.torch_dtype),
        attacked["clean_full_z"].to(device=model.device, dtype=model.torch_dtype),
        attacked["attack_mask"].to(device=model.device),
        proprio,
        action_noise,
        loaded,
    )
    replaced = decode_full_z(
        model,
        attacked["attack_full_z"].to(device=model.device, dtype=model.torch_dtype),
        attacked["clean_full_z"].to(device=model.device, dtype=model.torch_dtype),
        attacked["clean_mask"].to(device=model.device),
        proprio,
        action_noise,
    )
    clean_env = denormalize_action(processor, attacked["clean_action"], suite=suite)
    atk_env = denormalize_action(processor, attacked["attack_action"], suite=suite)
    u_env = denormalize_action(processor, removed, suite=suite)
    z_env = denormalize_action(processor, replaced, suite=suite)
    d_attack = standardized_distance(
        atk_env, clean_env, gripper_indices=gripper_indices, sigma=sigma, execute_t=execute_t
    )
    d_u = standardized_distance(
        u_env, clean_env, gripper_indices=gripper_indices, sigma=sigma, execute_t=execute_t
    )
    d_z = standardized_distance(
        z_env, clean_env, gripper_indices=gripper_indices, sigma=sigma, execute_t=execute_t
    )
    ratios = restoration_ratios(d_attack, d_z, d_u)
    return {
        "D_attack": d_attack,
        "D_U": d_u,
        "D_full_z": d_z,
        "R_full_z": ratios["R_full_z"],
        "R_U": ratios["R_U"],
    }


def clean_action_only(model, processor, canvas_pm1, instruction, state, action_noise, *, suite: str) -> np.ndarray:
    proprio = normalize_proprio(processor, state)
    if hasattr(proprio, "to"):
        proprio = proprio.to(device=model.device, dtype=model.torch_dtype)
    decoded = decode_from_image(model, canvas_pm1, instruction, proprio, action_noise)
    return denormalize_action(processor, decoded["action"], suite=suite)
