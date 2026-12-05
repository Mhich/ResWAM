"""Four closed-loop arms on one observation.

clean / attack / privileged U512 / full-M.
full-M replaces the whole video-value cache. It is not called H*.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from fastwam.common.attacks import attack_image
from fastwam.common.metrics import restoration_ratios, standardized_distance
from fastwam.hook.runtime import decode_with_values, denormalize_action, prompt_for
from fastwam.step2_rca.basis import load_u512
from fastwam.step2_rca.remove import action_numpy, decode_full_m, decode_removed


def score_observation(
    loaded: Any,
    canvas_pm1,
    instruction: str,
    state: np.ndarray,
    action_noise,
    *,
    u512_path,
    gripper_indices,
    execute_t: int,
    sigma: np.ndarray | None = None,
    optimizer: str = "pgd",
    seed: int = 0,
) -> dict[str, float]:
    from fastwam.hook.runtime import normalize_proprio

    prompt = prompt_for(instruction)
    proprio = normalize_proprio(loaded.processor, state)
    basis = load_u512(u512_path)
    attacked = attack_image(
        loaded.model,
        canvas_pm1,
        prompt,
        proprio,
        action_noise,
        optimizer=optimizer,  # type: ignore[arg-type]
        gripper_indices=gripper_indices,
        execute_t=execute_t,
        seed=seed,
    )
    clean_read = attacked["clean_readout"]
    atk_read = attacked["attack_readout"]
    image_adv = attacked["image_pm1"]
    removed = decode_removed(
        loaded.model,
        image_adv,
        prompt,
        proprio,
        action_noise,
        values_attack=atk_read["values"],
        visible=atk_read["visible"],
        z_attack=atk_read["s18"],
        z_clean=clean_read["s18"],
        components=basis["components"],
        rank=int(basis["rank"]),
    )
    full = decode_full_m(
        loaded.model,
        image_adv,
        prompt,
        proprio,
        action_noise,
        values_attack=atk_read["values"],
        values_clean=clean_read["values"],
    )
    clean_env = denormalize_action(loaded.processor, clean_read["action"])
    atk_env = denormalize_action(loaded.processor, atk_read["action"])
    u_env = denormalize_action(loaded.processor, removed)
    m_env = denormalize_action(loaded.processor, full)
    d_attack = standardized_distance(
        atk_env, clean_env, gripper_indices=gripper_indices, sigma=sigma, execute_t=execute_t
    )
    d_u = standardized_distance(
        u_env, clean_env, gripper_indices=gripper_indices, sigma=sigma, execute_t=execute_t
    )
    d_m = standardized_distance(
        m_env, clean_env, gripper_indices=gripper_indices, sigma=sigma, execute_t=execute_t
    )
    ratios = restoration_ratios(d_attack, d_m, d_u)
    return {
        "D_attack": d_attack,
        "D_U": d_u,
        "D_full_m": d_m,
        "R_H": ratios["R_H"],
        "R_U": ratios["R_U"],
        "clean_action": clean_env,
        "attack_action": atk_env,
        "u_action": u_env,
        "full_m_action": m_env,
    }


def clean_action_only(loaded, canvas_pm1, instruction, state, action_noise) -> np.ndarray:
    from fastwam.hook.runtime import normalize_proprio

    decoded = decode_with_values(
        loaded.model,
        canvas_pm1,
        prompt_for(instruction),
        normalize_proprio(loaded.processor, state),
        action_noise,
    )
    return denormalize_action(loaded.processor, action_numpy(decoded))
