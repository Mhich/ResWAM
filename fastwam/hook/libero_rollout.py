"""One LIBERO episode with the four ResWAM arms.

Uses the official LIBERO env and the image layout inside the Fast-WAM checkout.
This file does not vendor either tree.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from fastwam.constants import HORIZON, LIBERO_CANVAS_HW, WARMUP_STEPS
from fastwam.hook.cameras import canvas_to_model, compose_libero
from fastwam.hook.runtime import load_model, sample_action_noise
from fastwam.paths import apply_runtime_env


def _official_helpers():
    apply_runtime_env()
    from libero.libero import benchmark
    from libero_utils import get_libero_dummy_action, get_libero_env, get_libero_image

    return benchmark, get_libero_env, get_libero_image, get_libero_dummy_action


def _state_from_obs(obs: dict) -> np.ndarray:
    from libero_utils import quat2axisangle

    return np.concatenate(
        (
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)


def prepare_canvas(obs: dict) -> np.ndarray:
    _, _, get_libero_image, _ = _official_helpers()
    images = get_libero_image(obs)
    canvas = compose_libero(images["image"], images["wrist_image"])
    if canvas.shape[:2] != LIBERO_CANVAS_HW:
        raise RuntimeError(f"LIBERO canvas {canvas.shape}")
    return canvas_to_model(canvas)


def rollout(
    *,
    suite_name: str,
    task_id: int,
    init_index: int,
    arm_action: Callable[[Any, np.ndarray, np.ndarray, str, Any], np.ndarray],
    max_steps: int,
    execute_t: int,
    device: str = "cuda",
    seed: int = 0,
) -> dict[str, Any]:
    """``arm_action(loaded, canvas_chw, state, instruction, noise) -> [T, D] env action."""
    benchmark, get_libero_env, _, dummy = _official_helpers()
    task_suite = benchmark.get_benchmark_dict()[suite_name]()
    task = task_suite.get_task(int(task_id))
    env, _description = get_libero_env(task, resolution=256, seed=int(seed))
    env.reset()
    init_states = task_suite.get_task_init_states(int(task_id))
    obs = env.set_init_state(init_states[int(init_index)])
    for _ in range(WARMUP_STEPS):
        obs, _, _, _ = env.step(dummy())
    loaded = load_model("libero", device=device)
    instruction = str(task.language)
    success = False
    steps = 0
    try:
        while steps < int(max_steps) and not success:
            canvas = prepare_canvas(obs)
            state = _state_from_obs(obs)
            noise = sample_action_noise(loaded.model, horizon=HORIZON, seed=seed + steps)
            chunk = np.asarray(arm_action(loaded, canvas, state, instruction, noise), dtype=np.float64)
            take = min(int(execute_t), int(chunk.shape[0]))
            for local in range(take):
                obs, _, done, info = env.step(chunk[local].tolist())
                steps += 1
                success = bool(info.get("success", False)) if isinstance(info, dict) else False
                if done or success or steps >= int(max_steps):
                    break
    finally:
        close = getattr(env, "close", None)
        if close:
            close()
    return {"success": bool(success), "steps": int(steps), "suite": suite_name, "task_id": int(task_id)}
