"""One LIBERO episode. The env stays in the official LIBERO checkout."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from enfold.constants import HORIZON, LIBERO_CANVAS_HW, LIBERO_REPLAN, WARMUP_STEPS
from enfold.hook.cameras import canvas_to_model, compose_libero
from enfold.hook.runtime import load_model, sample_action_noise
from enfold.paths import apply_runtime_env


def _official_helpers():
    apply_runtime_env()
    from libero.libero import benchmark
    from libero_utils import get_libero_dummy_action, get_libero_env, get_libero_image, quat2axisangle

    return benchmark, get_libero_env, get_libero_image, get_libero_dummy_action, quat2axisangle


def _state_from_obs(obs: dict, quat2axisangle) -> np.ndarray:
    return np.concatenate(
        (
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)


def prepare_canvas(obs: dict) -> np.ndarray:
    _, _, get_libero_image, _, _ = _official_helpers()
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
    execute_t: int = LIBERO_REPLAN,
    device: str = "cuda",
    seed: int = 0,
) -> dict[str, Any]:
    """``arm_action(model, processor, canvas_chw, state, instruction, noise) -> env action."""
    benchmark, get_libero_env, _, dummy, quat2axisangle = _official_helpers()
    task_suite = benchmark.get_benchmark_dict()[suite_name]()
    task = task_suite.get_task(int(task_id))
    env, _description = get_libero_env(task, resolution=256, seed=int(seed))
    env.reset()
    init_states = task_suite.get_task_init_states(int(task_id))
    obs = env.set_init_state(init_states[int(init_index)])
    for _ in range(WARMUP_STEPS):
        obs, _, _, _ = env.step(dummy())
    model, processor = load_model("libero", device=device)
    instruction = str(task.language)
    success = False
    steps = 0
    try:
        while steps < int(max_steps) and not success:
            canvas = prepare_canvas(obs)
            state = _state_from_obs(obs, quat2axisangle)
            noise = sample_action_noise(model, horizon=HORIZON, seed=seed + steps)
            chunk = np.asarray(
                arm_action(model, processor, canvas, state, instruction, noise),
                dtype=np.float64,
            )
            take = min(int(execute_t), int(chunk.shape[0]))
            for local in range(take):
                obs, _, done, _ = env.step(chunk[local].tolist())
                steps += 1
                success = bool(done)
                if success or steps >= int(max_steps):
                    break
    finally:
        env.close()
    return {"success": success, "steps": steps, "task_id": int(task_id), "suite": suite_name}
