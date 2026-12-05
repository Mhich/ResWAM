"""Replay sealed Light-WAM clean-reference episodes without touching discovery."""

from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from lightwam.common.io import project_action_chunk
from lightwam.hook.collect import (
    _bind_ckpt,
    _load_env,
    _probe_positions,
    _raw_obs,
    _reset_for_episode,
    _safe_step,
)
from lightwam.paths import HOOK_ROOT
from lightwam.short.config import (
    CLEAN_REFERENCE,
    EPSILON_PIXEL,
    EXECUTE_ACTIONS,
    GRIPPER_INDEX,
    HORIZON,
    INFER_SEED_BASE,
    PGD_RANDOM_START,
    PGD_STEPS,
    PROBE_PERCENTILES,
    REFERENCE_EPISODES,
    STEP_SIZE_PIXEL,
    WARMUP_STEPS,
    WORLD_INTERFACE_KEY,
)


def runner_args(*, device: str, outdir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        hook_root=str(HOOK_ROOT),
        max_steps=800,
        warmup_steps=WARMUP_STEPS,
        horizon=HORIZON,
        execute_actions=EXECUTE_ACTIONS,
        device=device,
        ckpt=None,
        world_interface_key=WORLD_INTERFACE_KEY,
        epsilon_pixel=EPSILON_PIXEL,
        step_size_pixel=STEP_SIZE_PIXEL,
        pgd_steps=PGD_STEPS,
        pgd_random_start=PGD_RANDOM_START,
        gripper_index=GRIPPER_INDEX,
        infer_seed=INFER_SEED_BASE,
        replay_tolerance=1e-5,
        outdir=outdir,
    )


def reference_episode_ids() -> list[str]:
    ids: list[str] = []
    for family in ("libero_goal:0", "libero_object:0", "libero_spatial:0"):
        ids.extend(REFERENCE_EPISODES[family])
    return ids


def load_reference_episode(episode_id: str) -> dict[str, Any]:
    path = CLEAN_REFERENCE / "episodes" / f"{episode_id}.json"
    episode = json.loads(path.read_text())
    if episode.get("cohort") != "reference":
        raise RuntimeError(f"{episode_id} is not a sealed reference episode")
    if episode.get("model") != "Light-WAM":
        raise RuntimeError(f"{episode_id} is not a Light-WAM episode")
    return episode


def eligible_positions(episode: Mapping[str, Any]) -> list[int]:
    return [
        pos
        for pos, step in enumerate(episode["steps"])
        if bool(step.get("retrieval_eligible", False))
    ]


def probe_positions(episode: Mapping[str, Any], percentiles: Sequence[float]) -> list[int]:
    return _probe_positions(eligible_positions(episode), percentiles=percentiles, stride=1)


def replay_episode(
    episode: Mapping[str, Any],
    args: SimpleNamespace,
    *,
    on_step: Callable[[int, Mapping[str, Any], Mapping[str, Any], bool], None],
    percentiles: Sequence[float] = PROBE_PERCENTILES,
) -> None:
    env = _load_env(Path(args.hook_root), max_steps=args.max_steps)
    task = dict(episode["task"])
    _bind_ckpt(args, task)
    _reset_for_episode(env, task, int(episode["initial_state_index"]), args.warmup_steps)
    probe = set(probe_positions(episode, percentiles))
    try:
        for stored_position, stored in enumerate(episode["steps"]):
            recorded = np.asarray(stored["action_exec_chunk"], dtype=np.float64)
            obs = _raw_obs(env)
            on_step(stored_position, stored, obs, stored_position in probe)
            executed = np.asarray(recorded[:EXECUTE_ACTIONS], dtype=np.float32)
            _, done, _ = _safe_step(env, executed)
            if done:
                break
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()


def recorded_exec(stored: Mapping[str, Any]) -> np.ndarray:
    return project_action_chunk(np.asarray(stored["action_exec_chunk"], dtype=np.float64)[:EXECUTE_ACTIONS])
