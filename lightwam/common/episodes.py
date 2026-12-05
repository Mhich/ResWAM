#!/usr/bin/env python3
"""Held-out / calibration episode loading and sealed replay."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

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
    ATTACK_RANDOM_START,
    ATTACK_STEPS,
    EPSILON_PIXEL,
    EVAL_CLOSEDLOOP,
    EVAL_OPENLOOP,
    EXECUTE_ACTIONS,
    GRIPPER_INDEX,
    HELD_OUT_DIR,
    HORIZON,
    INFER_SEED_BASE,
    PROBE_PERCENTILES,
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
        pgd_steps=ATTACK_STEPS,
        pgd_random_start=ATTACK_RANDOM_START,
        gripper_index=GRIPPER_INDEX,
        infer_seed=INFER_SEED_BASE,
        replay_tolerance=1e-5,
        outdir=outdir,
    )


def flatten_ids(split: Mapping[str, Sequence[str]]) -> list[str]:
    out: list[str] = []
    for family in ("libero_goal", "libero_object", "libero_spatial"):
        out.extend(list(split[family]))
    return out


def load_heldout_episode(episode_id: str) -> dict[str, Any]:
    path = HELD_OUT_DIR / "episodes" / f"{episode_id}.json"
    episode = json.loads(path.read_text())
    if episode.get("cohort") != "method_heldout":
        raise RuntimeError(f"{episode_id} cohort={episode.get('cohort')} != method_heldout")
    if episode.get("model") != "Light-WAM":
        raise RuntimeError(f"{episode_id} model mismatch")
    if not episode.get("success"):
        raise RuntimeError(f"{episode_id} is not a clean success")
    return episode


def eligible_positions(episode: Mapping[str, Any]) -> list[int]:
    return [
        pos
        for pos, step in enumerate(episode["steps"])
        if bool(step.get("retrieval_eligible", False))
    ]


def probe_positions(episode: Mapping[str, Any], percentiles: Sequence[float] = PROBE_PERCENTILES) -> list[int]:
    return _probe_positions(eligible_positions(episode), percentiles=percentiles, stride=1)


def replay_heldout(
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


def openloop_episode_ids() -> list[str]:
    return flatten_ids(EVAL_OPENLOOP)


def closedloop_episode_ids() -> list[str]:
    return flatten_ids(EVAL_CLOSEDLOOP)


def task_family(task_name: str) -> str:
    return str(task_name).split(":")[0]


def attack_seed(episode_id: str, replan_index: int) -> int:
    # Deterministic across processes (avoid PYTHONHASHSEED nondeterminism).
    digest = hashlib.md5(f"{episode_id}:{int(replan_index)}".encode()).hexdigest()
    return int(INFER_SEED_BASE) + (int(digest[:8], 16) % 1_000_000)
