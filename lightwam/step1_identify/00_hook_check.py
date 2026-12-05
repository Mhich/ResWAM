#!/usr/bin/env python3
"""Stage 0: hook correctness on pooled states s_8, s_16, s_24.

Uses sealed Light-WAM reference episodes and the locked discovery PGD. Discovery
queries are not used. If all-s restore fails, stop the method.
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import torch


from lightwam.common.io import write_json
from lightwam.hook.paired_attack import _infer_kwargs, _load_dependencies, pgd_action_discrepancy
from lightwam.hook.collect import (
    _bind_ckpt,
    _load_env,
    _probe_positions,
    _raw_obs,
    _reset_for_episode,
    _safe_step,
)
from lightwam.hook.pooled_states import capture_forward, decode_from_pooled, merge_pooled
from lightwam.paths import HOOK_ROOT
from lightwam.short.config import (
    CLEAN_REFERENCE,
    EPSILON_PIXEL,
    EXECUTE_ACTIONS,
    GRIPPER_INDEX,
    HORIZON,
    LEVELS,
    PGD_RANDOM_START,
    PGD_STEPS,
    PROBE_PERCENTILES,
    RUN_ROOT,
    SCHEMA_VERSION,
    STEP_SIZE_PIXEL,
    WARMUP_STEPS,
)


def _as_action(value: Any) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    return tensor.detach().to(dtype=torch.float32, device="cpu").reshape(-1)


def _max_abs(left: Any, right: Any) -> float:
    a = _as_action(left)
    b = _as_action(right)
    if a.numel() != b.numel():
        raise ValueError(f"action size mismatch {tuple(a.shape)} vs {tuple(b.shape)}")
    return float(torch.max(torch.abs(a - b)))


def _to_cpu(pooled: Dict[int, torch.Tensor]) -> Dict[int, np.ndarray]:
    return {int(k): v.detach().to(dtype=torch.float32).cpu().numpy() for k, v in pooled.items()}


def _as_tensor(payload: Dict[int, np.ndarray], *, device, dtype) -> Dict[int, torch.Tensor]:
    return {
        int(k): torch.as_tensor(v, device=device, dtype=dtype)
        for k, v in payload.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", nargs="+", default=["ep_0000", "ep_0001"])
    parser.add_argument("--max-queries", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--outdir", type=Path, default=RUN_ROOT / "stage0_hook")
    parser.add_argument("--atol-repeat", type=float, default=5e-4)
    parser.add_argument("--atol-restore", type=float, default=5e-3)
    parser.add_argument("--atol-hs", type=float, default=5e-4)
    args = parser.parse_args()
    if args.outdir.exists() and any(args.outdir.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.outdir}")

    runner_args = SimpleNamespace(
        hook_root=str(HOOK_ROOT),
        max_steps=800,
        warmup_steps=WARMUP_STEPS,
        horizon=HORIZON,
        execute_actions=EXECUTE_ACTIONS,
        device=args.device,
        ckpt=None,
        world_interface_key="fused_world_state",
        epsilon_pixel=EPSILON_PIXEL,
        step_size_pixel=STEP_SIZE_PIXEL,
        pgd_steps=PGD_STEPS,
        pgd_random_start=PGD_RANDOM_START,
        gripper_index=GRIPPER_INDEX,
        infer_seed=34_000_000,
        replay_tolerance=1e-5,
        outdir=args.outdir,
    )

    rows: List[Dict[str, Any]] = []
    args.outdir.mkdir(parents=True, exist_ok=True)
    for episode_id in args.episodes:
        if len(rows) >= args.max_queries:
            break
        episode = json.loads((CLEAN_REFERENCE / "episodes" / f"{episode_id}.json").read_text())
        if episode.get("cohort") != "reference":
            raise RuntimeError(f"{episode_id} is not a sealed reference episode")
        task = dict(episode["task"])
        env = _load_env(Path(runner_args.hook_root), max_steps=runner_args.max_steps)
        _bind_ckpt(runner_args, task)
        _reset_for_episode(env, task, int(episode["initial_state_index"]), runner_args.warmup_steps)
        eligible = [
            pos
            for pos, step in enumerate(episode["steps"])
            if bool(step.get("retrieval_eligible", False))
        ]
        probe_pos = set(_probe_positions(eligible, percentiles=PROBE_PERCENTILES, stride=1))
        try:
            for stored_position, stored in enumerate(episode["steps"]):
                if len(rows) >= args.max_queries:
                    break
                recorded = np.asarray(stored["action_exec_chunk"], dtype=np.float64)
                obs = _raw_obs(env)
                if stored_position in probe_pos:
                    helpers, _ = _load_dependencies()
                    model, processor, image, proprio, proprio_norm = helpers._obs_to_model_input(
                        dict(obs), device=args.device, ckpt=runner_args.ckpt
                    )
                    model.eval()
                    infer = _infer_kwargs(
                        model,
                        str(task["instruction"]),
                        image,
                        proprio_norm,
                        horizon=HORIZON,
                        device=args.device,
                    )
                    cap1 = capture_forward(model, infer)
                    cap2 = capture_forward(model, infer)
                    official = model.infer_action(**infer)["action"]
                    repeat_err = _max_abs(cap1["action"], cap2["action"])
                    official_err = _max_abs(cap1["action"], official)
                    attacked = pgd_action_discrepancy(
                        obs,
                        str(task["instruction"]),
                        horizon=HORIZON,
                        seed=0,
                        world_key="fused_world_state",
                        epsilon_pixel=EPSILON_PIXEL,
                        step_size_pixel=STEP_SIZE_PIXEL,
                        steps=PGD_STEPS,
                        random_start=PGD_RANDOM_START,
                        gripper_index=GRIPPER_INDEX,
                        device=args.device,
                        ckpt=runner_args.ckpt,
                    )
                    adv_image = torch.as_tensor(
                        attacked["input_adv_normalized"], device=model.device, dtype=model.torch_dtype
                    )
                    infer_adv = dict(infer)
                    infer_adv["input_image"] = adv_image
                    cap_adv = capture_forward(model, infer_adv)
                    expert = model.state_fusion_action_expert
                    restored_all = decode_from_pooled(
                        expert, cap1["pooled"], action_horizon=HORIZON
                    )
                    all_s_err = _max_abs(restored_all, cap1["action"])
                    mixed = merge_pooled(cap_adv["pooled"], cap1["pooled"])
                    restored_from_adv = decode_from_pooled(expert, mixed, action_horizon=HORIZON)
                    all_s_from_adv_err = _max_abs(restored_from_adv, cap1["action"])

                    hs_err = {}
                    for layer in LEVELS:
                        act_s = decode_from_pooled(
                            expert,
                            merge_pooled(cap_adv["pooled"], {layer: cap1["pooled"][layer]}),
                            action_horizon=HORIZON,
                        )
                        cap_h = capture_forward(
                            model,
                            infer_adv,
                            replace_hidden={layer: cap1["hidden"][layer]},
                        )
                        hs_err[str(layer)] = _max_abs(act_s, cap_h["action"])

                    row = {
                        "episode_id": episode_id,
                        "task_name": str(episode["task_name"]),
                        "replan_index": int(stored["replan_index"]),
                        "sanity_a_repeat_max_abs": repeat_err,
                        "sanity_a_hook_vs_official": official_err,
                        "sanity_b_all_s_vs_clean_forward": all_s_err,
                        "sanity_b_all_s_from_adv_image": all_s_from_adv_err,
                        "sanity_c_h_vs_s": hs_err,
                        "pass_a": repeat_err <= args.atol_repeat and official_err <= args.atol_repeat,
                        "pass_b_identity": all_s_err <= args.atol_restore,
                        "pass_b_restore": all_s_from_adv_err <= args.atol_restore,
                        "pass_c": all(v <= args.atol_hs for v in hs_err.values()),
                        "pooled_dim": {str(k): int(v.shape[-1]) for k, v in cap1["pooled"].items()},
                    }
                    rows.append(row)
                    print(json.dumps(row, sort_keys=True), flush=True)
                    np.savez_compressed(
                        args.outdir / f"{episode_id}_r{int(stored['replan_index']):03d}_states.npz",
                        **{f"s_clean_{k}": v.detach().float().cpu().numpy() for k, v in cap1["pooled"].items()},
                        **{f"s_adv_{k}": v.detach().float().cpu().numpy() for k, v in cap_adv["pooled"].items()},
                    )
                executed = np.asarray(recorded[:EXECUTE_ACTIONS], dtype=np.float32)
                _, done, _ = _safe_step(env, executed)
                if done:
                    break
        finally:
            close = getattr(env, "close", None)
            if callable(close):
                close()

    passed = bool(rows) and all(
        r["pass_a"] and r["pass_b_identity"] and r["pass_b_restore"] and r["pass_c"] for r in rows
    )
    summary = {
        "kind": "lightwam_stage0_hook_sanity",
        "schema_version": SCHEMA_VERSION,
        "levels": list(LEVELS),
        "n_queries": len(rows),
        "passed": passed,
        "repair_location": "pooled_adapted_s_8_16_24",
        "rows": rows,
        "thresholds": {
            "repeat": args.atol_repeat,
            "restore": args.atol_restore,
            "h_vs_s": args.atol_hs,
        },
    }
    write_json(args.outdir / "summary.json", summary)
    if not passed:
        raise SystemExit("Stage 0 failed; do not continue Light-WAM method experiments.")
    print(f"STAGE0_PASS n={len(rows)} wrote {args.outdir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
