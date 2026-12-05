#!/usr/bin/env python3
"""Stage 1: 18 reference episodes × 4 replan points → 72 PGD pairs.

Caches s_ℓ^c, s_ℓ^adv, ∇_{s_ℓ^adv} L_atk, and actions. Does not store H_ℓ.
Discovery episodes are never read.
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
from typing import Any, Dict, List

import numpy as np
import torch


from lightwam.common.io import project_action_chunk, write_json
from lightwam.hook.paired_attack import _infer_kwargs, _load_dependencies, pgd_action_discrepancy
from lightwam.common.metrics import action_distance, contribution, execution_action, load_action_scale, pooled_attack_gradients
from lightwam.hook.pooled_states import capture_forward
from lightwam.common.replay import load_reference_episode, reference_episode_ids, replay_episode, runner_args
from lightwam.hook.collect import _assert_replay_parity
from lightwam.short.config import (
    EPSILON_PIXEL,
    GRIPPER_INDEX,
    HORIZON,
    LEVELS,
    PGD_RANDOM_START,
    PGD_STEPS,
    PROBE_PERCENTILES,
    RUN_ROOT,
    SCHEMA_VERSION,
    STEP_SIZE_PIXEL,
    WORLD_INTERFACE_KEY,
)


def _numpy_pooled(pooled: Dict[int, torch.Tensor]) -> Dict[str, np.ndarray]:
    return {str(layer): pooled[layer].detach().to(dtype=torch.float32).cpu().numpy() for layer in LEVELS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--outdir", type=Path, default=RUN_ROOT / "stage1_pairs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--episodes", nargs="*")
    parser.add_argument(
        "--percentiles",
        type=float,
        nargs="+",
        default=list(PROBE_PERCENTILES),
        help="Replan percentiles. Stage 4 uses EXTRA_PERCENTILES against the same outdir with --resume.",
    )
    args = parser.parse_args()
    percentiles = tuple(float(x) for x in args.percentiles)
    args.outdir.mkdir(parents=True, exist_ok=True)
    index_path = args.outdir / "index.json"
    rows: List[Dict[str, Any]] = []
    done_keys = set()
    if index_path.exists():
        if not args.resume:
            raise FileExistsError(f"refusing to overwrite {index_path}; pass --resume")
        existing = json.loads(index_path.read_text())
        rows = list(existing.get("rows", []))
        done_keys = {(r["episode_id"], int(r["replan_index"])) for r in rows}
    elif any(args.outdir.iterdir()) and not args.resume:
        raise FileExistsError(f"refusing to overwrite {args.outdir}")

    bank = load_action_scale()
    episode_ids = args.episodes or reference_episode_ids()
    runner = runner_args(device=args.device, outdir=args.outdir)

    for episode_id in episode_ids:
        episode = load_reference_episode(episode_id)

        def on_step(stored_position, stored, obs, is_probe):
            if not is_probe:
                return
            key = (episode_id, int(stored["replan_index"]))
            if key in done_keys:
                return
            helpers, _ = _load_dependencies()
            model, processor, image, proprio, proprio_norm = helpers._obs_to_model_input(
                dict(obs), device=args.device, ckpt=runner.ckpt
            )
            model.eval()
            infer = _infer_kwargs(
                model,
                str(episode["task"]["instruction"]),
                image,
                proprio_norm,
                horizon=HORIZON,
                device=args.device,
            )
            cap_clean = capture_forward(model, infer)
            action_clean_env = execution_action(cap_clean["action"], processor)
            recorded = np.asarray(stored["action_exec_chunk"], dtype=np.float64)
            _assert_replay_parity(
                project_action_chunk(action_clean_env[: len(recorded)]),
                recorded,
                1e-5,
                f"{episode_id}/replan={int(stored['replan_index'])}",
            )
            attacked = pgd_action_discrepancy(
                obs,
                str(episode["task"]["instruction"]),
                horizon=HORIZON,
                seed=int(stored["infer_seed"]),
                world_key=WORLD_INTERFACE_KEY,
                epsilon_pixel=EPSILON_PIXEL,
                step_size_pixel=STEP_SIZE_PIXEL,
                steps=PGD_STEPS,
                random_start=PGD_RANDOM_START,
                gripper_index=GRIPPER_INDEX,
                device=args.device,
                ckpt=runner.ckpt,
            )
            infer_adv = dict(infer)
            infer_adv["input_image"] = torch.as_tensor(
                attacked["input_adv_normalized"], device=model.device, dtype=model.torch_dtype
            )
            cap_adv = capture_forward(model, infer_adv)
            grads = pooled_attack_gradients(
                model.state_fusion_action_expert,
                cap_adv["pooled"],
                cap_clean["action"],
                action_horizon=HORIZON,
            )
            s_clean = _numpy_pooled(cap_clean["pooled"])
            s_adv = _numpy_pooled(cap_adv["pooled"])
            scores = {
                str(layer): contribution(grads[layer], s_adv[str(layer)], s_clean[str(layer)])
                for layer in LEVELS
            }
            action_adv_env = execution_action(cap_adv["action"], processor)
            da_adv = action_distance(action_adv_env, action_clean_env, bank)
            stem = f"{episode_id}_r{int(stored['replan_index']):03d}"
            payload = {
                **{f"s_clean_{k}": v for k, v in s_clean.items()},
                **{f"s_adv_{k}": v for k, v in s_adv.items()},
                **{f"g_{k}": grads[int(k)] for k in s_clean},
                "action_clean_raw": cap_clean["action"].detach().float().cpu().numpy(),
                "action_adv_raw": cap_adv["action"].detach().float().cpu().numpy(),
                "action_clean_env": action_clean_env,
                "action_adv_env": action_adv_env,
            }
            np.savez_compressed(args.outdir / f"{stem}.npz", **payload)
            row = {
                "episode_id": episode_id,
                "task_name": str(episode["task_name"]),
                "task_family": str(episode["task_name"]).split(":")[0],
                "replan_index": int(stored["replan_index"]),
                "stored_position": int(stored_position),
                "infer_seed": int(stored["infer_seed"]),
                "attack_seed": int(stored["infer_seed"]),
                "path": f"{stem}.npz",
                "da_adv": da_adv,
                "c": scores,
                "pooled_dim": {k: int(np.asarray(v).shape[-1]) for k, v in s_clean.items()},
            }
            rows.append(row)
            done_keys.add(key)
            write_json(
                index_path,
                {
                    "kind": "lightwam_stage1_pairs",
                    "schema_version": SCHEMA_VERSION,
                    "levels": list(LEVELS),
                    "percentiles": list(percentiles),
                    "n_queries": len(rows),
                    "rows": rows,
                },
            )
            print(json.dumps({k: row[k] for k in ("episode_id", "replan_index", "da_adv", "c")}, sort_keys=True), flush=True)

        replay_episode(episode, runner, on_step=on_step, percentiles=percentiles)

    episode_c: Dict[str, Dict[str, list]] = {}
    for row in rows:
        bucket = episode_c.setdefault(row["episode_id"], {str(layer): [] for layer in LEVELS})
        for layer in LEVELS:
            bucket[str(layer)].append(float(row["c"][str(layer)]))
    episode_means = {
        eid: {layer: float(np.mean(vals)) for layer, vals in bucket.items()}
        for eid, bucket in episode_c.items()
    }
    level_episode_dist = {
        str(layer): {
            "mean": float(np.mean([episode_means[eid][str(layer)] for eid in episode_means])),
            "median": float(np.median([episode_means[eid][str(layer)] for eid in episode_means])),
            "std": float(np.std([episode_means[eid][str(layer)] for eid in episode_means])),
        }
        for layer in LEVELS
    }
    write_json(
        index_path,
        {
            "kind": "lightwam_stage1_pairs",
            "schema_version": SCHEMA_VERSION,
            "levels": list(LEVELS),
            "percentiles": list(percentiles),
            "n_queries": len(rows),
            "n_episodes": len(episode_means),
            "episode_mean_c": episode_means,
            "level_episode_c": level_episode_dist,
            "rows": rows,
        },
    )
    print(json.dumps({"level_episode_c": level_episode_dist, "n_queries": len(rows)}, indent=2), flush=True)
    print(f"STAGE1_DONE n={len(rows)} wrote {index_path}", flush=True)


if __name__ == "__main__":
    main()
