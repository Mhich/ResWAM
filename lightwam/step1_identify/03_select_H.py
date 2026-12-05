#!/usr/bin/env python3
"""Stage 3: closed-loop subset calibration on 9 held-in method episodes.

Select S* by task success, not mean D_a. Candidates come from Stage 2.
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
from typing import Any, Dict, List, Sequence

import numpy as np
import torch


from lightwam.common.io import as_bool, project_action_chunk, write_json
from lightwam.hook.paired_attack import _infer_kwargs
from lightwam.common.metrics import execution_action
from lightwam.hook.pooled_states import capture_forward
from lightwam.step2_rca.remove import attack_image, restore_subset
from lightwam.common.replay import runner_args
from lightwam.hook.collect import (
    _bind_ckpt,
    _load_env,
    _raw_obs,
    _reset_for_episode,
    _safe_step,
    _seed,
)
from lightwam.short.config import EXECUTE_ACTIONS, HORIZON, INFER_SEED_BASE, LEVELS, RUN_ROOT, SCHEMA_VERSION, WARMUP_STEPS


def _subset_key(subset: Sequence[int]) -> str:
    return "+".join(str(int(x)) for x in subset) if subset else "empty"


def _rollout(
    episode: Dict[str, Any],
    *,
    mode: str,
    subset: Sequence[int],
    device: str,
    outdir: Path,
) -> Dict[str, Any]:
    args = runner_args(device=device, outdir=outdir)
    env = _load_env(Path(args.hook_root), max_steps=args.max_steps)
    task = dict(episode["task"])
    _bind_ckpt(args, task)
    _reset_for_episode(env, task, int(episode["initial_state_index"]), WARMUP_STEPS)
    success = False
    last_info: Dict[str, Any] = {"success": False}
    n_replans = 0
    try:
        done = False
        for replan_index in range(100):
            if done:
                break
            obs = _raw_obs(env)
            infer_seed = _seed(INFER_SEED_BASE, int(episode["initial_state_index"]), replan_index)
            from lightwam.hook.paired_attack import _load_dependencies

            helpers, _ = _load_dependencies()
            model, processor, image, proprio, proprio_norm = helpers._obs_to_model_input(
                dict(obs), device=device, ckpt=args.ckpt
            )
            model.eval()
            infer = _infer_kwargs(
                model,
                str(task["instruction"]),
                image,
                proprio_norm,
                horizon=HORIZON,
                device=device,
            )
            if mode == "clean":
                cap = capture_forward(model, infer)
                raw = cap["action"]
            else:
                attacked = attack_image(
                    obs,
                    str(task["instruction"]),
                    device=device,
                    ckpt=str(args.ckpt),
                    seed=infer_seed,
                )
                infer_adv = dict(infer)
                infer_adv["input_image"] = torch.as_tensor(
                    attacked["input_adv_normalized"], device=model.device, dtype=model.torch_dtype
                )
                if mode == "attack":
                    cap_adv = capture_forward(model, infer_adv)
                    raw = cap_adv["action"]
                elif mode == "oracle":
                    cap_clean = capture_forward(model, infer)
                    cap_adv = capture_forward(model, infer_adv)
                    raw = restore_subset(
                        model.state_fusion_action_expert,
                        cap_adv["pooled"],
                        cap_clean["pooled"],
                        subset,
                    )
                else:
                    raise ValueError(mode)
            env_act = project_action_chunk(execution_action(raw, processor)[:EXECUTE_ACTIONS])
            _, done, last_info = _safe_step(env, np.asarray(env_act, dtype=np.float32))
            success = success or as_bool(last_info.get("success", False))
            n_replans += 1
        return {
            "episode_id": episode["episode_id"],
            "task_name": episode["task_name"],
            "mode": mode,
            "subset": list(subset),
            "success": bool(success),
            "n_replans": n_replans,
            "last_info": last_info,
        }
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes-dir", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, default=RUN_ROOT / "stage2_restore" / "summary.json")
    parser.add_argument("--outdir", type=Path, default=RUN_ROOT / "stage3_closed_loop")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    stage2 = json.loads(args.candidates.read_text())
    candidates = [tuple(x) for x in stage2["closed_loop_candidates"]]
    episodes = []
    for path in sorted(Path(args.episodes_dir).glob("*.json")):
        ep = json.loads(path.read_text())
        if ep.get("success") and ep.get("cohort") == "method_calibration":
            episodes.append(ep)
    if len(episodes) != 9:
        raise RuntimeError(f"expected 9 calibration successes, got {len(episodes)}")

    results_path = args.outdir / "results.jsonl"
    done = set()
    rows: List[Dict[str, Any]] = []
    if results_path.exists():
        if not args.resume:
            raise FileExistsError(results_path)
        for line in results_path.read_text().splitlines():
            row = json.loads(line)
            rows.append(row)
            done.add((row["episode_id"], row["mode"], _subset_key(row["subset"])))

    modes = [("clean", ()), ("attack", ())] + [("oracle", cand) for cand in candidates]
    with results_path.open("a") as handle:
        for episode in episodes:
            for mode, subset in modes:
                key = (episode["episode_id"], mode, _subset_key(subset))
                if key in done:
                    continue
                row = _rollout(episode, mode=mode, subset=subset, device=args.device, outdir=args.outdir)
                rows.append(row)
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                print(json.dumps(row), flush=True)

    by_cond: Dict[str, List[bool]] = {}
    for row in rows:
        label = row["mode"] if row["mode"] != "oracle" else f"oracle[{_subset_key(row['subset'])}]"
        by_cond.setdefault(label, []).append(bool(row["success"]))
    table = {k: {"successes": int(sum(v)), "n": len(v), "sr": float(np.mean(v))} for k, v in by_cond.items()}
    oracle_sr = {
        _subset_key(cand): table.get(f"oracle[{_subset_key(cand)}]", {}).get("sr", 0.0) for cand in candidates
    }
    # freeze the smallest subset that hits 9/9 if any, else the max SR, preferring more layers only when needed
    frozen = list(LEVELS)
    perfect = [cand for cand in candidates if abs(oracle_sr[_subset_key(cand)] - 1.0) < 1e-12]
    if perfect:
        frozen = list(min(perfect, key=len))
    else:
        frozen = list(max(candidates, key=lambda cand: (oracle_sr[_subset_key(cand)], len(cand))))
    summary = {
        "kind": "lightwam_stage3_closed_loop",
        "schema_version": SCHEMA_VERSION,
        "n_episodes": len(episodes),
        "table": table,
        "S_star": frozen,
        "note": "S* is frozen by closed-loop task success on calibration; offline D_a is not used.",
    }
    write_json(args.outdir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"STAGE3_DONE S*={frozen}", flush=True)


if __name__ == "__main__":
    main()
