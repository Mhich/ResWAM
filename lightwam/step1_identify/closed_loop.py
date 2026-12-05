"""Closed-loop rollouts for subset restore, rank oracles, and held-out evaluation."""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from lightwam.common.io import as_bool, project_action_chunk
from lightwam.common.metrics import execution_action
from lightwam.hook.pooled_states import capture_forward
from lightwam.step2_rca.remove import (
    apply_learned,
    apply_rank_oracle,
    attack_image,
    attack_image_adaptive,
    attack_image_random,
    infer_pack,
    model_from_obs,
    restore_subset,
)
from lightwam.common.replay import runner_args
from lightwam.hook.collect import _bind_ckpt, _load_env, _raw_obs, _reset_for_episode, _safe_step, _seed
from lightwam.short.config import (
    EXECUTE_ACTIONS,
    INFER_SEED_BASE,
    LARGE_EPSILON_PIXEL,
    MAX_REPLANS,
    STRONGER_PGD_STEPS,
    WARMUP_STEPS,
)


def subset_key(subset: Sequence[int]) -> str:
    return "+".join(str(int(x)) for x in subset) if subset else "empty"


def condition_label(mode: str, *, subset: Sequence[int] = (), rank: int | None = None) -> str:
    if mode == "oracle":
        return f"oracle[{subset_key(subset)}]"
    if mode == "rank":
        return f"rank[{int(rank)}]"
    return str(mode)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not Path(path).exists():
        return []
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def result_key(row: Dict[str, Any]) -> tuple:
    return (
        str(row["episode_id"]),
        str(row["mode"]),
        subset_key(row.get("subset") or []),
        int(row["rank"]) if row.get("rank") is not None else None,
    )


def load_success_episodes(episodes_dir: Path, *, cohort: str, require_n: int | None = None) -> List[Dict[str, Any]]:
    episodes = []
    for path in sorted(Path(episodes_dir).glob("*.json")):
        ep = json.loads(path.read_text())
        if ep.get("success") and ep.get("cohort") == cohort:
            episodes.append(ep)
    if require_n is not None and len(episodes) != int(require_n):
        raise RuntimeError(f"expected {require_n} {cohort} successes in {episodes_dir}, got {len(episodes)}")
    if not episodes:
        raise RuntimeError(f"no successful {cohort} episodes in {episodes_dir}")
    return episodes


def summarize_conditions(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_cond: Dict[str, List[bool]] = {}
    by_family: Dict[str, Dict[str, List[bool]]] = {}
    for row in rows:
        label = condition_label(row["mode"], subset=row.get("subset") or [], rank=row.get("rank"))
        by_cond.setdefault(label, []).append(bool(row["success"]))
        family = str(row["task_name"]).split(":")[0]
        by_family.setdefault(label, {}).setdefault(family, []).append(bool(row["success"]))
    table = {}
    for label, flags in by_cond.items():
        family_sr = {
            family: {"successes": int(sum(vals)), "n": len(vals), "sr": float(np.mean(vals))}
            for family, vals in by_family.get(label, {}).items()
        }
        table[label] = {
            "successes": int(sum(flags)),
            "n": len(flags),
            "sr": float(np.mean(flags)),
            "by_family": family_sr,
        }
    return table


def recovery(table: Dict[str, Dict[str, Any]], *, defense: str) -> float | None:
    if not {"clean", "attack", defense} <= set(table):
        return None
    num = table[defense]["sr"] - table["attack"]["sr"]
    den = table["clean"]["sr"] - table["attack"]["sr"]
    if abs(den) < 1e-12:
        return None
    return float(num / den)


def append_result(path: Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()


def rollout(
    episode: Dict[str, Any],
    *,
    mode: str,
    device: str,
    outdir: Path,
    subset: Sequence[int] = (),
    rank: int | None = None,
    vt=None,
    s_star: Sequence[int] = (),
    module=None,
    basis: torch.Tensor | None = None,
) -> Dict[str, Any]:
    args = runner_args(device=device, outdir=outdir)
    env = _load_env(Path(args.hook_root), max_steps=args.max_steps)
    task = dict(episode["task"])
    _bind_ckpt(args, task)
    _reset_for_episode(env, task, int(episode["initial_state_index"]), WARMUP_STEPS)
    success = False
    last_info: Dict[str, Any] = {"success": False}
    n_replans = 0
    levels = tuple(int(x) for x in (s_star or subset))
    try:
        done = False
        for replan_index in range(MAX_REPLANS):
            if done:
                break
            obs = _raw_obs(env)
            infer_seed = _seed(INFER_SEED_BASE, int(episode["initial_state_index"]), replan_index)
            helpers, model, processor, image, proprio_norm = model_from_obs(
                obs, device=device, ckpt=str(args.ckpt)
            )
            del helpers
            infer = infer_pack(model, str(task["instruction"]), image, proprio_norm, device=device)
            raw = _raw_for_mode(
                mode,
                obs=obs,
                instruction=str(task["instruction"]),
                model=model,
                infer=infer,
                ckpt=str(args.ckpt),
                seed=infer_seed,
                subset=subset,
                rank=rank,
                vt=vt,
                levels=levels,
                module=module,
                basis=basis,
                device=device,
            )
            env_act = project_action_chunk(execution_action(raw, processor)[:EXECUTE_ACTIONS])
            _, done, last_info = _safe_step(env, np.asarray(env_act, dtype=np.float32))
            success = success or as_bool(last_info.get("success", False))
            n_replans += 1
        return {
            "episode_id": episode["episode_id"],
            "task_name": episode["task_name"],
            "mode": mode,
            "subset": list(subset),
            "rank": None if rank is None else int(rank),
            "success": bool(success),
            "n_replans": n_replans,
            "last_info": last_info,
        }
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()


def _raw_for_mode(
    mode: str,
    *,
    obs,
    instruction: str,
    model,
    infer,
    ckpt: str,
    seed: int,
    subset: Sequence[int],
    rank: int | None,
    vt,
    levels: Sequence[int],
    module,
    basis,
    device: str,
):
    if mode == "clean":
        return capture_forward(model, infer)["action"]

    if mode == "adaptive":
        attacked = attack_image_adaptive(
            obs,
            instruction,
            device=device,
            ckpt=ckpt,
            seed=seed,
            module=module,
            basis=basis,
            levels=levels,
        )
    elif mode == "stronger":
        attacked = attack_image(
            obs,
            instruction,
            device=device,
            ckpt=ckpt,
            seed=seed,
            steps=STRONGER_PGD_STEPS,
        )
    elif mode == "random":
        attacked = attack_image_random(obs, instruction, device=device, ckpt=ckpt, seed=seed)
    elif mode == "large_eps":
        attacked = attack_image(
            obs,
            instruction,
            device=device,
            ckpt=ckpt,
            seed=seed,
            epsilon_pixel=LARGE_EPSILON_PIXEL,
        )
    else:
        attacked = attack_image(obs, instruction, device=device, ckpt=ckpt, seed=seed)

    infer_adv = dict(infer)
    infer_adv["input_image"] = torch.as_tensor(
        attacked["input_adv_normalized"], device=model.device, dtype=model.torch_dtype
    )
    if mode == "attack":
        return capture_forward(model, infer_adv)["action"]
    if mode == "oracle":
        cap_clean = capture_forward(model, infer)
        cap_adv = capture_forward(model, infer_adv)
        return restore_subset(
            model.state_fusion_action_expert,
            cap_adv["pooled"],
            cap_clean["pooled"],
            subset,
        )
    if mode == "rank":
        cap_clean = capture_forward(model, infer)
        cap_adv = capture_forward(model, infer_adv)
        return apply_rank_oracle(
            model.state_fusion_action_expert,
            cap_adv["pooled"],
            cap_clean["pooled"],
            levels=levels,
            vt=vt,
            rank=int(rank),
        )
    if mode in {"learned", "adaptive", "stronger", "random", "large_eps"}:
        cap_adv = capture_forward(model, infer_adv)
        return apply_learned(
            model.state_fusion_action_expert,
            cap_adv["pooled"],
            levels=levels,
            module=module,
            basis=basis,
        )
    raise ValueError(mode)


def run_specs(
    episodes: Sequence[Dict[str, Any]],
    specs: Sequence[Dict[str, Any]],
    *,
    outdir: Path,
    device: str,
    resume: bool,
    repair: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    results_path = outdir / "results.jsonl"
    rows = load_jsonl(results_path)
    done = {result_key(row) for row in rows}
    if results_path.exists() and not resume and rows:
        raise FileExistsError(results_path)
    shared = dict(repair or {})
    for episode in episodes:
        for spec in specs:
            probe = {
                "episode_id": episode["episode_id"],
                "mode": spec["mode"],
                "subset": list(spec.get("subset") or []),
                "rank": spec.get("rank"),
            }
            key = result_key(probe)
            if key in done:
                continue
            kwargs = dict(shared)
            kwargs.update(spec)
            row = rollout(episode, device=device, outdir=outdir, **kwargs)
            rows.append(row)
            done.add(result_key(row))
            append_result(results_path, row)
            print(json.dumps(row), flush=True)
    return rows
