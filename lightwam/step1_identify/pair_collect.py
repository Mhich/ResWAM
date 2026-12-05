"""Shared PGD pair collection on sealed Light-WAM reference episodes."""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
import torch

from lightwam.hook.paired_attack import _infer_kwargs, _load_dependencies, pgd_action_discrepancy
from lightwam.common.metrics import action_distance, contribution, execution_action, load_action_scale, pooled_attack_gradients
from lightwam.common.io import project_action_chunk, write_json
from lightwam.hook.pooled_states import capture_forward
from lightwam.common.replay import load_reference_episode, reference_episode_ids, replay_episode, runner_args
from lightwam.hook.collect import _assert_replay_parity
from lightwam.short.config import (
    EPSILON_PIXEL,
    EXTRA_PERCENTILES,
    GRIPPER_INDEX,
    HORIZON,
    LEVELS,
    PGD_RANDOM_START,
    PGD_STEPS,
    PROBE_PERCENTILES,
    RESIDUAL_PAIRS,
    SCHEMA_VERSION,
    STEP_SIZE_PIXEL,
    WORLD_INTERFACE_KEY,
)


Key = Tuple[str, int]


def numpy_pooled(pooled: Dict[int, torch.Tensor]) -> Dict[str, np.ndarray]:
    return {str(layer): pooled[layer].detach().to(dtype=torch.float32).cpu().numpy() for layer in LEVELS}


def _key(episode_id: str, replan_index: int) -> Key:
    return (str(episode_id), int(replan_index))


def load_index(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def resolve_pair_path(index_path: Path, row: Dict[str, Any]) -> Path:
    return (Path(index_path).parent / row["path"]).resolve()


def index_keys(index: Dict[str, Any]) -> Set[Key]:
    return {_key(row["episode_id"], row["replan_index"]) for row in index.get("rows", [])}


def collect_pairs(
    *,
    percentiles: Sequence[float],
    outdir: Path,
    device: str,
    resume: bool,
    kind: str,
    episodes: Sequence[str] | None = None,
    skip_keys: Iterable[Key] = (),
) -> Dict[str, Any]:
    overlap = set(percentiles) & set(PROBE_PERCENTILES)
    if kind != "lightwam_stage1_pairs" and overlap:
        raise RuntimeError(f"extra percentiles collide with Stage 1: {sorted(overlap)}")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    index_path = outdir / "index.json"
    rows: List[Dict[str, Any]] = []
    done_keys: Set[Key] = set(skip_keys)
    collected_keys: Set[Key] = set()
    if index_path.exists():
        if not resume:
            raise FileExistsError(f"refusing to overwrite {index_path}; pass --resume")
        existing = json.loads(index_path.read_text())
        rows = list(existing.get("rows", []))
        collected_keys = index_keys(existing)
        done_keys |= collected_keys
    elif any(outdir.iterdir()) and not resume:
        raise FileExistsError(f"refusing to overwrite {outdir}")

    bank = load_action_scale()
    episode_ids = list(episodes) if episodes else reference_episode_ids()
    runner = runner_args(device=device, outdir=outdir)
    skipped_overlap = 0

    for episode_id in episode_ids:
        episode = load_reference_episode(episode_id)

        def on_step(stored_position, stored, obs, is_probe, *, _eid=episode_id):
            nonlocal skipped_overlap
            if not is_probe:
                return
            key = _key(_eid, int(stored["replan_index"]))
            if key in collected_keys:
                return
            if key in done_keys:
                skipped_overlap += 1
                return
            helpers, _ = _load_dependencies()
            model, processor, image, proprio, proprio_norm = helpers._obs_to_model_input(
                dict(obs), device=device, ckpt=runner.ckpt
            )
            model.eval()
            infer = _infer_kwargs(
                model,
                str(episode["task"]["instruction"]),
                image,
                proprio_norm,
                horizon=HORIZON,
                device=device,
            )
            cap_clean = capture_forward(model, infer)
            action_clean_env = execution_action(cap_clean["action"], processor)
            recorded = np.asarray(stored["action_exec_chunk"], dtype=np.float64)
            _assert_replay_parity(
                project_action_chunk(action_clean_env[: len(recorded)]),
                recorded,
                1e-5,
                f"{_eid}/replan={int(stored['replan_index'])}",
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
                device=device,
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
            s_clean = numpy_pooled(cap_clean["pooled"])
            s_adv = numpy_pooled(cap_adv["pooled"])
            scores = {
                str(layer): contribution(grads[layer], s_adv[str(layer)], s_clean[str(layer)])
                for layer in LEVELS
            }
            action_adv_env = execution_action(cap_adv["action"], processor)
            da_adv = action_distance(action_adv_env, action_clean_env, bank)
            stem = f"{_eid}_r{int(stored['replan_index']):03d}"
            payload = {
                **{f"s_clean_{k}": v for k, v in s_clean.items()},
                **{f"s_adv_{k}": v for k, v in s_adv.items()},
                **{f"g_{k}": grads[int(k)] for k in s_clean},
                "action_clean_raw": cap_clean["action"].detach().float().cpu().numpy(),
                "action_adv_raw": cap_adv["action"].detach().float().cpu().numpy(),
                "action_clean_env": action_clean_env,
                "action_adv_env": action_adv_env,
            }
            np.savez_compressed(outdir / f"{stem}.npz", **payload)
            row = {
                "episode_id": _eid,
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
                "percentiles": list(percentiles),
            }
            rows.append(row)
            collected_keys.add(key)
            done_keys.add(key)
            write_json(
                index_path,
                {
                    "kind": kind,
                    "schema_version": SCHEMA_VERSION,
                    "levels": list(LEVELS),
                    "percentiles": list(percentiles),
                    "n_queries": len(rows),
                    "rows": rows,
                },
            )
            print(json.dumps({k: row[k] for k in ("episode_id", "replan_index", "da_adv")}, sort_keys=True), flush=True)

        replay_episode(episode, runner, on_step=on_step, percentiles=percentiles)

    index = {
        "kind": kind,
        "schema_version": SCHEMA_VERSION,
        "levels": list(LEVELS),
        "percentiles": list(percentiles),
        "n_queries": len(rows),
        "n_episodes": len({row["episode_id"] for row in rows}),
        "n_skipped_overlap": int(skipped_overlap),
        "rows": rows,
    }
    write_json(index_path, index)
    return index


def combine_pair_indices(
    parts: Sequence[tuple[str, Path]],
    *,
    outdir: Path = RESIDUAL_PAIRS,
) -> Dict[str, Any]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    seen: Set[Key] = set()
    for source, index_path in parts:
        index = load_index(index_path)
        for row in index["rows"]:
            key = _key(row["episode_id"], row["replan_index"])
            if key in seen:
                raise RuntimeError(f"duplicate residual pair {key} from {source}")
            seen.add(key)
            resolved = resolve_pair_path(index_path, row)
            rel = Path(os_relpath(resolved, outdir))
            rows.append({**row, "path": rel.as_posix(), "source": source})
    payload = {
        "kind": "lightwam_residual_pairs",
        "schema_version": SCHEMA_VERSION,
        "levels": list(LEVELS),
        "percentiles": list(PROBE_PERCENTILES) + list(EXTRA_PERCENTILES),
        "n_queries": len(rows),
        "n_episodes": len({row["episode_id"] for row in rows}),
        "sources": [source for source, _ in parts],
        "rows": rows,
    }
    write_json(outdir / "index.json", payload)
    return payload


def os_relpath(path: Path, start: Path) -> str:
    import os

    return os.path.relpath(str(path), str(start))
