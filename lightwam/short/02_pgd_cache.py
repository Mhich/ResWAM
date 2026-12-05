#!/usr/bin/env python3
"""Build held-out PGD (action_mse) cache shared by L2, L3, L4-PGD.

One file per (episode, replan) query under eval_openloop/pgd_action_mse/cache/.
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
import time
from pathlib import Path

import numpy as np
import torch

from lightwam.common.attacks import attack_normalized_image  # noqa: E402
from lightwam.common.episodes import (  # noqa: E402
    attack_seed,
    load_heldout_episode,
    openloop_episode_ids,
    replay_heldout,
    runner_args,
    task_family,
)
from lightwam.step2_rca.project import to_numpy_pooled  # noqa: E402
from lightwam.short.config import (  # noqa: E402
    CAUSAL_ROOT,
    EPSILON_PIXEL,
    HORIZON,
    LEVELS,
    PROBE_PERCENTILES,
    SCHEMA_VERSION,
)
from lightwam.hook.paired_attack import _infer_kwargs, _load_dependencies  # noqa: E402
from lightwam.common.metrics import action_distance, execution_action, load_action_scale  # noqa: E402
from lightwam.common.io import write_json  # noqa: E402
from lightwam.hook.pooled_states import capture_forward  # noqa: E402
from lightwam.hook.collect import _bind_ckpt  # noqa: E402


OUTDIR = CAUSAL_ROOT / "eval_openloop" / "pgd_action_mse"
CACHE = OUTDIR / "cache"


def sanity_attack(atk: dict, bank, a_clean, *, gate_da: float = 0.05) -> dict:
    linf = float(atk["attack_linf_pixel"])
    grads = atk["pgd_gradient_abs_mean"]
    d_adv = action_distance(atk["action_env"], a_clean, bank)
    checks = {
        "linf_ok": linf <= EPSILON_PIXEL + 1e-6,
        "grad_nonzero": any(float(g) > 0 for g in grads) and all(np.isfinite(grads)),
        "objective_increased": float(atk["objective_final"]) > 1e-8,
        "d_adv_above_noise": d_adv > gate_da,
        "linf": linf,
        "d_adv": d_adv,
        "objective_final": float(atk["objective_final"]),
    }
    checks["pass"] = all(checks[k] for k in ("linf_ok", "grad_nonzero", "objective_increased", "d_adv_above_noise"))
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--sanity-queries", type=int, default=2)
    args = parser.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    index_path = OUTDIR / "index.json"
    rows = []
    done = set()
    if index_path.exists() and args.resume:
        existing = json.loads(index_path.read_text())
        rows = list(existing.get("rows", []))
        done = {(r["episode_id"], int(r["replan_index"])) for r in rows}

    bank = load_action_scale()
    helpers, _ = _load_dependencies()
    episode_ids = openloop_episode_ids()
    if args.max_episodes > 0:
        episode_ids = episode_ids[: args.max_episodes]

    t0 = time.time()
    sanity_left = int(args.sanity_queries)

    for episode_id in episode_ids:
        episode = load_heldout_episode(episode_id)
        print(f"==== cache episode {episode_id} ====", flush=True)

        def on_step(stored_position, stored, obs, is_probe, *, _eid=episode_id, _ep=episode):
            nonlocal sanity_left, rows
            if not is_probe:
                return
            key = (_eid, int(stored["replan_index"]))
            if key in done:
                return
            args_ns = runner_args(device="cuda", outdir=OUTDIR)
            _bind_ckpt(args_ns, dict(_ep["task"]))
            model, processor, image, proprio, proprio_norm = helpers._obs_to_model_input(
                dict(obs), device="cuda", ckpt=args_ns.ckpt
            )
            model.eval()
            instruction = str(_ep["task"]["instruction"])
            infer = _infer_kwargs(
                model, instruction, image, proprio_norm, horizon=HORIZON, device="cuda"
            )
            with torch.no_grad():
                cap_c = capture_forward(model, infer)
            a_clean = execution_action(cap_c["action"], processor)
            seed = attack_seed(_eid, int(stored["replan_index"]))
            atk = attack_normalized_image(
                obs,
                instruction,
                optimizer="pgd",
                objective="action_mse",
                seed=seed,
                device="cuda",
                ckpt=args_ns.ckpt,
            )
            if sanity_left > 0:
                checks = sanity_attack(atk, bank, a_clean)
                print(f"  sanity {key}: {checks}", flush=True)
                if not checks["pass"]:
                    raise RuntimeError(f"PGD sanity failed: {checks}")
                sanity_left -= 1

            adv_img = torch.as_tensor(atk["input_adv_normalized"], device=image.device, dtype=image.dtype)
            if adv_img.ndim == 3:
                adv_img = adv_img.unsqueeze(0)
            infer_a = dict(infer)
            infer_a["input_image"] = adv_img
            with torch.no_grad():
                cap_a = capture_forward(model, infer_a)
            a_adv = execution_action(cap_a["action"], processor)
            d_adv = action_distance(a_adv, a_clean, bank)

            fname = f"{_eid}_r{int(stored['replan_index']):03d}.npz"
            path = CACHE / fname
            payload = {
                "episode_id": _eid,
                "task_name": _ep["task_name"],
                "task_family": task_family(_ep["task_name"]),
                "replan_index": int(stored["replan_index"]),
                "stored_position": int(stored_position),
                "attack_seed": int(seed),
                "optimizer": "pgd",
                "objective": "action_mse",
                "D_adv": float(d_adv),
                "attack_linf_pixel": float(atk["attack_linf_pixel"]),
                "action_clean_env": a_clean,
                "action_adv_env": a_adv,
                "input_clean_normalized": atk["input_clean_normalized"],
                "input_adv_normalized": atk["input_adv_normalized"],
            }
            for layer in LEVELS:
                payload[f"s_clean_{layer}"] = to_numpy_pooled(cap_c["pooled"])[layer]
                payload[f"s_adv_{layer}"] = to_numpy_pooled(cap_a["pooled"])[layer]
            # gripper diagnostics
            payload["gripper_clean"] = a_clean[:, -1]
            payload["gripper_attack"] = a_adv[:, -1]
            np.savez_compressed(path, **payload)
            row = {
                "episode_id": _eid,
                "task_name": _ep["task_name"],
                "task_family": task_family(_ep["task_name"]),
                "replan_index": int(stored["replan_index"]),
                "stored_position": int(stored_position),
                "path": str(path.relative_to(OUTDIR)),
                "D_adv": float(d_adv),
                "attack_linf_pixel": float(atk["attack_linf_pixel"]),
                "attack_seed": int(seed),
            }
            rows.append(row)
            done.add(key)
            write_json(
                index_path,
                {
                    "kind": "lightwam_pgd_action_mse_cache",
                    "schema_version": SCHEMA_VERSION,
                    "n_queries": len(rows),
                    "n_episodes": len({r["episode_id"] for r in rows}),
                    "percentiles": list(PROBE_PERCENTILES),
                    "rows": rows,
                    "elapsed_sec": time.time() - t0,
                },
            )
            print(f"  cached {key} D_adv={d_adv:.4f} linf={atk['attack_linf_pixel']:.5f}", flush=True)

        replay_heldout(episode, runner_args(device="cuda", outdir=OUTDIR), on_step=on_step)

    write_json(
        index_path,
        {
            "kind": "lightwam_pgd_action_mse_cache",
            "schema_version": SCHEMA_VERSION,
            "n_queries": len(rows),
            "n_episodes": len({r["episode_id"] for r in rows}),
            "percentiles": list(PROBE_PERCENTILES),
            "rows": rows,
            "elapsed_sec": time.time() - t0,
        },
    )
    print(f"done n_queries={len(rows)} -> {index_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
