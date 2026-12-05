#!/usr/bin/env python3
"""L6: fresh privileged U64 closed-loop (clean / attack / rank64).

Matched-state privileged intervention: at each replan, read obs once, compute
clean+attack+U64 repair without env step, then execute only the selected arm.
Attack δ is regenerated online every replan.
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
from lightwam.common.episodes import attack_seed, closedloop_episode_ids, load_heldout_episode, runner_args, task_family  # noqa: E402
from lightwam.step2_rca.project import apply_state_patch, load_u64, repair_u64  # noqa: E402
from lightwam.short.config import (  # noqa: E402
    CAUSAL_ROOT,
    EXECUTE_ACTIONS,
    H_STAR,
    HORIZON,
    INFER_SEED_BASE,
    LEVELS,
    MAX_REPLANS,
    SCHEMA_VERSION,
    WARMUP_STEPS,
)
from lightwam.hook.paired_attack import _infer_kwargs, _load_dependencies  # noqa: E402
from lightwam.common.metrics import execution_action  # noqa: E402
from lightwam.common.io import as_bool, write_json  # noqa: E402
from lightwam.hook.pooled_states import capture_forward  # noqa: E402
from lightwam.hook.collect import (  # noqa: E402
    _bind_ckpt,
    _load_env,
    _raw_obs,
    _reset_for_episode,
    _safe_step,
    _seed,
)


OUTDIR = CAUSAL_ROOT / "eval_closedloop"


def rollout(episode: dict, mode: str, *, device: str = "cuda") -> dict:
    helpers, _ = _load_dependencies()
    args_ns = runner_args(device=device, outdir=OUTDIR)
    _bind_ckpt(args_ns, dict(episode["task"]))
    env = _load_env(Path(args_ns.hook_root), max_steps=args_ns.max_steps)
    _reset_for_episode(env, dict(episode["task"]), int(episode["initial_state_index"]), WARMUP_STEPS)
    vt = load_u64() if mode == "privileged_u64" else None
    instruction = str(episode["task"]["instruction"])
    success = False
    n_replans = 0
    gripper_clean_vs_patch = []
    first_close = None
    first_reopen = None
    prev_grip = None
    try:
        for replan in range(MAX_REPLANS):
            obs = _raw_obs(env)
            model, processor, image, proprio, proprio_norm = helpers._obs_to_model_input(
                dict(obs), device=device, ckpt=args_ns.ckpt
            )
            model.eval()
            infer = _infer_kwargs(model, instruction, image, proprio_norm, horizon=HORIZON, device=device)
            seed = int(INFER_SEED_BASE) + replan
            torch.manual_seed(seed)

            with torch.no_grad():
                cap_c = capture_forward(model, infer)

            if mode == "clean_policy":
                action_env = execution_action(cap_c["action"], processor)
            else:
                # online attack at matched state
                atk = attack_normalized_image(
                    obs,
                    instruction,
                    optimizer="pgd",
                    objective="action_mse",
                    seed=attack_seed(episode["episode_id"], replan),
                    device=device,
                    ckpt=args_ns.ckpt,
                )
                adv_img = torch.as_tensor(atk["input_adv_normalized"], device=image.device, dtype=image.dtype)
                if adv_img.ndim == 3:
                    adv_img = adv_img.unsqueeze(0)
                infer_a = dict(infer)
                infer_a["input_image"] = adv_img
                with torch.no_grad():
                    cap_a = capture_forward(model, infer_a)
                    if mode == "attack":
                        action_env = execution_action(cap_a["action"], processor)
                    elif mode == "privileged_u64":
                        raw = repair_u64(
                            model.state_fusion_action_expert,
                            cap_a["pooled"],
                            cap_c["pooled"],
                            vt,
                            levels=H_STAR,
                        )
                        action_env = execution_action(raw, processor)
                        # gripper diagnostic vs clean
                        g_c = execution_action(cap_c["action"], processor)[:, -1]
                        g_p = action_env[:, -1]
                        gripper_clean_vs_patch.append(float(np.mean((g_c >= 0) != (g_p >= 0))))
                    elif mode == "full_H":
                        # privileged replace H*={s8,s16} (same as Long/RT full_H)
                        raw = apply_state_patch(
                            model.state_fusion_action_expert,
                            cap_a["pooled"],
                            cap_c["pooled"],
                            H_STAR,
                        )
                        action_env = execution_action(raw, processor)
                    elif mode == "full_M":
                        # privileged replace of every candidate level {8,16,24}
                        raw = apply_state_patch(
                            model.state_fusion_action_expert,
                            cap_a["pooled"],
                            cap_c["pooled"],
                            LEVELS,
                        )
                        action_env = execution_action(raw, processor)
                    else:
                        raise ValueError(mode)

            exec_chunk = np.asarray(action_env[:EXECUTE_ACTIONS], dtype=np.float32)
            # gripper timing on executed arm
            for t, g in enumerate(exec_chunk[:, -1]):
                closed = bool(g < 0.0)  # convention may vary; record raw sign flips
                if prev_grip is not None:
                    if prev_grip >= 0 and g < 0 and first_close is None:
                        first_close = n_replans * EXECUTE_ACTIONS + t
                    if prev_grip < 0 and g >= 0 and first_reopen is None:
                        first_reopen = n_replans * EXECUTE_ACTIONS + t
                prev_grip = float(g)

            _, done, info = _safe_step(env, exec_chunk)
            n_replans += 1
            if as_bool(info.get("success", False)):
                success = True
                break
            if done:
                break
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()

    return {
        "episode_id": episode["episode_id"],
        "task_name": episode["task_name"],
        "task_family": task_family(episode["task_name"]),
        "mode": mode,
        "success": bool(success),
        "n_replans": int(n_replans),
        "gripper_disagreement_rate": float(np.mean(gripper_clean_vs_patch)) if gripper_clean_vs_patch else None,
        "first_close_timing": first_close,
        "first_reopen_timing": first_reopen,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--modes", nargs="+", default=["clean_policy", "attack", "privileged_u64"])
    args = parser.parse_args()

    # Gate: offline core should pass
    for req in (
        CAUSAL_ROOT / "protocol" / "l0_repeatability" / "report.json",
        CAUSAL_ROOT / "interventions" / "f2_state_sets" / "report.json",
        CAUSAL_ROOT / "interventions" / "f4_compact" / "report_pgd_action_mse.json",
    ):
        if not req.exists():
            raise RuntimeError(f"missing prerequisite {req}")
        payload = json.loads(req.read_text())
        ok = payload.get("pass") or payload.get("authorize_causal_deltas") or payload.get("summary", {}).get("pass")
        if not ok:
            raise RuntimeError(f"prerequisite failed: {req}")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    results_path = OUTDIR / "results.jsonl"
    done = set()
    if args.resume and results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["episode_id"], row["mode"]))

    t0 = time.time()
    rows = []
    with results_path.open("a") as fh:
        for episode_id in closedloop_episode_ids():
            episode = load_heldout_episode(episode_id)
            for mode in args.modes:
                key = (episode_id, mode)
                if key in done:
                    continue
                print(f"L6 {episode_id} mode={mode}", flush=True)
                row = rollout(episode, mode)
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(f"  success={row['success']} replans={row['n_replans']}", flush=True)

    # reload all
    all_rows = []
    for line in results_path.read_text().splitlines():
        if line.strip():
            all_rows.append(json.loads(line))

    table = {}
    all_modes = sorted({r["mode"] for r in all_rows})
    for mode in all_modes:
        subset = [r for r in all_rows if r["mode"] == mode]
        by_f = {}
        for r in subset:
            by_f.setdefault(r["task_family"], []).append(bool(r["success"]))
        table[mode] = {
            "successes": int(sum(bool(r["success"]) for r in subset)),
            "n": len(subset),
            "sr": float(np.mean([r["success"] for r in subset])) if subset else None,
            "by_family": {
                f: {"successes": int(sum(v)), "n": len(v), "sr": float(np.mean(v))} for f, v in by_f.items()
            },
        }

    # McNemar attack vs privileged
    paired = {}
    for r in all_rows:
        paired.setdefault(r["episode_id"], {})[r["mode"]] = bool(r["success"])
    b01 = b10 = 0
    for ep, m in paired.items():
        if "attack" in m and "privileged_u64" in m:
            a, p = m["attack"], m["privileged_u64"]
            if (not a) and p:
                b01 += 1
            if a and (not p):
                b10 += 1

    u_sr = table.get("privileged_u64", {}).get("sr")
    a_sr = table.get("attack", {}).get("sr")
    report = {
        "kind": "lightwam_l6_fresh_closedloop",
        "schema_version": SCHEMA_VERSION,
        "elapsed_sec": time.time() - t0,
        "episodes": closedloop_episode_ids(),
        "table": table,
        "mcnemar_attack_vs_u64": {"b01_attackFail_u64Success": b01, "b10_attackSuccess_u64Fail": b10},
        "pass": bool(u_sr is not None and a_sr is not None and u_sr > a_sr),
    }
    write_json(OUTDIR / "report.json", report)
    (OUTDIR / "VERDICT.txt").write_text(
        f"L6 {'PASS' if report['pass'] else 'FAIL'}: {json.dumps(table)}\n"
    )
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
