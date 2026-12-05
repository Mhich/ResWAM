#!/usr/bin/env python3
"""L4 cross-optimizer / cross-objective on held-out open-loop episodes.

Uses frozen H* and U64 from PGD discovery. Does not refit.
Runs: mifgsm+action_mse, apgd+action_mse, pgd+position_l2.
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
from collections import defaultdict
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
from lightwam.step2_rca.project import load_u64, repair_u64, to_numpy_pooled, to_torch_pooled  # noqa: E402
from lightwam.step2_rca.random_basis import make_random_joint_basis  # noqa: E402
from lightwam.short.config import (  # noqa: E402
    CAUSAL_ROOT,
    EPSILON_PIXEL,
    H_STAR,
    HORIZON,
    LEVELS,
    RANDOM_BASIS_SEED,
    RANK_K,
    SCHEMA_VERSION,
)
from lightwam.common.stats import bootstrap_ci  # noqa: E402
from lightwam.hook.paired_attack import _infer_kwargs, _load_dependencies  # noqa: E402
from lightwam.common.metrics import action_distance, execution_action, load_action_scale  # noqa: E402
from lightwam.common.io import write_json  # noqa: E402
from lightwam.hook.pooled_states import capture_forward, decode_from_pooled, merge_pooled  # noqa: E402
from lightwam.hook.collect import _bind_ckpt  # noqa: E402


CONFIGS = (
    ("mifgsm", "action_mse", CAUSAL_ROOT / "eval_openloop" / "mifgsm_action_mse"),
    ("apgd", "action_mse", CAUSAL_ROOT / "eval_openloop" / "apgd_action_mse"),
    ("pgd", "position_l2", CAUSAL_ROOT / "eval_openloop" / "pgd_position"),
)


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["episode_id"]].append(r)
    ep = []
    for eid, rs in by.items():
        ep.append(
            {
                "episode_id": eid,
                "D_adv": float(np.mean([x["D_adv"] for x in rs])),
                "D_Hstar": float(np.mean([x["D_Hstar"] for x in rs])),
                "D_U64": float(np.mean([x["D_U64"] for x in rs])),
                "D_random64": float(np.mean([x["D_random64"] for x in rs])),
            }
        )
    for r in ep:
        denom = r["D_adv"] - r["D_Hstar"]
        r["R_U"] = (r["D_adv"] - r["D_U64"]) / denom if abs(denom) > 1e-12 else None
    ci_u = bootstrap_ci([r["D_adv"] - r["D_U64"] for r in ep])
    ci_r = bootstrap_ci([r["D_random64"] - r["D_U64"] for r in ep])
    ok = ci_u["ci95"][0] is not None and ci_u["ci95"][0] > 0 and ci_r["ci95"][0] > 0
    return {
        "mean_D_adv": float(np.mean([r["D_adv"] for r in ep])),
        "mean_D_Hstar": float(np.mean([r["D_Hstar"] for r in ep])),
        "mean_D_U64": float(np.mean([r["D_U64"] for r in ep])),
        "mean_D_random64": float(np.mean([r["D_random64"] for r in ep])),
        "mean_R_U": float(np.mean([r["R_U"] for r in ep if r["R_U"] is not None])),
        "boot_Dadv_minus_DU": ci_u,
        "boot_Drand_minus_DU": ci_r,
        "pass": bool(ok),
        "n_episodes": len(ep),
    }


def run_config(optimizer: str, objective: str, outdir: Path, *, resume: bool, max_episodes: int) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    rows_path = outdir / "rows.json"
    rows = []
    done = set()
    if resume and rows_path.exists():
        rows = json.loads(rows_path.read_text())
        done = {(r["episode_id"], int(r["replan_index"])) for r in rows}

    bank = load_action_scale()
    vt = load_u64()
    vt_rand = make_random_joint_basis(seed=RANDOM_BASIS_SEED)
    helpers, _ = _load_dependencies()
    episode_ids = openloop_episode_ids()
    if max_episodes > 0:
        episode_ids = episode_ids[:max_episodes]
    sanity_left = 2
    t0 = time.time()

    for episode_id in episode_ids:
        episode = load_heldout_episode(episode_id)
        print(f"==== {optimizer}/{objective} {episode_id} ====", flush=True)

        def on_step(stored_position, stored, obs, is_probe, *, _eid=episode_id, _ep=episode):
            nonlocal sanity_left, rows
            if not is_probe:
                return
            key = (_eid, int(stored["replan_index"]))
            if key in done:
                return
            args_ns = runner_args(device="cuda", outdir=outdir)
            _bind_ckpt(args_ns, dict(_ep["task"]))
            model, processor, image, proprio, proprio_norm = helpers._obs_to_model_input(
                dict(obs), device="cuda", ckpt=args_ns.ckpt
            )
            model.eval()
            instruction = str(_ep["task"]["instruction"])
            infer = _infer_kwargs(model, instruction, image, proprio_norm, horizon=HORIZON, device="cuda")
            seed = attack_seed(_eid, int(stored["replan_index"])) ^ (
                0x1111 if optimizer == "mifgsm" else 0x2222 if optimizer == "apgd" else 0x3333
            )
            atk = attack_normalized_image(
                obs,
                instruction,
                optimizer=optimizer,  # type: ignore[arg-type]
                objective=objective,  # type: ignore[arg-type]
                seed=seed,
                device="cuda",
                ckpt=args_ns.ckpt,
            )
            if sanity_left > 0:
                assert float(atk["attack_linf_pixel"]) <= EPSILON_PIXEL + 1e-6
                assert any(g > 0 for g in atk["pgd_gradient_abs_mean"])
                sanity_left -= 1

            with torch.no_grad():
                cap_c = capture_forward(model, infer)
            adv_img = torch.as_tensor(atk["input_adv_normalized"], device=image.device, dtype=image.dtype)
            if adv_img.ndim == 3:
                adv_img = adv_img.unsqueeze(0)
            infer_a = dict(infer)
            infer_a["input_image"] = adv_img
            with torch.no_grad():
                cap_a = capture_forward(model, infer_a)
                expert = model.state_fusion_action_expert
                a_c = execution_action(cap_c["action"], processor)
                a_a = execution_action(cap_a["action"], processor)
                mixed = merge_pooled(
                    cap_a["pooled"], {int(l): cap_c["pooled"][int(l)] for l in H_STAR}
                )
                a_h = execution_action(decode_from_pooled(expert, mixed, action_horizon=HORIZON), processor)
                a_u = execution_action(repair_u64(expert, cap_a["pooled"], cap_c["pooled"], vt), processor)
                a_r = execution_action(repair_u64(expert, cap_a["pooled"], cap_c["pooled"], vt_rand), processor)
            d_adv = action_distance(a_a, a_c, bank)
            d_h = action_distance(a_h, a_c, bank)
            d_u = action_distance(a_u, a_c, bank)
            d_r = action_distance(a_r, a_c, bank)
            denom = d_adv - d_h
            row = {
                "episode_id": _eid,
                "task_family": task_family(_ep["task_name"]),
                "replan_index": int(stored["replan_index"]),
                "attack": optimizer,
                "objective": objective,
                "D_adv": float(d_adv),
                "D_Hstar": float(d_h),
                "D_U64": float(d_u),
                "D_random64": float(d_r),
                "R_U": float((d_adv - d_u) / denom) if abs(denom) > 1e-12 else None,
                "attack_linf_pixel": float(atk["attack_linf_pixel"]),
            }
            rows.append(row)
            done.add(key)
            write_json(rows_path, rows)
            print(f"  r{row['replan_index']} Dadv={d_adv:.3f} DU={d_u:.3f} Dr={d_r:.3f}", flush=True)

        replay_heldout(episode, runner_args(device="cuda", outdir=outdir), on_step=on_step)

    summary = summarize(rows)
    report = {
        "kind": f"lightwam_l4_{optimizer}_{objective}",
        "schema_version": SCHEMA_VERSION,
        "elapsed_sec": time.time() - t0,
        "summary": summary,
    }
    write_json(outdir / "report.json", report)
    (outdir / "VERDICT.txt").write_text(
        f"L4 {optimizer}/{objective} {'PASS' if summary['pass'] else 'FAIL'}: {json.dumps(summary)}\n"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["mifgsm", "apgd", "position", "all"], default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-episodes", type=int, default=0)
    args = parser.parse_args()

    # Gate: require L4-PGD pass
    pgd_verdict = CAUSAL_ROOT / "interventions" / "f4_compact" / "report_pgd_action_mse.json"
    if not pgd_verdict.exists():
        raise RuntimeError("Run L4-PGD first (03_run_l2_l3_l4pgd.py)")
    if not json.loads(pgd_verdict.read_text())["summary"]["pass"]:
        print("L4-PGD failed; skipping cross-optimizer by stop rule", flush=True)
        return 3

    selected = []
    for opt, obj, out in CONFIGS:
        if args.only == "all":
            selected.append((opt, obj, out))
        elif args.only == "position" and obj == "position_l2":
            selected.append((opt, obj, out))
        elif args.only == opt:
            selected.append((opt, obj, out))

    results = {}
    for opt, obj, out in selected:
        results[f"{opt}:{obj}"] = run_config(opt, obj, out, resume=args.resume, max_episodes=args.max_episodes)

    # unified F4 table
    table = {}
    pgd = json.loads(pgd_verdict.read_text())["summary"]
    table["pgd_action_mse"] = pgd
    for k, v in results.items():
        table[k.replace(":", "_")] = v
    write_json(CAUSAL_ROOT / "interventions" / "f4_compact" / "unified_table.json", table)
    print(json.dumps(table, indent=2), flush=True)
    return 0 if all(v.get("pass") for v in results.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
