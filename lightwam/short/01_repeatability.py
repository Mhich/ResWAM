#!/usr/bin/env python3
"""L0: fixed-(o,s,T) forward repeatability under model.eval()."""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lightwam.common.episodes import (  # noqa: E402
    attack_seed,
    load_heldout_episode,
    openloop_episode_ids,
    probe_positions,
    replay_heldout,
    runner_args,
    task_family,
)
from lightwam.short.config import (  # noqa: E402
    CAUSAL_ROOT,
    H_STAR,
    HORIZON,
    L0_N_REPEAT,
    L0_REPEAT_GATE,
    LEVELS,
    SCHEMA_VERSION,
)
from lightwam.hook.paired_attack import _infer_kwargs, _load_dependencies  # noqa: E402
from lightwam.common.metrics import action_distance, execution_action, load_action_scale  # noqa: E402
from lightwam.hook.pooled_states import capture_forward  # noqa: E402
from lightwam.hook.collect import _bind_ckpt  # noqa: E402


OUTDIR = CAUSAL_ROOT / "protocol" / "l0_repeatability"
# 2 queries × 3 families from open-loop heldout (earliest two probe replans each)
PICK = [
    ("ep_0000", 0),
    ("ep_0001", 0),
    ("ep_0020", 0),
    ("ep_0021", 0),
    ("ep_0040", 0),
    ("ep_0041", 0),
]


def main() -> int:
    t0 = time.time()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    bank = load_action_scale()
    helpers, _ = _load_dependencies()
    rows = []
    max_pair_da = 0.0
    max_state_diff = 0.0

    for episode_id, probe_rank in PICK:
        episode = load_heldout_episode(episode_id)
        probes = probe_positions(episode)
        if not probes:
            raise RuntimeError(f"no probes in {episode_id}")
        target_pos = probes[min(probe_rank, len(probes) - 1)]
        captured = {}

        def on_step(stored_position, stored, obs, is_probe, *, _tp=target_pos, _cap=captured):
            if stored_position != _tp:
                return
            args_ns = runner_args(device="cuda", outdir=OUTDIR)
            _bind_ckpt(args_ns, dict(episode["task"]))
            model, processor, image, proprio, proprio_norm = helpers._obs_to_model_input(
                dict(obs), device="cuda", ckpt=args_ns.ckpt
            )
            model.eval()
            infer = _infer_kwargs(
                model,
                str(episode["task"]["instruction"]),
                image,
                proprio_norm,
                horizon=HORIZON,
                device="cuda",
            )
            actions = []
            pooled_runs = []
            for r in range(L0_N_REPEAT):
                with torch.no_grad():
                    cap = capture_forward(model, infer)
                env_act = execution_action(cap["action"], processor)
                actions.append(env_act)
                pooled_runs.append({int(k): v.detach().float().cpu().numpy() for k, v in cap["pooled"].items()})
            pair_das = []
            for i in range(L0_N_REPEAT):
                for j in range(i + 1, L0_N_REPEAT):
                    pair_das.append(action_distance(actions[i], actions[j], bank))
            state_diffs = []
            for i in range(L0_N_REPEAT):
                for j in range(i + 1, L0_N_REPEAT):
                    for layer in LEVELS:
                        state_diffs.append(
                            float(np.max(np.abs(pooled_runs[i][layer] - pooled_runs[j][layer])))
                        )
            _cap["row"] = {
                "episode_id": episode_id,
                "task_name": episode["task_name"],
                "task_family": task_family(episode["task_name"]),
                "stored_position": int(stored_position),
                "replan_index": int(stored["replan_index"]),
                "pair_Da": pair_das,
                "max_pair_Da": float(max(pair_das)),
                "mean_pair_Da": float(np.mean(pair_das)),
                "max_pooled_abs_diff": float(max(state_diffs)),
                "gripper_runs": [float(a[-1, -1]) for a in actions],
            }

        replay_heldout(episode, runner_args(device="cuda", outdir=OUTDIR), on_step=on_step)
        if "row" not in captured:
            raise RuntimeError(f"failed to capture L0 query {episode_id}")
        row = captured["row"]
        rows.append(row)
        max_pair_da = max(max_pair_da, row["max_pair_Da"])
        max_state_diff = max(max_state_diff, row["max_pooled_abs_diff"])
        print(
            f"L0 {episode_id} max_pair_Da={row['max_pair_Da']:.6g} "
            f"max_state={row['max_pooled_abs_diff']:.6g}",
            flush=True,
        )

    ok = max_pair_da < L0_REPEAT_GATE
    report = {
        "kind": "lightwam_l0_repeatability",
        "schema_version": SCHEMA_VERSION,
        "elapsed_sec": time.time() - t0,
        "n_queries": len(rows),
        "max_pairwise_Da": max_pair_da,
        "max_pooled_abs_diff": max_state_diff,
        "gate": L0_REPEAT_GATE,
        "pass": bool(ok),
        "authorize_causal_deltas": bool(ok),
        "rows": rows,
        "note": "Compare max_pairwise_Da to held-out D_adv (≪) before mechanism runs.",
    }
    (OUTDIR / "report.json").write_text(json.dumps(report, indent=2))
    (OUTDIR / "VERDICT.txt").write_text(
        f"L0 {'PASS' if ok else 'FAIL'}: max_pairwise_Da={max_pair_da:.6g} gate={L0_REPEAT_GATE}\n"
    )
    print(json.dumps({"pass": ok, "max_pairwise_Da": max_pair_da}, indent=2), flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
