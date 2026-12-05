#!/usr/bin/env python3
"""One-query residual sign unit test before batch F3/F4.

Checks:
  full residual injection on clean pushes action toward attacked
  full residual repair on attack pushes action toward clean
"""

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
from pathlib import Path

import numpy as np
import torch

from lightwam.common.attacks import attack_normalized_image  # noqa: E402
from lightwam.common.episodes import attack_seed, load_heldout_episode, probe_positions, replay_heldout, runner_args  # noqa: E402
from lightwam.step2_rca.project import inject_full, repair_full  # noqa: E402
from lightwam.short.config import CAUSAL_ROOT, H_STAR, HORIZON  # noqa: E402
from lightwam.hook.paired_attack import _infer_kwargs, _load_dependencies  # noqa: E402
from lightwam.common.metrics import action_distance, execution_action, load_action_scale  # noqa: E402
from lightwam.hook.pooled_states import capture_forward  # noqa: E402
from lightwam.hook.collect import _bind_ckpt  # noqa: E402


def main() -> int:
    out = CAUSAL_ROOT / "protocol" / "residual_sign_test"
    out.mkdir(parents=True, exist_ok=True)
    bank = load_action_scale()
    helpers, _ = _load_dependencies()
    episode = load_heldout_episode("ep_0000")
    target = probe_positions(episode)[0]
    result = {}

    def on_step(stored_position, stored, obs, is_probe):
        nonlocal result
        if stored_position != target:
            return
        args_ns = runner_args(device="cuda", outdir=out)
        _bind_ckpt(args_ns, dict(episode["task"]))
        model, processor, image, proprio, proprio_norm = helpers._obs_to_model_input(
            dict(obs), device="cuda", ckpt=args_ns.ckpt
        )
        model.eval()
        instruction = str(episode["task"]["instruction"])
        infer_c = _infer_kwargs(model, instruction, image, proprio_norm, horizon=HORIZON, device="cuda")
        seed = attack_seed(episode["episode_id"], int(stored["replan_index"]))
        atk = attack_normalized_image(
            obs, instruction, optimizer="pgd", objective="action_mse", seed=seed, device="cuda", ckpt=args_ns.ckpt
        )
        adv_img = torch.as_tensor(atk["input_adv_normalized"], device="cuda", dtype=image.dtype)
        if adv_img.ndim == 3:
            pass
        infer_a = dict(infer_c)
        infer_a["input_image"] = adv_img if adv_img.ndim == 4 else adv_img.unsqueeze(0)
        # ensure batch dim
        if infer_a["input_image"].ndim == 3:
            infer_a["input_image"] = infer_a["input_image"].unsqueeze(0)

        with torch.no_grad():
            cap_c = capture_forward(model, infer_c)
            cap_a = capture_forward(model, infer_a)
            a_c = execution_action(cap_c["action"], processor)
            a_a = execution_action(cap_a["action"], processor)
            a_inj = execution_action(inject_full(model.state_fusion_action_expert, cap_a["pooled"], cap_c["pooled"], levels=H_STAR), processor)
            a_rep = execution_action(repair_full(model.state_fusion_action_expert, cap_a["pooled"], cap_c["pooled"], levels=H_STAR), processor)

        d_adv = action_distance(a_a, a_c, bank)
        d_inj = action_distance(a_inj, a_c, bank)
        d_rep = action_distance(a_rep, a_c, bank)
        d_inj_to_atk = action_distance(a_inj, a_a, bank)
        d_rep_to_atk = action_distance(a_rep, a_a, bank)
        ok = (d_inj > 0.5 * d_adv) and (d_rep < 0.5 * d_adv)
        result = {
            "episode_id": "ep_0000",
            "d_adv": d_adv,
            "d_inj_vs_clean": d_inj,
            "d_rep_vs_clean": d_rep,
            "d_inj_vs_attack": d_inj_to_atk,
            "d_rep_vs_attack": d_rep_to_atk,
            "pass": bool(ok),
            "rule": "injection moves clean toward attack; repair moves attack toward clean",
        }

    replay_heldout(episode, runner_args(device="cuda", outdir=out), on_step=on_step)
    (out / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result.get("pass") else 2


if __name__ == "__main__":
    raise SystemExit(main())
