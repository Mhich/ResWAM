#!/usr/bin/env python3
"""Stage 5: uncentered SVD rank oracles on concatenated selected states.

Rank is not chosen here. This only reports offline D_a and residual energy.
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


from lightwam.common.io import write_json
from lightwam.hook.paired_attack import _load_dependencies
from lightwam.common.metrics import action_distance, execution_action, load_action_scale
from lightwam.hook.pooled_states import decode_from_pooled
from lightwam.step2_rca.residual_svd import concat_states, project_residual, ranks_for_samples, residual_energy, split_states, uncentered_svd
from lightwam.short.config import HORIZON, LEVELS, RUN_ROOT, SCHEMA_VERSION


def _suite(task_name: str) -> str:
    return str(task_name).split(":")[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=RUN_ROOT / "residual_pairs" / "index.json")
    parser.add_argument("--s-star", type=Path, default=RUN_ROOT / "stage3_closed_loop" / "summary.json")
    parser.add_argument("--outdir", type=Path, default=RUN_ROOT / "stage5_rank_offline")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.outdir.exists() and any(args.outdir.iterdir()):
        raise FileExistsError(args.outdir)
    index = json.loads(args.pairs.read_text())
    s_star = tuple(json.loads(args.s_star.read_text())["S_star"])
    if not s_star:
        s_star = tuple(LEVELS)
    bank = load_action_scale()
    helpers, _ = _load_dependencies()
    args.outdir.mkdir(parents=True, exist_ok=True)

    loaded = []
    for item in index["rows"]:
        with np.load(Path(args.pairs).parent / item["path"]) as payload:
            row = {
                **item,
                **{f"s_clean_{layer}": np.asarray(payload[f"s_clean_{layer}"]) for layer in LEVELS},
                **{f"s_adv_{layer}": np.asarray(payload[f"s_adv_{layer}"]) for layer in LEVELS},
                "action_clean_env": np.asarray(payload["action_clean_env"]),
                "action_adv_env": np.asarray(payload["action_adv_env"]),
            }
            loaded.append(row)
    delta = np.stack(
        [
            concat_states({layer: row[f"s_clean_{layer}"] for layer in s_star}, s_star)
            - concat_states({layer: row[f"s_adv_{layer}"] for layer in s_star}, s_star)
            for row in loaded
        ]
    )
    svd = uncentered_svd(delta)
    np.savez_compressed(args.outdir / "svd.npz", S=svd["S"], Vt=svd["Vt"], U=svd["U"][:, : min(128, svd["U"].shape[1])])
    ranks = list(ranks_for_samples(delta.shape[0], delta.shape[1])) + [delta.shape[1]]
    unique_ranks = []
    for r in ranks:
        if r not in unique_ranks:
            unique_ranks.append(int(r))

    table: Dict[str, Any] = {f"r{rank}" if rank != delta.shape[1] else "full": {"rank": int(rank), "energy": residual_energy(delta, svd["Vt"], rank), "da_vals": []} for rank in unique_ranks}
    by_suite: Dict[str, List[int]] = {}
    for i, row in enumerate(loaded):
        by_suite.setdefault(_suite(row["task_name"]), []).append(i)
    for suite, indices in by_suite.items():
        print(f"stage5 decode suite={suite} n={len(indices)}", flush=True)
        model, processor = helpers._lazy_load_model(
            ckpt=str(helpers.resolve_ckpt_for_suite(suite)), device=args.device
        )
        expert = model.state_fusion_action_expert
        model.eval()
        for i in indices:
            row = loaded[i]
            x_adv = concat_states({layer: row[f"s_adv_{layer}"] for layer in s_star}, s_star)
            x_clean = concat_states({layer: row[f"s_clean_{layer}"] for layer in s_star}, s_star)
            s_adv = {layer: row[f"s_adv_{layer}"] for layer in LEVELS}
            for rank in unique_ranks:
                repaired = split_states(
                    x_adv + project_residual(x_clean - x_adv, svd["Vt"], rank),
                    {layer: row[f"s_adv_{layer}"] for layer in s_star},
                    s_star,
                )
                mixed = {layer: torch.as_tensor(s_adv[layer], device=model.device, dtype=model.torch_dtype) for layer in LEVELS}
                for layer in s_star:
                    mixed[int(layer)] = torch.as_tensor(repaired[int(layer)], device=model.device, dtype=model.torch_dtype)
                with torch.no_grad():
                    raw = decode_from_pooled(expert, mixed, action_horizon=HORIZON)
                label = "full" if rank == delta.shape[1] else f"r{rank}"
                table[label]["da_vals"].append(action_distance(execution_action(raw, processor), row["action_clean_env"], bank))
        del model, processor, expert
        import gc
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    for label, stats in table.items():
        stats["da_mean"] = float(np.mean(stats.pop("da_vals")))
    da_adv = float(np.mean([action_distance(row["action_adv_env"], row["action_clean_env"], bank) for row in loaded]))
    da_full = table["full"]["da_mean"]
    for label, stats in table.items():
        if label == "full":
            stats["eta"] = 1.0
        else:
            stats["eta"] = float((da_adv - stats["da_mean"]) / (da_adv - da_full)) if abs(da_adv - da_full) > 1e-12 else float("nan")
    summary = {
        "kind": "lightwam_stage5_rank_offline",
        "schema_version": SCHEMA_VERSION,
        "S_star": list(s_star),
        "n_queries": len(loaded),
        "residual_dim": int(delta.shape[1]),
        "n_nonzero_sv": int(np.sum(svd["S"] > 1e-8)),
        "da_adv": da_adv,
        "table": table,
        "note": "energy and eta are descriptive; rank is frozen only by closed-loop SR.",
    }
    write_json(args.outdir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    print("STAGE5_DONE", flush=True)


if __name__ == "__main__":
    main()
