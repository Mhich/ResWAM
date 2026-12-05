#!/usr/bin/env python3
"""Stage 2: exhaust the 7 non-empty {s8,s16,s24} restorations offline.

Uses cached Stage-1 pairs. No backbone, no new PGD. The frozen StateFusion
head is suite-specific, so queries are decoded with the matching checkpoint.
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
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


from lightwam.common.io import write_json
from lightwam.hook.paired_attack import _load_dependencies
from lightwam.common.metrics import action_distance, all_subsets, execution_action, load_action_scale
from lightwam.hook.pooled_states import decode_from_pooled, merge_pooled
from lightwam.short.config import HORIZON, LEVELS, RUN_ROOT, SCHEMA_VERSION


def _subset_key(subset: Tuple[int, ...]) -> str:
    return "+".join(str(x) for x in subset)


def _suite(task_name: str) -> str:
    return str(task_name).split(":")[0]


def _load_suite(helpers: Any, suite: str, device: str):
    model, processor = helpers._lazy_load_model(
        ckpt=str(helpers.resolve_ckpt_for_suite(suite)),
        device=device,
    )
    model.eval()
    return model, processor, model.state_fusion_action_expert


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=RUN_ROOT / "stage1_pairs" / "index.json")
    parser.add_argument("--outdir", type=Path, default=RUN_ROOT / "stage2_restore")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.outdir.exists() and any(args.outdir.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.outdir}")
    index = json.loads(args.pairs.read_text())
    bank = load_action_scale()
    helpers, _ = _load_dependencies()
    subsets = all_subsets(LEVELS)
    args.outdir.mkdir(parents=True, exist_ok=True)

    query_rows: List[Dict[str, Any]] = []
    current_suite = None
    model = processor = expert = None
    for item in index["rows"]:
        suite = _suite(item["task_name"])
        if suite != current_suite:
            model, processor, expert = _load_suite(helpers, suite, args.device)
            current_suite = suite
        with np.load(Path(args.pairs).parent / item["path"]) as payload:
            s_clean = {
                layer: torch.as_tensor(payload[f"s_clean_{layer}"], device=model.device, dtype=model.torch_dtype)
                for layer in LEVELS
            }
            s_adv = {
                layer: torch.as_tensor(payload[f"s_adv_{layer}"], device=model.device, dtype=model.torch_dtype)
                for layer in LEVELS
            }
            action_clean_env = np.asarray(payload["action_clean_env"], dtype=np.float64)
            action_adv_env = np.asarray(payload["action_adv_env"], dtype=np.float64)
        da_adv = action_distance(action_adv_env, action_clean_env, bank)
        restored: Dict[str, Any] = {}
        with torch.no_grad():
            for subset in subsets:
                mixed = merge_pooled(s_adv, {layer: s_clean[layer] for layer in subset})
                raw = decode_from_pooled(expert, mixed, action_horizon=HORIZON)
                env_act = execution_action(raw, processor)
                da = action_distance(env_act, action_clean_env, bank)
                restored[_subset_key(subset)] = {
                    "da": da,
                    "gain": da_adv - da,
                    "score_sum": float(sum(float(item["c"][str(layer)]) for layer in subset)),
                }
        full_gain = restored[_subset_key(LEVELS)]["gain"]
        for stats in restored.values():
            stats["rel_full"] = float(stats["gain"] / full_gain) if abs(full_gain) > 1e-12 else float("nan")
        query_rows.append(
            {
                "episode_id": item["episode_id"],
                "task_name": item["task_name"],
                "replan_index": item["replan_index"],
                "da_adv": da_adv,
                "c": item["c"],
                "subsets": restored,
            }
        )

    table = _aggregate(query_rows, subsets)
    singles = [(layer,) for layer in LEVELS]
    pairs = [sub for sub in subsets if len(sub) == 2]
    first_order_single = max(singles, key=lambda sub: table[_subset_key(sub)]["score_sum_mean"])
    true_single = max(singles, key=lambda sub: table[_subset_key(sub)]["gain_mean"])
    first_order_pair = max(pairs, key=lambda sub: table[_subset_key(sub)]["score_sum_mean"])
    true_pair = max(pairs, key=lambda sub: table[_subset_key(sub)]["gain_mean"])
    summary = {
        "kind": "lightwam_stage2_offline_restore",
        "schema_version": SCHEMA_VERSION,
        "n_queries": len(query_rows),
        "table": table,
        "first_order_best_single": list(first_order_single),
        "true_best_single": list(true_single),
        "first_order_best_pair": list(first_order_pair),
        "true_best_pair": list(true_pair),
        "first_order_agrees_single": list(first_order_single) == list(true_single),
        "first_order_agrees_pair": list(first_order_pair) == list(true_pair),
        "closed_loop_candidates": _closed_loop_candidates(
            true_single, true_pair, first_order_pair
        ),
        "query_rows": query_rows,
    }
    write_json(args.outdir / "summary.json", summary)
    _write_markdown(args.outdir / "table.md", table, summary)
    printable = {k: v for k, v in summary.items() if k != "query_rows"}
    print(json.dumps(printable, indent=2), flush=True)


def _aggregate(query_rows: List[Dict[str, Any]], subsets) -> Dict[str, Any]:
    table: Dict[str, Any] = {
        "adv": {
            "subset": [],
            "score_sum_mean": 0.0,
            "da_mean": float(np.mean([row["da_adv"] for row in query_rows])),
            "gain_mean": 0.0,
            "rel_full_mean": 0.0,
        }
    }
    for subset in subsets:
        key = _subset_key(subset)
        da = [row["subsets"][key]["da"] for row in query_rows]
        gain = [row["subsets"][key]["gain"] for row in query_rows]
        score = [row["subsets"][key]["score_sum"] for row in query_rows]
        rel = [row["subsets"][key]["rel_full"] for row in query_rows]
        table[key] = {
            "subset": list(subset),
            "score_sum_mean": float(np.mean(score)),
            "da_mean": float(np.mean(da)),
            "gain_mean": float(np.mean(gain)),
            "rel_full_mean": float(np.nanmean(rel)),
        }
    return table


def _closed_loop_candidates(
    true_single: Tuple[int, ...],
    true_pair: Tuple[int, ...],
    first_order_pair: Tuple[int, ...],
) -> list[list[int]]:
    ordered = [list(true_single), list(true_pair), list(LEVELS)]
    if list(first_order_pair) != list(true_pair):
        ordered.append(list(first_order_pair))
    unique: list[list[int]] = []
    for item in ordered:
        if item not in unique:
            unique.append(item)
    return unique


def _write_markdown(path: Path, table: Dict[str, Any], summary: Dict[str, Any]) -> None:
    lines = [
        "| subset | first-order score | offline D_a | action gain | rel. full-3 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key in ["8", "16", "24", "8+16", "8+24", "16+24", "8+16+24"]:
        row = table[key]
        lines.append(
            f"| {key} | {row['score_sum_mean']:.4f} | {row['da_mean']:.4f} | "
            f"{row['gain_mean']:.4f} | {100 * row['rel_full_mean']:.1f}% |"
        )
    lines.extend(
        [
            "",
            f"first-order best single = {summary['first_order_best_single']}; true = {summary['true_best_single']}",
            f"first-order best pair = {summary['first_order_best_pair']}; true = {summary['true_best_pair']}",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
