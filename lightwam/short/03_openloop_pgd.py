#!/usr/bin/env python3
"""L2 + L4-PGD + L3 from shared PGD action_mse cache.

Does not re-attack. Uses frozen H* and U64. Random64 matched to joint ambient.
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
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from lightwam.step2_rca.project import (  # noqa: E402
    inject_full,
    inject_u64,
    load_u64,
    repair_full,
    repair_u64,
    residual_norms,
    to_torch_pooled,
)
from lightwam.step2_rca.random_basis import make_random_joint_basis  # noqa: E402
from lightwam.short.config import (  # noqa: E402
    CAUSAL_ROOT,
    H_ALTERNATIVES,
    H_SINGLES,
    H_STAR,
    LEVELS,
    RANDOM_BASIS_SEED,
    RANK_K,
    SCHEMA_VERSION,
)
from lightwam.common.stats import bootstrap_ci, episode_means, paired_diff_ci  # noqa: E402
from lightwam.hook.paired_attack import _load_dependencies  # noqa: E402
from lightwam.common.metrics import action_distance, execution_action, load_action_scale  # noqa: E402
from lightwam.common.io import write_json  # noqa: E402
from lightwam.hook.pooled_states import decode_from_pooled, merge_pooled  # noqa: E402
from lightwam.step2_rca.residual_svd import concat_states, project_residual, split_states  # noqa: E402


CACHE_INDEX = CAUSAL_ROOT / "eval_openloop" / "pgd_action_mse" / "index.json"
CACHE_ROOT = CAUSAL_ROOT / "eval_openloop" / "pgd_action_mse"


def _pooled_from_row(z, prefix: str) -> dict[int, np.ndarray]:
    return {int(layer): np.asarray(z[f"{prefix}_{layer}"]) for layer in LEVELS}


def _decode_subset(expert, pooled_adv, pooled_clean, subset, device, dtype):
    mixed = merge_pooled(
        to_torch_pooled(pooled_adv, device=device, dtype=dtype),
        {int(l): to_torch_pooled(pooled_clean, device=device, dtype=dtype)[int(l)] for l in subset},
    )
    return decode_from_pooled(expert, mixed, action_horizon=32)


def _projected_repair(expert, pooled_adv, pooled_clean, levels, vt, rank, device, dtype):
    adv_t = to_torch_pooled(pooled_adv, device=device, dtype=dtype)
    clean_t = to_torch_pooled(pooled_clean, device=device, dtype=dtype)
    return repair_u64(expert, adv_t, clean_t, vt, levels=levels, rank=rank)


def main() -> int:
    t0 = time.time()
    if not CACHE_INDEX.exists():
        raise FileNotFoundError(CACHE_INDEX)
    index = json.loads(CACHE_INDEX.read_text())
    bank = load_action_scale()
    vt = load_u64()
    vt_rand = make_random_joint_basis(seed=RANDOM_BASIS_SEED)
    helpers, _ = _load_dependencies()

    # group rows by suite for model loading
    by_suite: dict[str, list] = defaultdict(list)
    for row in index["rows"]:
        by_suite[row["task_family"]].append(row)

    f2_rows = []
    f3_rows = []
    f4_rows = []

    # precompute donor residuals for shuffle (same family)
    donors: dict[str, list] = defaultdict(list)

    for suite, suite_rows in by_suite.items():
        print(f"==== suite {suite} n={len(suite_rows)} ====", flush=True)
        model, processor = helpers._lazy_load_model(
            ckpt=str(helpers.resolve_ckpt_for_suite(suite)),
            device="cuda",
        )
        model.eval()
        expert = model.state_fusion_action_expert
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        # first pass: load donors
        loaded = []
        for row in suite_rows:
            with np.load(CACHE_ROOT / row["path"]) as z:
                item = {
                    **row,
                    "pooled_clean": _pooled_from_row(z, "s_clean"),
                    "pooled_adv": _pooled_from_row(z, "s_adv"),
                    "action_clean_env": np.asarray(z["action_clean_env"]),
                    "action_adv_env": np.asarray(z["action_adv_env"]),
                    "D_adv": float(z["D_adv"]),
                }
            loaded.append(item)
            donors[suite].append(
                {
                    "episode_id": item["episode_id"],
                    "delta": concat_states(item["pooled_adv"], H_STAR)
                    - concat_states(item["pooled_clean"], H_STAR),
                }
            )

        for i, item in enumerate(loaded):
            pc = item["pooled_clean"]
            pa = item["pooled_adv"]
            a_c = item["action_clean_env"]
            d_adv = float(item["D_adv"])

            # --- L2 state sets ---
            d_sets = {}
            with torch.no_grad():
                # all three
                raw_all = _decode_subset(expert, pa, pc, LEVELS, device, dtype)
                d_sets["all"] = action_distance(execution_action(raw_all, processor), a_c, bank)
                for subset in list(H_SINGLES) + [H_STAR] + list(H_ALTERNATIVES):
                    label = "+".join(str(x) for x in subset)
                    raw = _decode_subset(expert, pa, pc, subset, device, dtype)
                    d_sets[label] = action_distance(execution_action(raw, processor), a_c, bank)

            # relative recovery vs full
            denom = d_adv - d_sets["all"]
            f2_row = {
                "episode_id": item["episode_id"],
                "task_family": item["task_family"],
                "replan_index": item["replan_index"],
                "D_adv": d_adv,
                "D_all": d_sets["all"],
                "D_Hstar": d_sets["8+16"],
                "D_s8_s24": d_sets["8+24"],
                "D_s16_s24": d_sets["16+24"],
                "D_s8": d_sets["8"],
                "D_s16": d_sets["16"],
                "D_s24": d_sets["24"],
                "G_Hstar": d_adv - d_sets["8+16"],
                "G_s8_s24": d_adv - d_sets["8+24"],
                "G_s16_s24": d_adv - d_sets["16+24"],
                "R_Hstar": (d_adv - d_sets["8+16"]) / denom if abs(denom) > 1e-12 else None,
            }
            f2_rows.append(f2_row)

            # --- L4 compactness ---
            with torch.no_grad():
                raw_u = _projected_repair(expert, pa, pc, H_STAR, vt, RANK_K, device, dtype)
                raw_r = _projected_repair(expert, pa, pc, H_STAR, vt_rand, RANK_K, device, dtype)
                raw_h = _decode_subset(expert, pa, pc, H_STAR, device, dtype)
            d_u = action_distance(execution_action(raw_u, processor), a_c, bank)
            d_r = action_distance(execution_action(raw_r, processor), a_c, bank)
            d_h = action_distance(execution_action(raw_h, processor), a_c, bank)
            denom_h = d_adv - d_h
            norms = residual_norms(pa, pc, vt, levels=H_STAR, rank=RANK_K)
            f4_rows.append(
                {
                    "episode_id": item["episode_id"],
                    "task_family": item["task_family"],
                    "replan_index": item["replan_index"],
                    "attack": "pgd",
                    "objective": "action_mse",
                    "D_adv": d_adv,
                    "D_Hstar": d_h,
                    "D_U64": d_u,
                    "D_random64": d_r,
                    "R_U": (d_adv - d_u) / denom_h if abs(denom_h) > 1e-12 else None,
                    "R_rand": (d_adv - d_r) / denom_h if abs(denom_h) > 1e-12 else None,
                    **norms,
                }
            )

            # --- L3 reverse injection ---
            # shuffle donor: different episode same family
            family_donors = [d for d in donors[suite] if d["episode_id"] != item["episode_id"]]
            if not family_donors:
                family_donors = donors[suite]
            donor = family_donors[i % len(family_donors)]
            delta_true = concat_states(pa, H_STAR) - concat_states(pc, H_STAR)
            delta_shuf = donor["delta"]
            with torch.no_grad():
                pc_t = to_torch_pooled(pc, device=device, dtype=dtype)
                pa_t = to_torch_pooled(pa, device=device, dtype=dtype)
                # true U64 injection
                a_true = execution_action(inject_u64(expert, pa_t, pc_t, vt), processor)
                a_rand = execution_action(inject_u64(expert, pa_t, pc_t, vt_rand), processor)
                # shuffle: inject projected shuffled residual onto clean
                from lightwam.step2_rca.project import apply_projected_op

                a_shuf = execution_action(
                    apply_projected_op(
                        expert, pc_t, levels=H_STAR, delta_joint=delta_shuf, vt=vt, rank=RANK_K, sign=+1.0
                    ),
                    processor,
                )
                a_full = execution_action(inject_full(expert, pa_t, pc_t, levels=H_STAR), processor)
            f3_rows.append(
                {
                    "episode_id": item["episode_id"],
                    "task_family": item["task_family"],
                    "replan_index": item["replan_index"],
                    "D_clean": 0.0,
                    "D_true": action_distance(a_true, a_c, bank),
                    "D_random": action_distance(a_rand, a_c, bank),
                    "D_shuffle": action_distance(a_shuf, a_c, bank),
                    "D_full_inj": action_distance(a_full, a_c, bank),
                    "D_adv_ref": d_adv,
                    "residual_norm_true": float(np.linalg.norm(delta_true)),
                    "residual_norm_shuffle": float(np.linalg.norm(delta_shuf)),
                    "shuffle_donor_episode": donor["episode_id"],
                }
            )
            print(
                f"  {item['episode_id']}:r{item['replan_index']} "
                f"Dadv={d_adv:.3f} DH={d_h:.3f} DU={d_u:.3f} Dr={d_r:.3f}",
                flush=True,
            )

    # --- summaries ---
    def f2_summary(rows):
        g_star = episode_means(rows, "G_Hstar")
        # paired diffs need per-episode means of G diffs
        by = defaultdict(lambda: {"star": [], "a1": [], "a2": []})
        for r in rows:
            by[r["episode_id"]]["star"].append(r["G_Hstar"])
            by[r["episode_id"]]["a1"].append(r["G_s8_s24"])
            by[r["episode_id"]]["a2"].append(r["G_s16_s24"])
        diff1 = [float(np.mean(v["star"]) - np.mean(v["a1"])) for v in by.values()]
        diff2 = [float(np.mean(v["star"]) - np.mean(v["a2"])) for v in by.values()]
        ci1 = bootstrap_ci(diff1)
        ci2 = bootstrap_ci(diff2)
        ok = ci1["ci95"][0] is not None and ci1["ci95"][0] > 0 and ci2["ci95"][0] > 0
        return {
            "mean_D_adv": float(np.mean(episode_means(rows, "D_adv"))),
            "mean_D_Hstar": float(np.mean(episode_means(rows, "D_Hstar"))),
            "mean_D_s8_s24": float(np.mean(episode_means(rows, "D_s8_s24"))),
            "mean_D_s16_s24": float(np.mean(episode_means(rows, "D_s16_s24"))),
            "boot_Gstar_minus_G_s8s24": ci1,
            "boot_Gstar_minus_G_s16s24": ci2,
            "pass": bool(ok),
        }

    def f4_summary(rows):
        by = defaultdict(list)
        for r in rows:
            by[r["episode_id"]].append(r)
        ep_rows = []
        for eid, rs in by.items():
            ep_rows.append(
                {
                    "episode_id": eid,
                    "D_adv": float(np.mean([x["D_adv"] for x in rs])),
                    "D_Hstar": float(np.mean([x["D_Hstar"] for x in rs])),
                    "D_U64": float(np.mean([x["D_U64"] for x in rs])),
                    "D_random64": float(np.mean([x["D_random64"] for x in rs])),
                    "R_U": float(np.mean([x["R_U"] for x in rs if x["R_U"] is not None])),
                }
            )
        ci_u = bootstrap_ci([r["D_adv"] - r["D_U64"] for r in ep_rows])
        ci_r = bootstrap_ci([r["D_random64"] - r["D_U64"] for r in ep_rows])
        ci_h = bootstrap_ci([r["D_adv"] - r["D_Hstar"] for r in ep_rows])
        ok = all(c["ci95"][0] is not None and c["ci95"][0] > 0 for c in (ci_u, ci_r, ci_h))
        return {
            "mean_D_adv": float(np.mean([r["D_adv"] for r in ep_rows])),
            "mean_D_Hstar": float(np.mean([r["D_Hstar"] for r in ep_rows])),
            "mean_D_U64": float(np.mean([r["D_U64"] for r in ep_rows])),
            "mean_D_random64": float(np.mean([r["D_random64"] for r in ep_rows])),
            "mean_R_U": float(np.mean([r["R_U"] for r in ep_rows])),
            "boot_Dadv_minus_DU": ci_u,
            "boot_Drand_minus_DU": ci_r,
            "boot_Dadv_minus_DH": ci_h,
            "pass": bool(ok),
            "n_episodes": len(ep_rows),
        }

    def f3_summary(rows):
        by = defaultdict(list)
        for r in rows:
            by[r["episode_id"]].append(r)
        ep = []
        for eid, rs in by.items():
            ep.append(
                {
                    "episode_id": eid,
                    "D_true": float(np.mean([x["D_true"] for x in rs])),
                    "D_random": float(np.mean([x["D_random"] for x in rs])),
                    "D_shuffle": float(np.mean([x["D_shuffle"] for x in rs])),
                }
            )
        ci_tr = bootstrap_ci([r["D_true"] - r["D_random"] for r in ep])
        ci_ts = bootstrap_ci([r["D_true"] - r["D_shuffle"] for r in ep])
        ok = ci_tr["ci95"][0] is not None and ci_tr["ci95"][0] > 0 and ci_ts["ci95"][0] > 0
        return {
            "mean_D_true": float(np.mean([r["D_true"] for r in ep])),
            "mean_D_random": float(np.mean([r["D_random"] for r in ep])),
            "mean_D_shuffle": float(np.mean([r["D_shuffle"] for r in ep])),
            "boot_Dtrue_minus_Drand": ci_tr,
            "boot_Dtrue_minus_Dshuf": ci_ts,
            "pass": bool(ok),
            "n_episodes": len(ep),
        }

    s2 = f2_summary(f2_rows)
    s4 = f4_summary(f4_rows)
    s3 = f3_summary(f3_rows)

    out_f2 = CAUSAL_ROOT / "interventions" / "f2_state_sets"
    out_f3 = CAUSAL_ROOT / "interventions" / "f3_reverse"
    out_f4 = CAUSAL_ROOT / "interventions" / "f4_compact"
    for d in (out_f2, out_f3, out_f4):
        d.mkdir(parents=True, exist_ok=True)

    write_json(out_f2 / "rows.json", f2_rows)
    write_json(out_f2 / "report.json", {"kind": "lightwam_l2", "elapsed_sec": time.time() - t0, "summary": s2, "schema_version": SCHEMA_VERSION})
    (out_f2 / "VERDICT.txt").write_text(f"L2 {'PASS' if s2['pass'] else 'FAIL'}: {json.dumps(s2)}\n")

    write_json(out_f3 / "rows.json", f3_rows)
    write_json(out_f3 / "report.json", {"kind": "lightwam_l3", "elapsed_sec": time.time() - t0, "summary": s3, "schema_version": SCHEMA_VERSION})
    (out_f3 / "VERDICT.txt").write_text(f"L3 {'PASS' if s3['pass'] else 'FAIL'}: {json.dumps(s3)}\n")

    write_json(out_f4 / "rows_pgd_action_mse.json", f4_rows)
    write_json(
        out_f4 / "report_pgd_action_mse.json",
        {"kind": "lightwam_l4_pgd_action_mse", "elapsed_sec": time.time() - t0, "summary": s4, "schema_version": SCHEMA_VERSION},
    )
    (out_f4 / "VERDICT_pgd.txt").write_text(f"L4-PGD {'PASS' if s4['pass'] else 'FAIL'}: {json.dumps(s4)}\n")

    print(json.dumps({"L2": s2, "L3": s3, "L4_PGD": s4}, indent=2), flush=True)
    return 0 if (s2["pass"] and s3["pass"] and s4["pass"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
