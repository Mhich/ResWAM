#!/usr/bin/env python3
"""Stage 6: freeze r* by closed-loop rank oracles on the 9 calibration episodes.

Offline η only nominates at most two ranks. Task success freezes r*.
Clean / attack / S* full-restore numbers are reused from Stage 3.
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

import numpy as np


from lightwam.common.io import write_json
from lightwam.step1_identify.closed_loop import load_success_episodes, run_specs, summarize_conditions
from lightwam.step2_rca.residual_svd import closed_loop_rank_candidates
from lightwam.constants import RANK_ETA_MARGIN, RANK_FALLBACK
from lightwam.short.config import RUN_ROOT, SCHEMA_VERSION


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes-dir", type=Path, default=RUN_ROOT / "calibration_clean" / "episodes")
    parser.add_argument("--s-star", type=Path, default=RUN_ROOT / "stage3_closed_loop" / "summary.json")
    parser.add_argument("--stage3", type=Path, default=RUN_ROOT / "stage3_closed_loop" / "summary.json")
    parser.add_argument("--offline", type=Path, default=RUN_ROOT / "stage5_rank_offline" / "summary.json")
    parser.add_argument("--svd", type=Path, default=RUN_ROOT / "stage5_rank_offline" / "svd.npz")
    parser.add_argument("--outdir", type=Path, default=RUN_ROOT / "stage6_rank_closed_loop")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-fallback", action="store_true")
    args = parser.parse_args()
    stage3 = json.loads(args.s_star.read_text())
    s_star = tuple(stage3["S_star"])
    if not s_star:
        raise RuntimeError("Stage 3 did not freeze S*")
    offline = json.loads(args.offline.read_text())
    fallback = RANK_FALLBACK if args.allow_fallback else ()
    ranks = closed_loop_rank_candidates(offline["table"], margin=RANK_ETA_MARGIN, fallback=fallback)
    if not ranks:
        raise RuntimeError("no closed-loop rank candidates")
    vt = np.load(args.svd)["Vt"]
    episodes = load_success_episodes(args.episodes_dir, cohort="method_calibration", require_n=9)
    specs = [{"mode": "rank", "rank": int(rank), "subset": []} for rank in ranks]
    rows = run_specs(
        episodes,
        specs,
        outdir=args.outdir,
        device=args.device,
        resume=args.resume,
        repair={"s_star": s_star, "vt": vt},
    )
    table = summarize_conditions(rows)
    sr = {int(rank): table.get(f"rank[{int(rank)}]", {}).get("sr", 0.0) for rank in ranks}
    perfect = [rank for rank in ranks if abs(sr[rank] - 1.0) < 1e-12]
    if perfect:
        r_star = int(min(perfect))
    else:
        r_star = int(max(ranks, key=lambda rank: (sr[rank], rank)))
    stage3_table = stage3.get("table", {})
    summary = {
        "kind": "lightwam_stage6_rank_closed_loop",
        "schema_version": SCHEMA_VERSION,
        "S_star": list(s_star),
        "rank_candidates": list(ranks),
        "r_star": r_star,
        "table": table,
        "stage3_table": stage3_table,
        "offline_eta": {
            f"r{int(rank)}": offline["table"].get(f"r{int(rank)}", {}).get("eta") for rank in ranks
        },
        "note": "r* is frozen by calibration SR; offline energy/eta are descriptive.",
    }
    write_json(args.outdir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"STAGE6_DONE r*={r_star} candidates={list(ranks)}", flush=True)


if __name__ == "__main__":
    main()
