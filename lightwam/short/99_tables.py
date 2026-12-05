#!/usr/bin/env python3
"""Assemble final LightWAM confirmation tables from completed reports."""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

import json
from pathlib import Path

from lightwam.short.config import CAUSAL_ROOT, AMBIENT_DIM, RANK_K, SCHEMA_VERSION


def _load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def main() -> None:
    out = CAUSAL_ROOT / "statistics"
    out.mkdir(parents=True, exist_ok=True)
    pieces = {
        "L0": _load(CAUSAL_ROOT / "protocol" / "l0_repeatability" / "report.json"),
        "L2": _load(CAUSAL_ROOT / "interventions" / "f2_state_sets" / "report.json"),
        "L3": _load(CAUSAL_ROOT / "interventions" / "f3_reverse" / "report.json"),
        "L4_pgd": _load(CAUSAL_ROOT / "interventions" / "f4_compact" / "report_pgd_action_mse.json"),
        "L4_unified": _load(CAUSAL_ROOT / "interventions" / "f4_compact" / "unified_table.json"),
        "L6": _load(CAUSAL_ROOT / "eval_closedloop" / "report.json"),
    }
    f4_table = {}
    if pieces["L4_pgd"]:
        s = pieces["L4_pgd"]["summary"]
        f4_table["PGD + action MSE"] = {
            "D_adv": s.get("mean_D_adv"),
            "D_Hstar": s.get("mean_D_Hstar"),
            "D_U64": s.get("mean_D_U64"),
            "D_random64": s.get("mean_D_random64"),
            "R_U": s.get("mean_R_U"),
            "pass": s.get("pass"),
        }
    unified = pieces.get("L4_unified") or {}
    for key, label in [
        ("mifgsm_action_mse", "MI-FGSM + action MSE"),
        ("apgd_action_mse", "APGD + action MSE"),
        ("pgd_position_l2", "PGD + position objective"),
    ]:
        if key in unified:
            s = unified[key]
            f4_table[label] = {
                "D_adv": s.get("mean_D_adv"),
                "D_Hstar": s.get("mean_D_Hstar"),
                "D_U64": s.get("mean_D_U64"),
                "D_random64": s.get("mean_D_random64"),
                "R_U": s.get("mean_R_U"),
                "pass": s.get("pass"),
            }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "relative_rank": RANK_K / AMBIENT_DIM,
        "ambient_dim": AMBIENT_DIM,
        "rank_k": RANK_K,
        "status": {
            k: (
                None
                if v is None
                else (
                    v.get("pass")
                    if "pass" in v
                    else v.get("authorize_causal_deltas")
                    if "authorize_causal_deltas" in v
                    else v.get("summary", {}).get("pass")
                )
            )
            for k, v in pieces.items()
            if k != "L4_unified"
        },
        "F4_table": f4_table,
        "L6_table": None if pieces["L6"] is None else pieces["L6"].get("table"),
        "cross_model_note": "Compare R_U / closed-loop SR to FastWAM; do not compare raw D_a.",
    }
    (out / "FINAL_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
