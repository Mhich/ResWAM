#!/usr/bin/env python3
"""Build method calibration/held-out task lists from leftover LIBERO init states.

Discovery successes and the 18 method-reference successes are excluded.
Held-out files are written but must not be rolled out until the method is frozen.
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

OBS_ROOT = Path(os.environ.get("RESWAM_DATA", ""))

from lightwam.common.io import write_json
from lightwam.short.config import CLEAN_DISCOVERY, CLEAN_REFERENCE, METHOD_ROOT as ROOT

MANIFEST = OBS_ROOT / "discovery_min" / "seed_manifest" / "manifest.json"
TASKS = {
    "libero_goal:0": {"suite": "libero_goal", "task_index": 0, "instruction": "open the middle drawer of the cabinet"},
    "libero_object:0": {"suite": "libero_object", "task_index": 0, "instruction": "pick up the milk and place it in the basket"},
    "libero_spatial:0": {"suite": "libero_spatial", "task_index": 0, "instruction": "pick up the black bowl between the plate and the ramekin and place it on the plate"},
}


def _used_indices(summary_path: Path) -> dict[str, set[int]]:
    payload = json.loads(summary_path.read_text())
    used: dict[str, set[int]] = {}
    for row in payload["episodes"]:
        if not row.get("success", False):
            continue
        used.setdefault(str(row["task_name"]), set()).add(int(row["initial_state_index"]))
    return used


def _instruction(task_name: str) -> str:
    # Prefer the sealed reference task file so the language string cannot drift.
    ref_tasks = json.loads((OBS_ROOT / "discovery_min" / "seed_manifest" / "reference_tasks.json").read_text())
    for row in ref_tasks:
        if str(row["task_name"]) == task_name:
            return str(row["instruction"])
    raise KeyError(task_name)


def _rows(task_name: str, indices: list[int], *, cohort: str, min_successes: int) -> list[dict]:
    meta = TASKS[task_name]
    instruction = _instruction(task_name)
    out = []
    for rank, initial in enumerate(indices):
        out.append(
            {
                "task_name": task_name,
                "suite": meta["suite"],
                "task_index": meta["task_index"],
                "instruction": instruction,
                "cohort": cohort,
                "pool_rank": int(rank),
                "initial_state_index": int(initial),
                "environment_seed": int(initial),
                "minimum_successes_for_task": int(min_successes),
                "discovery_manifest_id": "51bdbf144b1895a59c99790b92920fd593209e292be6869bd58f2a9e7e46cb5d",
            }
        )
    return out


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    used_ref = _used_indices(CLEAN_REFERENCE / "summary.json")
    used_disc = _used_indices(CLEAN_DISCOVERY / "summary.json")
    outdir = ROOT / "tasks"
    outdir.mkdir(parents=True, exist_ok=True)
    calibration = []
    heldout = []
    audit = {}
    for task_name, spec in manifest["task_audit"].items():
        used = used_ref.get(task_name, set()) | used_disc.get(task_name, set())
        leftover = []
        for pool_name in ("reference_initial_state_indices", "discovery_initial_state_indices"):
            for idx in spec[pool_name]:
                if int(idx) not in used and int(idx) not in leftover:
                    leftover.append(int(idx))
        if len(leftover) < 28:
            raise RuntimeError(f"{task_name}: only {len(leftover)} leftover init states, need 8+20")
        cal_idx = leftover[:8]
        test_idx = leftover[8:28]
        calibration.extend(_rows(task_name, cal_idx, cohort="method_calibration", min_successes=3))
        heldout.extend(_rows(task_name, test_idx, cohort="method_heldout", min_successes=10))
        audit[task_name] = {
            "used_reference": sorted(used_ref.get(task_name, set())),
            "used_discovery": sorted(used_disc.get(task_name, set())),
            "leftover": leftover,
            "calibration_candidates": cal_idx,
            "heldout_candidates": test_idx,
        }
    write_json(outdir / "calibration_tasks.json", calibration)
    write_json(outdir / "heldout_tasks.json", heldout)
    write_json(outdir / "split_audit.json", {"audit": audit, "n_calibration": len(calibration), "n_heldout": len(heldout)})
    print(json.dumps({k: {"cal": v["calibration_candidates"], "heldout_n": len(v["heldout_candidates"])} for k, v in audit.items()}, indent=2))


if __name__ == "__main__":
    main()
