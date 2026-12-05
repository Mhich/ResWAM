#!/usr/bin/env python3
"""Collect method-only clean successes. Discovery/reference corpora stay sealed."""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

import argparse
import sys
from pathlib import Path

from lightwam.hook import collect as runner
from lightwam.paths import HOOK_ROOT


ALLOWED = {"reference", "discovery", "method_calibration", "method_heldout"}


def _cohort(task) -> str:
    value = str(task.get("cohort", "")).strip().lower()
    if value not in ALLOWED:
        raise ValueError(f"unsupported method cohort {value!r}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args, extra = parser.parse_known_args()
    runner._cohort = _cohort
    sys.argv = [
        "collect.py",
        "--mode",
        "collect-clean",
        "--tasks",
        str(args.tasks),
        "--outdir",
        str(args.outdir),
        "--hook-root",
        str(HOOK_ROOT),
        "--stop-at-target",
        "--epsilon-pixel",
        str(8.0 / 255.0),
        "--step-size-pixel",
        str(2.0 / 255.0),
        "--pgd-steps",
        "10",
        "--pgd-random-start",
        "--device",
        args.device,
        *extra,
    ]
    runner.main()


if __name__ == "__main__":
    main()
