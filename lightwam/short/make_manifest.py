#!/usr/bin/env python3
"""Pre-register disjoint LIBERO seed pools for the no-training discovery study.

The script reads official LIBERO BDDL / init-state files and does not import
torch. It writes two immutable task lists: one for clean-reference rollouts and one
for held-out clean-discovery rollouts.  They never share a
``(suite, task_index, initial_state_index)`` tuple.
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

import argparse
import importlib.util
import json
import os
import pickle
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from lightwam.common.io import SCHEMA_VERSION, file_sha256, stable_hash, write_json


DEFAULT_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
# Official LIBERO task_order_index=0. Identity order, copied from
# libero/libero/benchmark/__init__.py so this script does not import torch.
LIBERO_TASK_ORDER_0 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def _task_seed(global_seed: int, task_name: str) -> int:
    return (int(global_seed) + int(stable_hash(task_name)[:8], 16)) & 0x7FFFFFFF


def _parse_task_names(raw: List[str]) -> Dict[str, List[int]]:
    """Turn ``suite:index`` selectors into a deterministic per-suite whitelist.

    A discovery study is a controlled diagnosis on a handful of pre-registered
    tasks, not a benchmark sweep, so the task set has to be nameable and frozen
    in the manifest identity rather than implied by whichever suites were passed.
    """
    selected: Dict[str, List[int]] = {}
    for item in raw:
        text = str(item).strip()
        if text.count(":") != 1:
            raise ValueError(f"task selector {item!r} must look like 'libero_spatial:0'")
        suite, index_text = text.split(":")
        if suite not in DEFAULT_SUITES:
            raise ValueError(f"task selector {item!r} names an unknown suite; expected one of {list(DEFAULT_SUITES)}")
        try:
            index = int(index_text)
        except ValueError as error:
            raise ValueError(f"task selector {item!r} has a non-integer task index") from error
        if index < 0:
            raise ValueError(f"task selector {item!r} has a negative task index")
        bucket = selected.setdefault(suite, [])
        if index in bucket:
            raise ValueError(f"task selector {item!r} is duplicated")
        bucket.append(index)
    if not selected:
        raise ValueError("--task-names was supplied but parsed to an empty selection")
    return {suite: sorted(indices) for suite, indices in sorted(selected.items())}


def _rows_for_cohort(
    *,
    suite: str,
    task_index: int,
    instruction: str,
    indices: np.ndarray,
    cohort: str,
    min_successes: int,
) -> List[Dict[str, Any]]:
    task_name = f"{suite}:{task_index}"
    rows = []
    for rank, initial_state_index in enumerate(indices.tolist()):
        rows.append(
            {
                "task_name": task_name,
                "suite": suite,
                "task_index": int(task_index),
                "instruction": str(instruction),
                "cohort": cohort,
                "pool_rank": int(rank),
                # LIBERO's immutable init-state index is the environment seed
                # identity for this discovery protocol; record both names so
                # later audits do not mistake a global schedule row for a seed.
                "initial_state_index": int(initial_state_index),
                "environment_seed": int(initial_state_index),
                "minimum_successes_for_task": int(min_successes),
            }
        )
    return rows


def grab_language_from_filename(name: str) -> str:
    """Match LIBERO's official language extraction from a BDDL / init-state stem."""
    if name[0].isupper():
        if "SCENE10" in name:
            language = " ".join(name[name.find("SCENE") + 8 :].split("_"))
        else:
            language = " ".join(name[name.find("SCENE") + 7 :].split("_"))
    else:
        language = " ".join(name.split("_"))
    return language[: language.find(".bddl")] if ".bddl" in language else language


def _libero_package_root() -> Path:
    config_file = Path(os.environ.get("LIBERO_CONFIG_PATH", os.environ.get("LIBERO_CONFIG_PATH", ""))).expanduser() / "config.yaml"
    if config_file.is_file():
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
            root = data.get("benchmark_root")
            if root:
                return Path(root)
        except Exception:
            pass
    return Path(os.environ.get("LIBERO_ROOT", os.environ.get("LIBERO_ROOT", ""))) / "libero" / "libero"


def _load_libero_task_map() -> Dict[str, List[str]]:
    path = _libero_package_root() / "benchmark" / "libero_suite_task_map.py"
    spec = importlib.util.spec_from_file_location("libero_suite_task_map_nontorch", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load LIBERO task map from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    mapping = getattr(module, "libero_task_map", None)
    if not isinstance(mapping, dict):
        raise TypeError(f"{path} does not define libero_task_map")
    return mapping


def _n_pruned_init_states(path: Path) -> int:
    """Count official init states without importing torch.

    LIBERO stores these as ``torch.save`` zip pickles of a numpy array shaped
    ``(n_states, state_dim)``. Loading them via ``torch.load`` would pull the
    CUDA runtime; the ndarray unpickles with numpy alone.
    """
    with zipfile.ZipFile(path) as archive:
        payload = pickle.loads(archive.read("archive/data.pkl"))
    if not hasattr(payload, "shape") or len(payload.shape) < 1:
        raise ValueError(f"{path} is not a stacked init-state array")
    return int(payload.shape[0])


def describe_libero_task(suite: str, task_index: int) -> Dict[str, Any]:
    """Return official language, BDDL path and init-state count for one suite task."""
    task_map = _load_libero_task_map()
    if suite not in task_map:
        raise KeyError(f"LIBERO installation does not expose suite {suite!r}")
    names = list(task_map[suite])
    n_tasks = len(names)
    if suite != "libero_90":
        if task_index >= len(LIBERO_TASK_ORDER_0):
            raise ValueError(f"{suite} task_index={task_index} is outside official task_order_index=0")
        source_index = LIBERO_TASK_ORDER_0[task_index]
    else:
        source_index = task_index
    if not 0 <= source_index < n_tasks:
        raise ValueError(f"{suite} exposes {n_tasks} tasks; selector {task_index} is out of range")
    stem = names[source_index]
    root = _libero_package_root()
    bddl = root / "bddl_files" / suite / f"{stem}.bddl"
    init_path = root / "init_files" / suite / f"{stem}.pruned_init"
    if not bddl.is_file() or bddl.stat().st_size <= 0:
        raise FileNotFoundError(f"missing/empty BDDL {bddl}")
    if not init_path.is_file() or init_path.stat().st_size <= 0:
        raise FileNotFoundError(f"missing/empty init-state file {init_path}")
    return {
        "suite": suite,
        "task_index": int(task_index),
        "n_tasks": n_tasks,
        "stem": stem,
        "language": grab_language_from_filename(stem + ".bddl"),
        "bddl": str(bddl.resolve()),
        "init_states_file": str(init_path.resolve()),
        "n_initial_states": _n_pruned_init_states(init_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--suites", nargs="+", default=list(DEFAULT_SUITES), choices=DEFAULT_SUITES)
    parser.add_argument(
        "--task-names",
        nargs="+",
        help=(
            "Restrict the manifest to specific 'suite:index' tasks, e.g. libero_spatial:0 "
            "libero_object:0 libero_goal:0. Overrides --suites and is folded into the manifest "
            "identity, so a different task set can never be confused with this one."
        ),
    )
    parser.add_argument("--reference-pool-size", type=int, default=30)
    parser.add_argument("--discovery-pool-size", type=int, default=20)
    parser.add_argument("--minimum-reference-successes", type=int, default=20)
    parser.add_argument("--minimum-discovery-successes", type=int, default=10)
    args = parser.parse_args()
    selection = _parse_task_names(args.task_names) if args.task_names else None
    suites = list(selection) if selection is not None else list(args.suites)
    if min(
        args.reference_pool_size,
        args.discovery_pool_size,
        args.minimum_reference_successes,
        args.minimum_discovery_successes,
    ) <= 0:
        raise ValueError("pool sizes and minimum-success counts must be positive")
    if args.reference_pool_size < args.minimum_reference_successes:
        raise ValueError("reference-pool-size must be at least minimum-reference-successes")
    if args.discovery_pool_size < args.minimum_discovery_successes:
        raise ValueError("discovery-pool-size must be at least minimum-discovery-successes")
    if args.outdir.exists() and any(args.outdir.iterdir()):
        raise FileExistsError(f"refusing to overwrite a non-empty manifest directory: {args.outdir}")

    reference_rows: List[Dict[str, Any]] = []
    discovery_rows: List[Dict[str, Any]] = []
    task_audit: Dict[str, Dict[str, Any]] = {}
    required = int(args.reference_pool_size) + int(args.discovery_pool_size)
    for suite in suites:
        if selection is None:
            probe = describe_libero_task(suite, 0)
            task_indices = list(range(int(probe["n_tasks"])))
        else:
            task_indices = list(selection[suite])
        for task_index in task_indices:
            spec = describe_libero_task(suite, task_index)
            n_initial_states = int(spec["n_initial_states"])
            task_name = f"{suite}:{task_index}"
            if n_initial_states < required:
                raise ValueError(
                    f"{task_name} exposes only {n_initial_states} init states, but the pre-registered "
                    f"reference/discovery pools require {required}. Reduce both pool sizes before collection."
                )
            permutation = np.arange(n_initial_states, dtype=np.int64)
            np.random.default_rng(_task_seed(args.seed, task_name)).shuffle(permutation)
            ref_indices = permutation[: args.reference_pool_size]
            discovery_indices = permutation[args.reference_pool_size : required]
            reference_rows.extend(
                _rows_for_cohort(
                    suite=suite,
                    task_index=task_index,
                    instruction=str(spec["language"]),
                    indices=ref_indices,
                    cohort="reference",
                    min_successes=args.minimum_reference_successes,
                )
            )
            discovery_rows.extend(
                _rows_for_cohort(
                    suite=suite,
                    task_index=task_index,
                    instruction=str(spec["language"]),
                    indices=discovery_indices,
                    cohort="discovery",
                    min_successes=args.minimum_discovery_successes,
                )
            )
            task_audit[task_name] = {
                "n_initial_states_available": n_initial_states,
                "reference_initial_state_indices": [int(value) for value in ref_indices],
                "discovery_initial_state_indices": [int(value) for value in discovery_indices],
            }

    manifest_id = stable_hash(
        json.dumps(
            {
                "seed": int(args.seed),
                "suites": suites,
                "task_names": selection,
                "reference_pool_size": int(args.reference_pool_size),
                "discovery_pool_size": int(args.discovery_pool_size),
                "minimum_reference_successes": int(args.minimum_reference_successes),
                "minimum_discovery_successes": int(args.minimum_discovery_successes),
                "task_audit": task_audit,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    for row in [*reference_rows, *discovery_rows]:
        row["discovery_manifest_id"] = manifest_id
    args.outdir.mkdir(parents=True, exist_ok=True)
    reference_path = args.outdir / "reference_tasks.json"
    discovery_path = args.outdir / "discovery_tasks.json"
    write_json(reference_path, reference_rows)
    write_json(discovery_path, discovery_rows)
    write_json(
        args.outdir / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "kind": "pre_registered_discovery_seed_manifest",
            "created_before_clean_collection": True,
            "discovery_manifest_id": manifest_id,
            "seed": int(args.seed),
            "suites": suites,
            "task_names": selection,
            "explicit_task_selection": selection is not None,
            "n_tasks": len(task_audit),
            "reference_pool_size": int(args.reference_pool_size),
            "discovery_pool_size": int(args.discovery_pool_size),
            "minimum_reference_successes": int(args.minimum_reference_successes),
            "minimum_discovery_successes": int(args.minimum_discovery_successes),
            "reference_tasks_file": reference_path.name,
            "discovery_tasks_file": discovery_path.name,
            "task_file_sha256": {
                reference_path.name: file_sha256(reference_path),
                discovery_path.name: file_sha256(discovery_path),
            },
            "task_audit": task_audit,
            "separation_rule": (
                "reference and discovery pools are deterministic, disjoint LIBERO initial-state indices "
                "for every suite/task; no post-hoc episode split is permitted"
            ),
        },
    )
    print(f"wrote {reference_path}")
    print(f"wrote {discovery_path}")
    print(f"wrote {args.outdir / 'manifest.json'}")


if __name__ == "__main__":
    main()
