#!/usr/bin/env python3
"""Fail-closed deployment preflight for the Light-WAM paired discovery experiment.

Run this inside the Light-WAM environment before collecting clean episodes.
It validates the exact task manifest, repository/config/checkpoint paths and
runtime imports.  ``--load-model`` loads the spatial checkpoint and confirms
``StateFusionActionExpert`` without starting a LIBERO rollout.
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

import argparse
import importlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping

from lightwam.common.io import SCHEMA_VERSION, manifest_initial_state_index, write_json
from lightwam.paths import HOOK_ROOT


OBSERVATION_ROOT = Path(__file__).resolve().parent
REQUIRED_EXPERIMENT_FILES = (
    "io.py",
    "smoke_test.py",
    "preflight_env.py",
)


class Audit:
    def __init__(self, model: str) -> None:
        self.model = model
        self.checks: List[Dict[str, Any]] = []
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.details: Dict[str, Any] = {}

    def check(self, condition: bool, name: str, detail: Any = None) -> None:
        self.checks.append({"name": name, "passed": bool(condition), "detail": detail})
        if not condition:
            self.errors.append(f"{name}: {detail}")

    def path(self, path: Path, name: str, *, directory: bool = False, nonempty: bool = False) -> None:
        path = Path(path).expanduser().resolve()
        valid = path.is_dir() if directory else path.is_file()
        if valid and nonempty and not directory:
            valid = path.stat().st_size > 0
        self.check(valid, name, str(path))

    def result(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": "observation_deployment_preflight",
            "model": self.model,
            "passed": not self.errors,
            "checks": self.checks,
            "errors": self.errors,
            "warnings": self.warnings,
            "details": self.details,
        }


def _load_tasks(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("task manifest is empty")
    raw = json.loads(text) if text.startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(raw, list) or not raw:
        raise ValueError("task manifest must be a non-empty JSON list or JSONL")
    tasks: List[Dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TypeError(f"task row {index} is not an object")
        task = dict(item)
        task.setdefault("instruction", task.get("task"))
        task.setdefault("task_name", f"task_{index}")
        if not isinstance(task.get("instruction"), str) or not str(task["instruction"]).strip():
            raise ValueError(f"task row {index} has no non-empty instruction")
        tasks.append(task)
    return tasks


def _task_summary(tasks: List[Mapping[str, Any]], *, require_libero_ids: bool) -> Dict[str, Any]:
    names = [str(task["task_name"]) for task in tasks]
    initial_indices: Dict[str, List[int]] = {}
    cohorts: Dict[str, int] = Counter()
    manifest_ids = set()
    if require_libero_ids:
        for index, task in enumerate(tasks):
            name = str(task.get("task_name", ""))
            named_id = name.split(":", 1)[1].isdigit() if ":" in name and name.startswith("libero_") else False
            indexed = "task_index" in task and str(task["task_index"]).lstrip("-").isdigit()
            if not named_id and not indexed:
                raise ValueError(f"task row {index} cannot resolve a LIBERO suite/task ID: {task}")
            initial_indices.setdefault(name, []).append(manifest_initial_state_index(task, index))
            cohort = str(task.get("cohort", "")).strip().lower()
            if cohort not in {"reference", "discovery"}:
                raise ValueError(f"task row {index} lacks cohort=reference/discovery from the discovery manifest")
            cohorts[cohort] += 1
            if int(task.get("environment_seed", manifest_initial_state_index(task, index))) != manifest_initial_state_index(task, index):
                raise ValueError(f"task row {index} environment_seed disagrees with immutable initial_state_index")
            if int(task.get("minimum_successes_for_task", 0)) <= 0:
                raise ValueError(f"task row {index} lacks positive minimum_successes_for_task")
            manifest_id = str(task.get("discovery_manifest_id", "")).strip()
            if not manifest_id:
                raise ValueError(f"task row {index} lacks discovery_manifest_id")
            manifest_ids.add(manifest_id)
        duplicates = {
            name: sorted(value for value, count in Counter(indices).items() if count > 1)
            for name, indices in initial_indices.items()
            if len(indices) != len(set(indices))
        }
        if duplicates:
            raise ValueError(
                "task manifest reuses a per-task initial-state index; this can leak an identical "
                f"trajectory across the episode split: {duplicates}"
            )
        if len(manifest_ids) != 1:
            raise ValueError("task manifest mixes discovery_manifest_id values")
    return {
        "episodes": len(tasks),
        "task_counts": dict(sorted(Counter(names).items())),
        "initial_state_indices": {name: sorted(indices) for name, indices in sorted(initial_indices.items())},
        "cohort_counts": dict(sorted(cohorts.items())),
        "discovery_manifest_id": next(iter(manifest_ids)) if require_libero_ids else None,
        "first_task": tasks[0],
        "last_task": tasks[-1],
    }


def _resolve_libero_task(task: Mapping[str, Any]) -> tuple[str, int]:
    name = str(task.get("task_name", ""))
    if ":" in name:
        suite, ident = name.split(":", 1)
        if suite.startswith("libero_") and ident.isdigit():
            return suite, int(ident)
    if "task_index" in task:
        return os.environ.get("LIBERO_TASK_SUITE", "libero_spatial"), int(task["task_index"])
    raise ValueError(f"cannot resolve LIBERO task from {task!r}")


def _normalized_text(value: Any) -> str:
    return " ".join(str(value).strip().lower().split())


def _validate_libero_assets(tasks: List[Mapping[str, Any]], audit: Audit) -> None:
    """Validate BDDL, official language and init-state indices without a rollout."""
    try:
        from lightwam.short.make_manifest import describe_libero_task

        task_cache: Dict[tuple[str, int], Dict[str, Any]] = {}
        errors: List[str] = []
        bddl_files: Dict[str, str] = {}
        resolved_rows: List[Dict[str, Any]] = []
        seen_initial_states = set()
        for schedule_index, task in enumerate(tasks):
            suite, task_id = _resolve_libero_task(task)
            key = (suite, task_id)
            if key not in task_cache:
                try:
                    spec = describe_libero_task(suite, task_id)
                except Exception as exc:
                    errors.append(f"row {schedule_index}: {type(exc).__name__}: {exc}")
                    continue
                task_cache[key] = {
                    "language": str(spec["language"]),
                    "n_initial_states": int(spec["n_initial_states"]),
                    "bddl": str(spec["bddl"]),
                }
                bddl_files[f"{suite}:{task_id}"] = str(spec["bddl"])
            official = task_cache[key]
            if _normalized_text(task["instruction"]) != _normalized_text(official["language"]):
                errors.append(
                    f"row {schedule_index}: instruction does not match official {suite}:{task_id} language"
                )
            initial_state_index = manifest_initial_state_index(task, schedule_index)
            if not 0 <= initial_state_index < int(official["n_initial_states"]):
                errors.append(
                    f"row {schedule_index}: initial_state_index={initial_state_index} outside "
                    f"{suite}:{task_id} count={official['n_initial_states']}"
                )
            state_key = (suite, task_id, initial_state_index)
            if state_key in seen_initial_states:
                errors.append(f"row {schedule_index}: duplicate LIBERO initial state {state_key}")
            seen_initial_states.add(state_key)
            resolved_rows.append(
                {
                    "schedule_index": schedule_index,
                    "suite": suite,
                    "task_id": task_id,
                    "initial_state_index": initial_state_index,
                }
            )
        audit.check(not errors, "LIBERO task/BDDL/init-state data", errors or f"validated {len(tasks)} rows")
        audit.details["libero_data"] = {
            "unique_tasks": {f"{suite}:{task_id}": value for (suite, task_id), value in sorted(task_cache.items())},
            "bddl_files": bddl_files,
            "resolved_rows": resolved_rows,
        }
    except Exception as exc:
        audit.check(False, "LIBERO task/BDDL/init-state data", f"{type(exc).__name__}: {exc}")


def _import_modules(audit: Audit, modules: List[str]) -> None:
    versions = {}
    for name in modules:
        try:
            module = importlib.import_module(name)
            versions[name] = str(getattr(module, "__version__", "available"))
            audit.check(True, f"import:{name}", versions[name])
        except Exception as exc:
            audit.check(False, f"import:{name}", f"{type(exc).__name__}: {exc}")
    audit.details["import_versions"] = versions


def _lightwam(args: argparse.Namespace, audit: Audit) -> None:
    root = Path(args.hook_root).expanduser().resolve()
    project = Path(args.lightwam_project).expanduser().resolve()
    wan_root = Path(
        os.environ.get("DIFFSYNTH_MODEL_BASE_PATH", str(project / "checkpoints"))
    ).expanduser().resolve() / "Wan-AI" / "Wan2.1-T2V-1.3B"
    eval_cfg = Path(os.environ.get("LIGHTWAM_EVAL_CFG", str(project / "configs/sim_libero.yaml")))
    required = (
        root / "libero_env.py",
        root / "env_base.py",
        root / "runtime_helpers.py",
        root / "libero_builder.py",
        root / "world_readout.py",
    )
    for path in required:
        audit.path(path, f"hook:{path.name}", nonempty=True)
    audit.path(project, "Light-WAM project", directory=True)
    audit.path(project / "src" / "lightwam", "lightwam package", directory=True)
    audit.path(eval_cfg, "LIGHTWAM_EVAL_CFG", nonempty=True)
    audit.path(wan_root / "Wan2.1_VAE.pth", "Wan2.1 VAE", nonempty=True)
    audit.path(wan_root / "models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1 T5 encoder", nonempty=True)
    audit.path(wan_root / "google" / "umt5-xxl" / "tokenizer_config.json", "Wan2.1 tokenizer", nonempty=True)
    suite_ckpts = {
        "spatial": Path(os.environ.get("LIGHTWAM_CKPT_SPATIAL", "")),
        "object": Path(os.environ.get("LIGHTWAM_CKPT_OBJECT", "")),
        "goal": Path(os.environ.get("LIGHTWAM_CKPT_GOAL", "")),
    }
    if args.ckpt:
        suite_ckpts["explicit"] = Path(args.ckpt)
    for name, path in suite_ckpts.items():
        if str(path):
            audit.path(path, f"Light-WAM checkpoint:{name}", nonempty=True)
            sidecar_cfg = None
            sidecar_stats = None
            for parent in list(path.expanduser().resolve().parents)[:4] if path.exists() else []:
                if (parent / "config.yaml").is_file():
                    sidecar_cfg = parent / "config.yaml"
                if (parent / "dataset_stats.json").is_file():
                    sidecar_stats = parent / "dataset_stats.json"
            if sidecar_cfg is not None:
                audit.path(sidecar_cfg, f"Light-WAM config.yaml:{name}", nonempty=True)
            if sidecar_stats is not None:
                audit.path(sidecar_stats, f"Light-WAM dataset_stats.json:{name}", nonempty=True)
    audit.check(
        any(path.exists() and path.is_file() for path in suite_ckpts.values() if str(path)),
        "at least one Light-WAM suite checkpoint",
        {name: str(path) for name, path in suite_ckpts.items()},
    )
    if not args.skip_imports:
        if str(project / "src") not in sys.path:
            sys.path.insert(0, str(project / "src"))
        if str(project) not in sys.path:
            sys.path.insert(0, str(project))
        _import_modules(
            audit,
            ["torch", "hydra", "omegaconf", "libero", "lightwam", "mujoco", "robosuite"],
        )
    audit.details["resolved_paths"] = {
        "lightwam_project": str(project),
        "hook_root": str(root),
        "wan_root": str(wan_root),
        "eval_cfg": str(eval_cfg.resolve()),
        "suite_ckpts": {name: str(path) for name, path in suite_ckpts.items()},
    }
    if args.load_model and not audit.errors:
        try:
            from lightwam.hook.paired_attack import _load_dependencies, differentiable_backend_name

            helpers, _ = _load_dependencies()
            ckpt = args.ckpt or os.environ.get("LIGHTWAM_CKPT_SPATIAL") or os.environ.get("LIGHTWAM_CKPT")
            model, processor = helpers._lazy_load_model(ckpt=ckpt, device=args.device)
            audit.check(callable(getattr(model, "infer_action", None)), "Light-WAM checkpoint load", type(model).__name__)
            audit.check(
                bool(model.uses_state_fusion_action_expert()),
                "StateFusionActionExpert enabled",
                True,
            )
            audit.check(
                differentiable_backend_name(model) == "state_fusion_action_expert_single_forward_differentiable_equivalent",
                "differentiable Light-WAM backend",
                differentiable_backend_name(model),
            )
            audit.details["processor"] = type(processor).__name__
        except Exception as exc:
            audit.check(False, "Light-WAM model load", f"{type(exc).__name__}: {exc}")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lightwam",), default="lightwam")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument(
        "--hook-root",
        default=os.environ.get(
            "LIGHTWAM_HOOK_ROOT",
            str(HOOK_ROOT),
        ),
    )
    parser.add_argument("--lightwam-project", default=os.environ.get("LIGHTWAM_PROJECT", os.environ.get("LIGHTWAM_ROOT", os.environ.get("LIGHTWAM_PROJECT", ""))))
    parser.add_argument("--ckpt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--load-model", action="store_true", help="Load a Light-WAM checkpoint and confirm StateFusionActionExpert.")
    parser.add_argument("--skip-imports", action="store_true", help="Only check files/task schema; intended for copying checks outside the conda environment.")
    parser.add_argument("--out", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    audit = Audit("Light-WAM")
    for name in REQUIRED_EXPERIMENT_FILES:
        audit.path(OBSERVATION_ROOT / name, f"experiment file:{name}", nonempty=True)
    audit.path(args.tasks, "task manifest", nonempty=True)
    tasks: List[Dict[str, Any]] | None = None
    try:
        tasks = _load_tasks(args.tasks)
        audit.details["tasks"] = _task_summary(tasks, require_libero_ids=True)
        audit.check(True, "task manifest schema", f"episodes={len(tasks)}")
    except Exception as exc:
        audit.check(False, "task manifest schema", f"{type(exc).__name__}: {exc}")
    hook = Path(__file__).resolve().parents[1] / "hook"
    for name in ("collect.py", "paired_attack.py"):
        audit.path(hook / name, f"experiment file:hook/{name}", nonempty=True)
    _lightwam(args, audit)
    if tasks is not None:
        _validate_libero_assets(tasks, audit)
    result = audit.result()
    if args.out is not None:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
