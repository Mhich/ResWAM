"""External paths for the Light-WAM ResWAM package.

All machine-specific locations come from environment variables.
Run ``source lightwam/env.sh`` (or export the variables yourself) before
any script. Official Light-WAM / LIBERO / RoboTwin checkouts are *not*
inside this repository.
"""

from __future__ import annotations
import os
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
HOOK_ROOT = PACKAGE_ROOT / "hook"


def ensure_sys_path() -> Path:
    """Put the GitHub repo root on sys.path so ``import lightwam`` works."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return REPO_ROOT


ensure_sys_path()


def _env_path(name: str, default: str | None = None) -> Path:
    raw = str(os.environ.get(name, default or "")).strip()
    if not raw:
        return Path()
    return Path(raw).expanduser()


LIGHTWAM_ROOT = _env_path("LIGHTWAM_ROOT") or _env_path("LIGHTWAM_PROJECT")
LIBERO_ROOT = _env_path("LIBERO_ROOT")
LIBERO_CONFIG = _env_path("LIBERO_CONFIG_PATH")
ROBOTWIN_ASSETS = _env_path("ROBOTWIN_ASSETS")
ROBOTWIN_ROOT = _env_path("ROBOTWIN_ROOT")
if not ROBOTWIN_ROOT and LIGHTWAM_ROOT:
    candidate = LIGHTWAM_ROOT / "third_party" / "RoboTwin"
    if candidate.is_dir():
        ROBOTWIN_ROOT = candidate

RESULTS_ROOT = _env_path("RESWAM_RESULTS", str(PACKAGE_ROOT / "results"))
DATA_ROOT = _env_path("RESWAM_DATA", str(PACKAGE_ROOT / "data"))

PROTOCOL_SHORT = PACKAGE_ROOT / "protocol" / "short"
PROTOCOL_LONG = PACKAGE_ROOT / "protocol" / "long"
PROTOCOL_ROBOTWIN = PACKAGE_ROOT / "protocol" / "robotwin"

DATA_SHORT = DATA_ROOT / "short"
DATA_LONG = DATA_ROOT / "long"
DATA_ROBOTWIN = DATA_ROOT / "robotwin"

CKPT_ROOT = (LIGHTWAM_ROOT / "checkpoints" / "lightwam-checkpoints") if LIGHTWAM_ROOT else Path()

CHECKPOINTS = {
    "libero_spatial": CKPT_ROOT
    / "lightwam_libero_spatial"
    / "checkpoints"
    / "weights"
    / "step_055000.pt",
    "libero_object": CKPT_ROOT
    / "lightwam_libero_object"
    / "checkpoints"
    / "weights"
    / "step_012500.pt",
    "libero_goal": CKPT_ROOT
    / "lightwam_libero_goal"
    / "checkpoints"
    / "weights"
    / "step_060000.pt",
    "libero_10": CKPT_ROOT
    / "lightwam_libero_10"
    / "checkpoints"
    / "weights"
    / "step_080000.pt",
    "robotwin": CKPT_ROOT
    / "lightwam_robotwin"
    / "checkpoints"
    / "weights"
    / "step_460000.pt",
}

STATS = {
    "libero_spatial": CKPT_ROOT / "lightwam_libero_spatial" / "dataset_stats.json",
    "libero_object": CKPT_ROOT / "lightwam_libero_object" / "dataset_stats.json",
    "libero_goal": CKPT_ROOT / "lightwam_libero_goal" / "dataset_stats.json",
    "libero_10": CKPT_ROOT / "lightwam_libero_10" / "dataset_stats.json",
    "robotwin": CKPT_ROOT / "lightwam_robotwin" / "dataset_stats.json",
}

CONFIG_YAML = {
    "robotwin": CKPT_ROOT / "lightwam_robotwin" / "config.yaml",
    "libero_10": CKPT_ROOT / "lightwam_libero_10" / "config.yaml",
}


def apply_runtime_env() -> None:
    """Export the env vars official Light-WAM evaluation code expects."""
    if LIGHTWAM_ROOT:
        os.environ.setdefault("LIGHTWAM_PROJECT", str(LIGHTWAM_ROOT))
        os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", str(LIGHTWAM_ROOT / "checkpoints"))
        os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")
        os.environ.setdefault("LIGHTWAM_SKIP_DIT_PRETRAIN", "1")
        ckpt = CHECKPOINTS
        os.environ.setdefault("LIGHTWAM_CKPT_SPATIAL", str(ckpt["libero_spatial"]))
        os.environ.setdefault("LIGHTWAM_CKPT_OBJECT", str(ckpt["libero_object"]))
        os.environ.setdefault("LIGHTWAM_CKPT_GOAL", str(ckpt["libero_goal"]))
        os.environ.setdefault("LIGHTWAM_CKPT_10", str(ckpt["libero_10"]))
        os.environ.setdefault("LIGHTWAM_CKPT", str(ckpt["libero_10"]))
        os.environ.setdefault("LIGHTWAM_DATASET_STATS", str(STATS["libero_10"]))
    if LIBERO_CONFIG:
        os.environ.setdefault("LIBERO_CONFIG_PATH", str(LIBERO_CONFIG))
    elif LIBERO_ROOT:
        os.environ.setdefault("LIBERO_CONFIG_PATH", str(LIBERO_ROOT / ".libero"))
    os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "1"))

    for path in (LIGHTWAM_ROOT, LIGHTWAM_ROOT / "src" if LIGHTWAM_ROOT else None, LIBERO_ROOT):
        if path and path.exists():
            value = str(path)
            if value not in sys.path:
                sys.path.insert(0, value)


def put_robotwin_on_path() -> Path:
    """RoboTwin eval imports ``eval_policy`` from its own tree."""
    apply_runtime_env()
    rt = ROBOTWIN_ROOT
    if not rt or not rt.is_dir():
        raise FileNotFoundError(
            "ROBOTWIN_ROOT is not set or missing. Clone official RoboTwin and export ROBOTWIN_ROOT."
        )
    for extra in (rt, rt / "script", rt / "policy", rt / "description" / "utils"):
        value = str(extra)
        if extra.exists() and value not in sys.path:
            sys.path.insert(0, value)
    return rt
