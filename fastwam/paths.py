"""External paths for the Fast-WAM ResWAM package.

Machine-specific locations come from environment variables. Official Fast-WAM,
LIBERO, and RoboTwin checkouts are not inside this repository.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent


def ensure_sys_path() -> Path:
    """Put the repo root on sys.path so ``import fastwam`` works."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return REPO_ROOT


ensure_sys_path()


def _env_path(name: str, default: str | None = None) -> Path | None:
    raw = str(os.environ.get(name, default or "")).strip()
    if not raw:
        return None
    return Path(raw).expanduser()


FASTWAM_ROOT = _env_path("FASTWAM_ROOT")
LIBERO_ROOT = _env_path("LIBERO_ROOT")
LIBERO_CONFIG = _env_path("LIBERO_CONFIG_PATH")
ROBOTWIN_ROOT = _env_path("ROBOTWIN_ROOT")
ROBOTWIN_ASSETS = _env_path("ROBOTWIN_ASSETS")

RESULTS_ROOT = _env_path("RESWAM_RESULTS", str(PACKAGE_ROOT / "results"))
DATA_ROOT = _env_path("RESWAM_DATA", str(PACKAGE_ROOT / "data"))

PROTOCOL_SHORT = PACKAGE_ROOT / "protocol" / "short"
PROTOCOL_LONG = PACKAGE_ROOT / "protocol" / "long"
PROTOCOL_ROBOTWIN = PACKAGE_ROOT / "protocol" / "robotwin"

CKPT_DIR = _env_path("FASTWAM_CKPT_DIR")
if CKPT_DIR is None and FASTWAM_ROOT is not None:
    candidate = FASTWAM_ROOT / "checkpoints" / "fastwam_release"
    if candidate.is_dir():
        CKPT_DIR = candidate

# Official release filenames. Override the directory, not these names.
_CKPT_NAMES = {
    "libero": "libero_uncond_2cam224.pt",
    "robotwin": "robotwin_uncond_3cam_384.pt",
}
_STATS_NAMES = {
    "libero": "libero_uncond_2cam224_dataset_stats.json",
    "robotwin": "robotwin_uncond_3cam_384_dataset_stats.json",
}


def _ckpt(suite: str) -> Path | None:
    if CKPT_DIR is None:
        return None
    return CKPT_DIR / _CKPT_NAMES[suite]


def _stats(suite: str) -> Path | None:
    if CKPT_DIR is None:
        return None
    return CKPT_DIR / _STATS_NAMES[suite]


CHECKPOINTS = {
    "libero": _ckpt("libero"),
    "libero_short": _ckpt("libero"),
    "libero_long": _ckpt("libero"),
    "robotwin": _ckpt("robotwin"),
}
STATS = {
    "libero": _stats("libero"),
    "libero_short": _stats("libero"),
    "libero_long": _stats("libero"),
    "robotwin": _stats("robotwin"),
}


def apply_runtime_env() -> None:
    """Put official checkouts on ``sys.path`` and export paths they expect."""
    if FASTWAM_ROOT is not None:
        os.environ.setdefault("FASTWAM_ROOT", str(FASTWAM_ROOT))
        os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", str(FASTWAM_ROOT / "checkpoints"))
        os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")
    if LIBERO_CONFIG is not None:
        os.environ.setdefault("LIBERO_CONFIG_PATH", str(LIBERO_CONFIG))
    elif LIBERO_ROOT is not None:
        os.environ.setdefault("LIBERO_CONFIG_PATH", str(LIBERO_ROOT / ".libero"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "1"))

    extras = [
        FASTWAM_ROOT,
        FASTWAM_ROOT / "src" if FASTWAM_ROOT is not None else None,
        FASTWAM_ROOT / "experiments" / "libero" if FASTWAM_ROOT is not None else None,
        LIBERO_ROOT,
        ROBOTWIN_ROOT,
    ]
    for path in extras:
        if path is not None and path.exists():
            value = str(path)
            if value not in sys.path:
                sys.path.insert(0, value)


def require_fastwam_root() -> Path:
    apply_runtime_env()
    if FASTWAM_ROOT is None or not FASTWAM_ROOT.is_dir():
        raise FileNotFoundError(
            "FASTWAM_ROOT is not set or missing. Clone https://github.com/yuantianyuan01/FastWAM "
            "and export FASTWAM_ROOT."
        )
    return FASTWAM_ROOT


def checkpoint_for(suite: str) -> Path:
    key = "robotwin" if suite == "robotwin" else "libero"
    path = CHECKPOINTS[key]
    if path is None or not path.is_file():
        raise FileNotFoundError(
            f"Missing official checkpoint for {suite}: {path or _CKPT_NAMES[key]}. "
            "Download yuanty/fastwam into FASTWAM_CKPT_DIR "
            "(default: $FASTWAM_ROOT/checkpoints/fastwam_release)."
        )
    return path


def stats_for(suite: str) -> Path:
    key = "robotwin" if suite == "robotwin" else "libero"
    path = STATS[key]
    if path is None or not path.is_file():
        raise FileNotFoundError(
            f"Missing dataset_stats for {suite}: {path or _STATS_NAMES[key]}."
        )
    return path
