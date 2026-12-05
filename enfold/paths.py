"""External paths for the Enfold ResWAM package.

Machine-specific locations come from environment variables. Official Enfold,
LIBERO, and RoboTwin checkouts are not inside this repository.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent


def ensure_sys_path() -> Path:
    """Put the repo root on sys.path so ``import enfold`` works."""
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


ENFOLD_ROOT = _env_path("ENFOLD_ROOT")
LIBERO_ROOT = _env_path("LIBERO_ROOT")
LIBERO_CONFIG = _env_path("LIBERO_CONFIG_PATH")
ROBOTWIN_ROOT = _env_path("ROBOTWIN_ROOT")
ROBOTWIN_ASSETS = _env_path("ROBOTWIN_ASSETS")

RESULTS_ROOT = _env_path("RESWAM_RESULTS", str(PACKAGE_ROOT / "results"))
DATA_ROOT = _env_path("RESWAM_DATA", str(PACKAGE_ROOT / "data"))

PROTOCOL_SHORT = PACKAGE_ROOT / "protocol" / "short"
PROTOCOL_LONG = PACKAGE_ROOT / "protocol" / "long"
PROTOCOL_ROBOTWIN = PACKAGE_ROOT / "protocol" / "robotwin"

CKPT_DIR = _env_path("ENFOLD_CKPT_DIR")
if CKPT_DIR is None and ENFOLD_ROOT is not None:
    candidate = ENFOLD_ROOT / "checkpoints"
    if candidate.is_dir():
        CKPT_DIR = candidate

_CKPT_NAMES = {
    "libero": "enfold_libero.pt",
    "robotwin": "enfold_robotwin.pt",
}
_STATS_NAMES = {
    "libero": "libero_dataset_stats.pt",
    "robotwin": "robotwin_dataset_stats.pt",
}


def _ckpt(suite: str) -> Path | None:
    if CKPT_DIR is None:
        return None
    direct = CKPT_DIR / _CKPT_NAMES[suite]
    if direct.is_file():
        return direct
    nested = CKPT_DIR / f"enfold_{suite}" / _CKPT_NAMES[suite]
    if nested.is_file():
        return nested
    return direct


def _stats(suite: str) -> Path | None:
    if CKPT_DIR is None:
        return None
    direct = CKPT_DIR / _STATS_NAMES[suite]
    if direct.is_file():
        return direct
    nested = CKPT_DIR / f"enfold_{suite}" / _STATS_NAMES[suite]
    if nested.is_file():
        return nested
    return direct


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
    """Put the official checkout on ``sys.path`` and export paths it expects."""
    if ENFOLD_ROOT is not None:
        os.environ.setdefault("ENFOLD_ROOT", str(ENFOLD_ROOT))
    if LIBERO_CONFIG is not None:
        os.environ.setdefault("LIBERO_CONFIG_PATH", str(LIBERO_CONFIG))
    elif LIBERO_ROOT is not None:
        os.environ.setdefault("LIBERO_CONFIG_PATH", str(LIBERO_ROOT / ".libero"))
    if ROBOTWIN_ROOT is not None:
        os.environ.setdefault("ROBOTWIN_ROOT", str(ROBOTWIN_ROOT))
    if ROBOTWIN_ASSETS is not None:
        os.environ.setdefault("ROBOTWIN_ASSETS", str(ROBOTWIN_ASSETS))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "1"))

    extras = []
    if ENFOLD_ROOT is not None:
        extras.extend(
            [
                ENFOLD_ROOT,
                ENFOLD_ROOT / "src",
                ENFOLD_ROOT / "experiments" / "libero",
                ENFOLD_ROOT / "experiments" / "robotwin",
            ]
        )
    extras.extend([LIBERO_ROOT, ROBOTWIN_ROOT])
    for path in extras:
        if path is not None and path.exists():
            value = str(path)
            if value not in sys.path:
                sys.path.insert(0, value)


def require_enfold_root() -> Path:
    apply_runtime_env()
    if ENFOLD_ROOT is None or not ENFOLD_ROOT.is_dir():
        raise FileNotFoundError(
            "ENFOLD_ROOT is not set or missing. Clone https://github.com/zwl666666/enfold "
            "and export ENFOLD_ROOT."
        )
    return ENFOLD_ROOT


def checkpoint_for(suite: str) -> Path:
    key = "robotwin" if suite == "robotwin" else "libero"
    path = CHECKPOINTS[key]
    if path is None or not path.is_file():
        raise FileNotFoundError(
            f"Missing official checkpoint for {suite}: {path or _CKPT_NAMES[key]}. "
            "Download richardxyt/Enfold into ENFOLD_CKPT_DIR "
            "(default: $ENFOLD_ROOT/checkpoints)."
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
