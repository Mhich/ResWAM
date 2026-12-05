#!/usr/bin/env python3
"""Random orthonormal controls matched to joint U64 ambient space."""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

import numpy as np

from lightwam.short.config import AMBIENT_DIM, RANDOM_BASIS_SEED, RANK_K


def make_random_joint_basis(
    *,
    ambient: int = AMBIENT_DIM,
    rank: int = RANK_K,
    seed: int = RANDOM_BASIS_SEED,
) -> np.ndarray:
    """Sample Gaussian [rank, ambient] then QR → orthonormal rows (same as joint U64)."""
    rng = np.random.default_rng(int(seed))
    mat = rng.standard_normal((int(ambient), int(rank)))
    q, _ = np.linalg.qr(mat, mode="reduced")
    # rows of Vt-style basis
    vt = q.T.astype(np.float64)
    # Orthonormalize numerically
    norms = np.linalg.norm(vt, axis=1, keepdims=True)
    vt = vt / np.maximum(norms, 1e-12)
    return vt


def make_random_basis_bank(seeds: list[int]) -> dict[int, np.ndarray]:
    return {int(s): make_random_joint_basis(seed=int(s)) for s in seeds}
