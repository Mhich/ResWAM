"""Uncentered residual SVD and rank-r oracle projection.

Correction subspace must contain the origin: do not center the residual matrix.
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

from typing import Sequence

import numpy as np

from lightwam.constants import LEVELS, RANK_CANDIDATES, RANK_ETA_MARGIN


def concat_states(pooled: dict[int, np.ndarray], levels: Sequence[int] = LEVELS) -> np.ndarray:
    parts = [np.asarray(pooled[int(layer)], dtype=np.float64).reshape(-1) for layer in levels]
    return np.concatenate(parts, axis=0)


def split_states(vector: np.ndarray, template: dict[int, np.ndarray], levels: Sequence[int] = LEVELS) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    offset = 0
    for layer in levels:
        shape = np.asarray(template[int(layer)]).shape
        n = int(np.prod(shape))
        out[int(layer)] = vector[offset : offset + n].reshape(shape)
        offset += n
    if offset != int(np.asarray(vector).size):
        raise ValueError(f"split length {offset} != vector {vector.size}")
    return out


def residual_matrix(rows: Sequence[dict[str, np.ndarray]], levels: Sequence[int] = LEVELS) -> np.ndarray:
    residuals = []
    for row in rows:
        clean = concat_states({layer: row[f"s_clean_{layer}"] for layer in levels}, levels)
        adv = concat_states({layer: row[f"s_adv_{layer}"] for layer in levels}, levels)
        residuals.append(clean - adv)
    return np.stack(residuals, axis=0)


def uncentered_svd(delta: np.ndarray) -> dict[str, np.ndarray]:
    if delta.ndim != 2 or delta.shape[0] < 1:
        raise ValueError(f"residual matrix must be [N, D], got {delta.shape}")
    u, s, vt = np.linalg.svd(delta, full_matrices=False)
    return {"U": u, "S": s, "Vt": vt}


def project_residual(delta: np.ndarray, vt: np.ndarray, rank: int) -> np.ndarray:
    r = min(int(rank), int(vt.shape[0]), int(delta.shape[-1]))
    basis = vt[:r]
    if delta.ndim == 1:
        return basis.T @ (basis @ delta)
    return delta @ basis.T @ basis


def residual_energy(delta: np.ndarray, vt: np.ndarray, rank: int) -> float:
    proj = project_residual(delta, vt, rank)
    num = float(np.sum(proj * proj))
    den = float(np.sum(delta * delta))
    return num / den if den > 0 else 0.0


def ranks_for_samples(n_samples: int, dim: int) -> tuple[int, ...]:
    cap = min(n_samples, dim)
    return tuple(r for r in RANK_CANDIDATES if r <= cap)


def closed_loop_rank_candidates(
    table: dict,
    *,
    margin: float = RANK_ETA_MARGIN,
    fallback: tuple[int, ...] = (),
) -> tuple[int, ...]:
    """At most two finite ranks whose offline η is near the best.

    Rank is not frozen here. Closed-loop SR later picks the smallest of these
    that recovers the calibration tasks, else the higher-SR / higher-rank one.
    """
    rows = []
    for label, stats in table.items():
        if label == "full":
            continue
        eta = stats.get("eta")
        if eta is None:
            continue
        eta = float(eta)
        if not np.isfinite(eta):
            continue
        rows.append((int(stats["rank"]), eta))
    if not rows:
        extra = tuple(int(r) for r in fallback)
        if extra:
            return extra[:2]
        raise RuntimeError("stage 5 table has no finite-rank oracles")
    best_eta = max(eta for _, eta in rows)
    good = [rank for rank, eta in rows if eta >= best_eta - float(margin)]
    if not good:
        good = [max(rows, key=lambda item: item[1])[0]]
    chosen = [min(good)]
    largest = max(good)
    if largest != chosen[0]:
        chosen.append(largest)
    return tuple(chosen)
