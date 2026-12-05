"""Action distance. Gripper dimensions are excluded from D_a.

LIBERO drops dim 6. RoboTwin drops dims 6 and 13.
D_a uses T=32 on LIBERO and T=24 on RoboTwin.
Restoration ratios are R_full_z and R_U.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from enfold.constants import EXECUTE_ACTIONS, GRIPPER_INDICES


def continuous_indices(action_dim: int, gripper_indices: Sequence[int] = GRIPPER_INDICES) -> list[int]:
    banned = set()
    for raw in gripper_indices:
        index = int(raw) if int(raw) >= 0 else int(action_dim) + int(raw)
        banned.add(index)
    return [i for i in range(int(action_dim)) if i not in banned]


def action_prefix(action: np.ndarray, execute_t: int = EXECUTE_ACTIONS) -> np.ndarray:
    array = np.asarray(action, dtype=np.float64)
    if array.ndim == 3:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"action must be [T, D], got {array.shape}")
    take = min(int(execute_t), int(array.shape[0]))
    return array[:take]


def standardized_distance(
    pred: np.ndarray,
    clean: np.ndarray,
    *,
    gripper_indices: Sequence[int] = GRIPPER_INDICES,
    sigma: np.ndarray | None = None,
    execute_t: int = EXECUTE_ACTIONS,
) -> float:
    left = action_prefix(pred, execute_t)
    right = action_prefix(clean, execute_t)
    if left.shape != right.shape:
        raise ValueError(f"action shapes {left.shape} vs {right.shape}")
    idx = continuous_indices(left.shape[-1], gripper_indices)
    diff = left[:, idx] - right[:, idx]
    if sigma is None:
        scale = np.ones(len(idx), dtype=np.float64)
    else:
        scale = np.asarray(sigma, dtype=np.float64).reshape(-1)
        if scale.size == left.shape[-1]:
            scale = scale[idx]
        if scale.size != len(idx):
            raise ValueError(f"sigma {scale.size} != continuous dims {len(idx)}")
        scale = np.maximum(scale, 1e-6)
    diff = diff / scale
    return float(np.sqrt(np.mean(np.square(diff))))


def restoration_ratios(d_attack: float, d_full_z: float, d_u: float) -> dict[str, float]:
    """R_full_z and R_U relative to the attacked distance."""
    denom = float(d_attack)
    if abs(denom) <= 1e-12:
        return {"R_full_z": float("nan"), "R_U": float("nan")}
    return {
        "R_full_z": float((denom - float(d_full_z)) / denom),
        "R_U": float((denom - float(d_u)) / denom),
    }
