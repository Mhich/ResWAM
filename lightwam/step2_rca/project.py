"""Residual projection and privileged repair (Step 2e–2f).

Residual convention:
  ΔZ = Z^a - Z^c
  repair (attack side):  Z^a - P(ΔZ)  ==  Z^a + P(Z^c - Z^a)
  inject (clean side):   Z^c + P(ΔZ)

U64 is the frozen uncentered SVD basis Vt[:k] on concat(H*).
"""

from __future__ import annotations
from typing import Dict, Mapping, Sequence

import numpy as np
import torch

from lightwam.constants import AMBIENT_DIM, HORIZON, LEVELS, RANK_K
from lightwam.hook.pooled_states import decode_from_pooled, merge_pooled
from lightwam.short.config import H_STAR, U64_PATH
from lightwam.step2_rca.residual_svd import concat_states, project_residual, split_states


def load_u64(path=None) -> np.ndarray:
    payload = np.load(path or U64_PATH)
    vt = np.asarray(payload["Vt"], dtype=np.float64)
    if vt.ndim != 2:
        raise RuntimeError(f"U basis must be 2-D, got {vt.shape}")
    return vt


def to_numpy_pooled(pooled: Mapping[int, torch.Tensor]) -> Dict[int, np.ndarray]:
    return {int(k): v.detach().to(dtype=torch.float32).cpu().numpy() for k, v in pooled.items()}


def to_torch_pooled(
    pooled: Mapping[int, np.ndarray],
    *,
    device,
    dtype,
) -> Dict[int, torch.Tensor]:
    return {int(k): torch.as_tensor(v, device=device, dtype=dtype) for k, v in pooled.items()}


def joint_delta(
    pooled_adv: Mapping[int, np.ndarray],
    pooled_clean: Mapping[int, np.ndarray],
    levels: Sequence[int] = H_STAR,
) -> np.ndarray:
    """ΔZ = Z^a - Z^c on selected levels (flattened concat)."""
    return concat_states(pooled_adv, levels) - concat_states(pooled_clean, levels)


def project_delta(delta: np.ndarray, vt: np.ndarray, rank: int = RANK_K) -> np.ndarray:
    return project_residual(delta, vt, rank)


def apply_state_patch(
    expert,
    pooled_adv: Mapping[int, torch.Tensor],
    pooled_clean: Mapping[int, torch.Tensor],
    subset: Sequence[int],
) -> torch.Tensor:
    """Replace full pooled tensors for layers in subset (attack → clean). Step 1a."""
    mixed = merge_pooled(
        pooled_adv, {int(layer): pooled_clean[int(layer)] for layer in subset}
    )
    return decode_from_pooled(expert, mixed, action_horizon=HORIZON)


def apply_residual_op(
    expert,
    pooled_base: Mapping[int, torch.Tensor],
    *,
    levels: Sequence[int],
    delta_joint: np.ndarray,
    sign: float,
) -> torch.Tensor:
    """Z_base + sign * split(delta_joint) on selected levels (full residual, no projection)."""
    device = next(iter(pooled_base.values())).device
    dtype = next(iter(pooled_base.values())).dtype
    base_np = to_numpy_pooled(pooled_base)
    patched = split_states(
        concat_states(base_np, levels) + float(sign) * np.asarray(delta_joint, dtype=np.float64),
        {layer: base_np[int(layer)] for layer in levels},
        levels,
    )
    mixed = merge_pooled(pooled_base, to_torch_pooled(patched, device=device, dtype=dtype))
    return decode_from_pooled(expert, mixed, action_horizon=HORIZON)


def apply_projected_op(
    expert,
    pooled_base: Mapping[int, torch.Tensor],
    *,
    levels: Sequence[int],
    delta_joint: np.ndarray,
    vt: np.ndarray,
    rank: int,
    sign: float,
) -> torch.Tensor:
    """Z_base + sign * P_U(delta_joint)."""
    proj = project_delta(delta_joint, vt, rank)
    return apply_residual_op(
        expert, pooled_base, levels=levels, delta_joint=proj, sign=sign
    )


def repair_u64(
    expert,
    pooled_adv: Mapping[int, torch.Tensor],
    pooled_clean: Mapping[int, torch.Tensor],
    vt: np.ndarray,
    *,
    levels: Sequence[int] = H_STAR,
    rank: int = RANK_K,
) -> torch.Tensor:
    """Attack-side repair: Z^a - P(Z^a - Z^c)."""
    delta = joint_delta(to_numpy_pooled(pooled_adv), to_numpy_pooled(pooled_clean), levels)
    return apply_projected_op(
        expert, pooled_adv, levels=levels, delta_joint=delta, vt=vt, rank=rank, sign=-1.0
    )


def inject_u64(
    expert,
    pooled_adv: Mapping[int, torch.Tensor],
    pooled_clean: Mapping[int, torch.Tensor],
    vt: np.ndarray,
    *,
    levels: Sequence[int] = H_STAR,
    rank: int = RANK_K,
) -> torch.Tensor:
    """Clean-side injection: Z^c + P(Z^a - Z^c)."""
    delta = joint_delta(to_numpy_pooled(pooled_adv), to_numpy_pooled(pooled_clean), levels)
    return apply_projected_op(
        expert, pooled_clean, levels=levels, delta_joint=delta, vt=vt, rank=rank, sign=+1.0
    )


def repair_full(
    expert,
    pooled_adv: Mapping[int, torch.Tensor],
    pooled_clean: Mapping[int, torch.Tensor],
    *,
    levels: Sequence[int] = H_STAR,
) -> torch.Tensor:
    delta = joint_delta(to_numpy_pooled(pooled_adv), to_numpy_pooled(pooled_clean), levels)
    return apply_residual_op(
        expert, pooled_adv, levels=levels, delta_joint=delta, sign=-1.0
    )


def inject_full(
    expert,
    pooled_adv: Mapping[int, torch.Tensor],
    pooled_clean: Mapping[int, torch.Tensor],
    *,
    levels: Sequence[int] = H_STAR,
) -> torch.Tensor:
    delta = joint_delta(to_numpy_pooled(pooled_adv), to_numpy_pooled(pooled_clean), levels)
    return apply_residual_op(
        expert, pooled_clean, levels=levels, delta_joint=delta, sign=+1.0
    )


def residual_norms(
    pooled_adv: Mapping[int, np.ndarray],
    pooled_clean: Mapping[int, np.ndarray],
    vt: np.ndarray,
    *,
    levels: Sequence[int] = H_STAR,
    rank: int = RANK_K,
) -> Dict[str, float]:
    delta = joint_delta(pooled_adv, pooled_clean, levels)
    proj = project_delta(delta, vt, rank)
    return {
        "residual_norm": float(np.linalg.norm(delta)),
        "projected_residual_norm": float(np.linalg.norm(proj)),
    }
