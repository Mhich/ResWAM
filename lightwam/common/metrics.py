"""Frozen action distance and the discovery attack objective."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from lightwam.common.io import project_action_chunk, standardized_action_distance
from lightwam.short.config import ACTION_SCALE_PATH, GRIPPER_INDEX, LEVELS, REG_EPS


def load_action_scale(path: Path | None = None) -> dict[str, np.ndarray]:
    payload = json.loads(Path(path or ACTION_SCALE_PATH).read_text())
    scale = payload["action_scale"]
    return {
        "continuous": np.asarray(scale["continuous_indices"], dtype=np.int64),
        "sigma": np.asarray(scale["sigma"], dtype=np.float64),
        "gripper_index": int(scale["gripper_index"]),
    }


def execution_action(raw: Any, processor: Any) -> np.ndarray:
    from lightwam.hook.paired_attack import _load_dependencies

    helpers, _ = _load_dependencies()
    tensor = raw if torch.is_tensor(raw) else torch.as_tensor(raw)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    return np.asarray(helpers._to_execution_action(tensor, processor), dtype=np.float64)


def action_distance(pred_env: np.ndarray, clean_env: np.ndarray, bank: Mapping[str, np.ndarray]) -> float:
    left = project_action_chunk(pred_env)
    right = project_action_chunk(clean_env)
    return float(
        standardized_action_distance(
            left,
            right,
            continuous_indices=bank["continuous"],
            sigma=bank["sigma"],
        )
    )


def attack_objective(raw: torch.Tensor, clean_raw: torch.Tensor, *, gripper_index: int = GRIPPER_INDEX) -> torch.Tensor:
    pred = raw if raw.ndim == 3 else raw.unsqueeze(0)
    target = clean_raw.detach()
    if target.ndim == 2:
        target = target.unsqueeze(0)
    target = target.to(device=pred.device, dtype=pred.dtype)
    action_dim = int(pred.shape[-1])
    grip = int(gripper_index) if gripper_index >= 0 else action_dim + int(gripper_index)
    continuous = [index for index in range(action_dim) if index != grip]
    return torch.mean(torch.square(pred[..., continuous] - target[..., continuous]))


def pooled_attack_gradients(
    expert: Any,
    pooled_adv: Mapping[int, torch.Tensor],
    clean_raw: torch.Tensor,
    *,
    action_horizon: int,
) -> dict[int, np.ndarray]:
    from lightwam.hook.pooled_states import decode_from_pooled

    tensors = {
        int(layer): pooled_adv[layer].detach().clone().requires_grad_(True) for layer in LEVELS
    }
    action = decode_from_pooled(expert, tensors, action_horizon=int(action_horizon))
    loss = attack_objective(action, clean_raw)
    grads = torch.autograd.grad(loss, [tensors[layer] for layer in LEVELS], allow_unused=False)
    out: dict[int, np.ndarray] = {}
    for layer, grad in zip(LEVELS, grads):
        if grad is None or not torch.isfinite(grad).all():
            raise RuntimeError(f"non-finite attack gradient at s_{layer}")
        out[int(layer)] = grad.detach().to(dtype=torch.float32).cpu().numpy()
    return out


def contribution(
    grad: np.ndarray,
    s_adv: np.ndarray,
    s_clean: np.ndarray,
) -> float:
    delta = np.asarray(s_adv, dtype=np.float64).reshape(-1) - np.asarray(s_clean, dtype=np.float64).reshape(-1)
    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    return float(np.dot(g, delta))


def relative_mse(pred: torch.Tensor, target: torch.Tensor, *, eps: float = REG_EPS) -> torch.Tensor:
    denom = torch.sum(target * target) + float(eps)
    return torch.sum((pred - target) ** 2) / denom


def identity_relative(pred_residual: torch.Tensor, clean: torch.Tensor, *, eps: float = REG_EPS) -> torch.Tensor:
    return torch.sum(pred_residual * pred_residual) / (torch.sum(clean * clean) + float(eps))


def all_subsets(levels: Sequence[int] = LEVELS) -> tuple[tuple[int, ...], ...]:
    items = tuple(int(x) for x in levels)
    out = []
    n = len(items)
    for mask in range(1, 1 << n):
        out.append(tuple(items[i] for i in range(n) if mask & (1 << i)))
    return tuple(out)
