"""``full_z`` is the action-condition the action head reads.

Shape ``[N, hidden]``, before proprio is appended. The U arm edits a fixed
token support of this tensor. The full_z arm replaces the whole tensor.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def as_tokens(full_z: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    """Return ``[N, D]`` tokens and the leading batch shape, if any."""
    array = np.asarray(full_z, dtype=np.float64)
    if array.ndim == 2:
        return array, ()
    if array.ndim == 3:
        if int(array.shape[0]) != 1:
            raise ValueError(f"full_z batch must be 1, got {array.shape}")
        return array[0], (1,)
    raise ValueError(f"full_z must be [N, D] or [1, N, D], got {array.shape}")


def restore_batch(tokens: np.ndarray, lead: tuple[int, ...]) -> np.ndarray:
    if lead == (1,):
        return tokens.reshape(1, *tokens.shape)
    return tokens


def support_residual(full_z: np.ndarray, support: Sequence[int]) -> np.ndarray:
    """Flatten ``full_z[support]`` in the stored token order."""
    tokens, _ = as_tokens(full_z)
    index = np.asarray(list(support), dtype=np.int64)
    if index.size == 0:
        raise ValueError("support is empty")
    if int(index.max()) >= int(tokens.shape[0]) or int(index.min()) < 0:
        raise ValueError(f"support {index.min()}..{index.max()} outside {tokens.shape[0]} tokens")
    return tokens[index].reshape(-1)


def write_support(full_z: np.ndarray, support: Sequence[int], values: np.ndarray) -> np.ndarray:
    """Write a flattened support vector back into a copy of ``full_z``."""
    tokens, lead = as_tokens(full_z)
    index = np.asarray(list(support), dtype=np.int64)
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    expected = int(index.size * tokens.shape[1])
    if flat.size != expected:
        raise ValueError(f"support write {flat.size} != {expected}")
    out = tokens.copy()
    out[index] = flat.reshape(index.size, tokens.shape[1])
    return restore_batch(out, lead)


def replace_full_z(full_z_attack: np.ndarray, full_z_clean: np.ndarray) -> np.ndarray:
    """Identity replacement: the action head reads the clean tensor."""
    clean, _ = as_tokens(full_z_clean)
    _, lead = as_tokens(full_z_attack)
    return restore_batch(clean.copy(), lead)


def decoder_input(full_z: np.ndarray) -> np.ndarray:
    """The action head's visual input is ``full_z`` itself.

    Proprio is appended by the runtime after this tensor is fixed. No other
    world latent is read.
    """
    tokens, lead = as_tokens(full_z)
    return restore_batch(np.array(tokens, copy=True), lead)
