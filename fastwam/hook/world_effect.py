"""world_effect on the MoT video value cache.

For every layer, average the cached video *values* over tokens that action
queries can see. Keys are not part of the readout. The joint state at a
block (S18) is the concatenation of those per-layer vectors.

A change of the mean is realized by adding the same vector to every visible
value token (minimum-norm lift). Invisible tokens stay put.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from fastwam.constants import AMBIENT_DIM, PER_LAYER_DIM, S18_LAYERS


def visible_from_mask(mask: np.ndarray, video_seq_len: int) -> np.ndarray:
    """Video positions that action rows of the joint mask can attend."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
        raise ValueError(f"attention mask must be square, got {mask.shape}")
    video_seq_len = int(video_seq_len)
    if video_seq_len <= 0 or video_seq_len >= mask.shape[0]:
        raise ValueError(f"video_seq_len {video_seq_len} outside mask {mask.shape}")
    action_rows = np.asarray(mask[video_seq_len:, :video_seq_len], dtype=bool)
    if action_rows.shape[0] < 1:
        raise ValueError("attention mask has no action rows")
    visible = action_rows.any(axis=0)
    shared = np.logical_or(action_rows, np.logical_not(visible)[None, :])
    # every action query must share the same video visibility
    if not bool(np.all(action_rows == visible[None, :])):
        raise RuntimeError(
            "action queries do not share one video visibility pattern; "
            "a single world_effect readout is not defined"
        )
    del shared
    if not bool(visible.any()):
        raise RuntimeError("the action branch cannot see any video token")
    return visible


def _as_tokens(layer: np.ndarray) -> np.ndarray:
    tensor = np.asarray(layer, dtype=np.float64)
    if tensor.ndim == 3:
        if tensor.shape[0] != 1:
            raise ValueError(f"expected value cache [1, S, D], got {tensor.shape}")
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise ValueError(f"expected value cache [S, D], got {tensor.shape}")
    return tensor


def world_effect_from_values(
    values: Sequence[np.ndarray],
    visible: np.ndarray,
    *,
    layers: Sequence[int] | None = None,
) -> np.ndarray:
    """Return ``[n_layers, D]`` means of visible video values.

    ``layers`` selects a subset (for example S18). ``None`` keeps every layer
    in ``values``, in order.
    """
    visible = np.asarray(visible, dtype=bool).reshape(-1)
    if int(visible.sum()) <= 0:
        raise ValueError("world_effect needs at least one action-visible token")
    indices = range(len(values)) if layers is None else [int(i) for i in layers]
    rows = []
    for index in indices:
        if index < 0 or index >= len(values):
            raise IndexError(f"layer {index} outside cache depth {len(values)}")
        tokens = _as_tokens(values[index])
        if tokens.shape[0] != visible.shape[0]:
            raise ValueError(
                f"layer {index} length {tokens.shape[0]} != visible {visible.shape[0]}"
            )
        if tokens.shape[1] != PER_LAYER_DIM and layers is S18_LAYERS:
            # Still accept the cache width; the frozen basis checks PER_LAYER_DIM later.
            pass
        rows.append(tokens[visible].mean(axis=0))
    stacked = np.stack(rows, axis=0)
    if not np.isfinite(stacked).all():
        raise ValueError("world_effect contains NaN or Inf")
    return stacked


def concat_world_effect(
    per_layer: np.ndarray,
    *,
    expected_dim: int | None = None,
) -> np.ndarray:
    """Flatten ``[L, D]`` into the joint ambient vector."""
    array = np.asarray(per_layer, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"per-layer world_effect must be [L, D], got {array.shape}")
    flat = array.reshape(-1)
    if expected_dim is not None and flat.size != int(expected_dim):
        raise ValueError(f"concat size {flat.size} != expected {expected_dim}")
    return flat


def s18_vector(values: Sequence[np.ndarray], visible: np.ndarray) -> np.ndarray:
    """Joint world_effect at the frozen S18 block. Shape ``[AMBIENT_DIM]``."""
    per_layer = world_effect_from_values(values, visible, layers=S18_LAYERS)
    return concat_world_effect(per_layer, expected_dim=AMBIENT_DIM)


def split_world_effect(
    vector: np.ndarray,
    n_layers: int,
    dim: int = PER_LAYER_DIM,
) -> np.ndarray:
    """Inverse of ``concat_world_effect``. Returns ``[L, D]``."""
    flat = np.asarray(vector, dtype=np.float64).reshape(-1)
    if flat.size != int(n_layers) * int(dim):
        raise ValueError(
            f"cannot split {flat.size} into {n_layers} x {dim}"
        )
    return flat.reshape(int(n_layers), int(dim))


def lift_mean_delta(delta: np.ndarray, visible: np.ndarray, n_tokens: int) -> np.ndarray:
    """Token addend that changes the visible mean by ``delta`` and is zero elsewhere.

    For an equal-weight mean this addend is ``delta`` itself on visible tokens.
    """
    delta = np.asarray(delta, dtype=np.float64).reshape(-1)
    visible = np.asarray(visible, dtype=bool).reshape(-1)
    if visible.shape[0] != int(n_tokens):
        raise ValueError(f"visible length {visible.shape[0]} != n_tokens {n_tokens}")
    if int(visible.sum()) <= 0:
        raise ValueError("cannot lift onto an empty visible set")
    out = np.zeros((int(n_tokens), delta.size), dtype=np.float64)
    out[visible] = delta
    return out


def apply_mean_deltas(
    values: Sequence[np.ndarray],
    visible: np.ndarray,
    deltas: Mapping[int, np.ndarray],
) -> list[np.ndarray]:
    """Return a new value list with per-layer mean shifts added on visible tokens."""
    visible = np.asarray(visible, dtype=bool).reshape(-1)
    out: list[np.ndarray] = []
    for index, layer in enumerate(values):
        tokens = _as_tokens(layer).copy()
        if index in deltas or int(index) in deltas:
            delta = np.asarray(deltas.get(index, deltas.get(int(index))), dtype=np.float64).reshape(-1)
            if delta.size != tokens.shape[1]:
                raise ValueError(
                    f"delta dim {delta.size} != value dim {tokens.shape[1]} at layer {index}"
                )
            tokens[visible] = tokens[visible] + delta
        out.append(tokens)
    return out


def replace_layer_values(
    values: Sequence[np.ndarray],
    source: Sequence[np.ndarray],
    layers: Sequence[int],
) -> list[np.ndarray]:
    """Copy selected layers' values from ``source``. Other layers stay."""
    if len(values) != len(source):
        raise ValueError(f"cache depth {len(values)} != {len(source)}")
    chosen = {int(i) for i in layers}
    out = []
    for index, (dst, src) in enumerate(zip(values, source)):
        out.append(_as_tokens(src).copy() if index in chosen else _as_tokens(dst).copy())
    return out
