#!/usr/bin/env python3
"""Offline checks: world_effect shape, U512 hashes, removal formula, gripper dims."""

from __future__ import annotations

import sys

import numpy as np

from fastwam.common.metrics import continuous_indices, standardized_distance
from fastwam.constants import AMBIENT_DIM, PER_LAYER_DIM, RANK_K, S18_LAYERS
from fastwam.hook.world_effect import s18_vector, visible_from_mask
from fastwam.paths import PROTOCOL_LONG, PROTOCOL_ROBOTWIN, PROTOCOL_SHORT, ensure_sys_path
from fastwam.step2_rca.basis import file_sha256, inject_joint, load_u512, repair_joint

ensure_sys_path()


def main() -> int:
    n_tokens = 6
    dim = PER_LAYER_DIM
    rng = np.random.default_rng(0)
    values = [rng.normal(size=(1, n_tokens, dim)) for _ in range(30)]
    mask = np.zeros((n_tokens + 2, n_tokens + 2), dtype=bool)
    mask[n_tokens:, :3] = True
    visible = visible_from_mask(mask, n_tokens)
    joint = s18_vector(values, visible)
    if joint.shape != (AMBIENT_DIM,):
        raise SystemExit(f"ambient {joint.shape}")
    if len(S18_LAYERS) != 18 or AMBIENT_DIM == 3072:
        raise SystemExit("ambient must be the S18 concatenation, not 3072")

    h_short = file_sha256(PROTOCOL_SHORT / "U512.npz")
    h_long = file_sha256(PROTOCOL_LONG / "U512.npz")
    h_rt = file_sha256(PROTOCOL_ROBOTWIN / "U512.npz")
    if h_short != h_long:
        raise SystemExit("Long U512 must be the frozen LIBERO basis")
    if h_rt == h_short:
        raise SystemExit("RoboTwin U512 must not copy LIBERO")

    short = load_u512(PROTOCOL_SHORT / "U512.npz")
    if short["components"].shape != (18, RANK_K, PER_LAYER_DIM):
        raise SystemExit(short["components"].shape)
    probe = np.asarray(short["components"][0, 0, :8]).copy()
    del short
    long_b = load_u512(PROTOCOL_LONG / "U512.npz")
    if not np.allclose(long_b["components"][0, 0, :8], probe):
        raise SystemExit("long components drifted")
    del long_b
    robot = load_u512(PROTOCOL_ROBOTWIN / "U512.npz")
    if np.allclose(robot["components"][0, 0, :8], probe):
        raise SystemExit("robotwin components match libero")
    components = robot["components"]
    del robot

    z_c = rng.normal(size=AMBIENT_DIM)
    z_a = rng.normal(size=AMBIENT_DIM)
    removed = repair_joint(z_a, z_c, components)
    injected = inject_joint(z_a, z_c, components)
    if removed.shape != (AMBIENT_DIM,) or injected.shape != (AMBIENT_DIM,):
        raise SystemExit("repair shape")

    if continuous_indices(7, (6,)) != [0, 1, 2, 3, 4, 5]:
        raise SystemExit("LIBERO gripper dim")
    if continuous_indices(14, (6, 13)) != [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]:
        raise SystemExit("RoboTwin gripper dims")
    pred = np.zeros((32, 7))
    clean = np.zeros((32, 7))
    pred[:10, 0] = 1.0
    pred[:, 6] = 5.0
    if standardized_distance(pred, clean, gripper_indices=(6,), execute_t=10) <= 0:
        raise SystemExit("D_a ignored the prefix")
    # gripper-only difference must not move D_a
    only_grip = np.zeros((32, 7))
    only_grip[:, 6] = 9.0
    if standardized_distance(only_grip, clean, gripper_indices=(6,), execute_t=10) != 0.0:
        raise SystemExit("gripper leaked into D_a")

    from fastwam.step2_rca.residual_svd import uncentered_block_svd

    tiny = rng.normal(size=(6, len(S18_LAYERS), PER_LAYER_DIM))
    fitted = uncentered_block_svd(tiny, rank=4)
    if fitted["components"].shape != (18, 4, PER_LAYER_DIM):
        raise SystemExit("svd shape")
    print("smoke ok", "ambient", AMBIENT_DIM, "short", h_short[:12], "robotwin", h_rt[:12])
    return 0


if __name__ == "__main__":
    sys.exit(main())
