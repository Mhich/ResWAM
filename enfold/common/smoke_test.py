#!/usr/bin/env python3
"""Offline checks: full_z support, frozen ranks, removal formula, gripper dims."""

from __future__ import annotations

import sys

import numpy as np

from enfold.common.metrics import continuous_indices, standardized_distance
from enfold.constants import (
    H_STAR,
    H_STAR_NAME,
    LIBERO_N_VISUAL,
    LONG_AMBIENT,
    LONG_RANK,
    ROBOTWIN_AMBIENT,
    ROBOTWIN_N_VISUAL,
    ROBOTWIN_RANK,
    SHORT_AMBIENT,
    SHORT_RANK,
)
from enfold.hook.full_z import decoder_input, replace_full_z
from enfold.paths import PROTOCOL_LONG, PROTOCOL_ROBOTWIN, PROTOCOL_SHORT, ensure_sys_path
from enfold.step2_rca.basis import file_sha256, inject_support, load_basis, repair_support
from enfold.step2_rca.random_basis import random_basis

ensure_sys_path()


def main() -> int:
    if H_STAR_NAME != "n.e." or len(tuple(H_STAR)) != 0:
        raise SystemExit(f"H*={H_STAR_NAME} support={tuple(H_STAR)}")

    short = load_basis(PROTOCOL_SHORT / "U12.npz")
    long_a = load_basis(PROTOCOL_LONG / "U128_A.npz")
    long_b = load_basis(PROTOCOL_LONG / "U128_B.npz")
    robot = load_basis(PROTOCOL_ROBOTWIN / "U32.npz")
    if short["U"].shape != (SHORT_AMBIENT, SHORT_RANK):
        raise SystemExit(short["U"].shape)
    if long_a["U"].shape != (LONG_AMBIENT, LONG_RANK) or long_b["U"].shape != (LONG_AMBIENT, LONG_RANK):
        raise SystemExit(f"unexpected long shape {long_a['U'].shape} {long_b['U'].shape}")
    if robot["U"].shape != (ROBOTWIN_AMBIENT, ROBOTWIN_RANK):
        raise SystemExit(robot["U"].shape)
    if short["n_visual_tokens"] != LIBERO_N_VISUAL or robot["n_visual_tokens"] != ROBOTWIN_N_VISUAL:
        raise SystemExit("unexpected visual-token count")
    if np.array_equal(long_a["support"], long_b["support"]):
        raise SystemExit("Long folds A and B use the same token support")

    hashes = [
        file_sha256(PROTOCOL_SHORT / "U12.npz"),
        file_sha256(PROTOCOL_LONG / "U128_A.npz"),
        file_sha256(PROTOCOL_LONG / "U128_B.npz"),
        file_sha256(PROTOCOL_ROBOTWIN / "U32.npz"),
    ]
    if len(set(hashes)) != 4:
        raise SystemExit("frozen bases are not four distinct files")
    if robot["ambient_dim"] == short["ambient_dim"] or robot["rank"] == short["rank"]:
        raise SystemExit("RoboTwin basis matches a LIBERO shape")

    gram = short["U"].T @ short["U"]
    if not np.allclose(gram, np.eye(SHORT_RANK), atol=1e-5):
        raise SystemExit("short U is not orthonormal")

    rng = np.random.default_rng(0)
    n_tok, hidden, support_n, rank = 16, 8, 4, 3
    support = np.arange(support_n)
    basis = random_basis(support_n * hidden, rank, seed=1)
    loaded = {
        "U": basis,
        "support": support,
        "rank": rank,
        "ambient_dim": support_n * hidden,
        "hidden_dim": hidden,
        "n_visual_tokens": n_tok,
        "site": "full_z",
    }
    clean = rng.normal(size=(n_tok, hidden))
    attack = rng.normal(size=(n_tok, hidden))
    removed = repair_support(attack, clean, loaded)
    injected = inject_support(attack, clean, loaded)
    if not np.allclose(removed[support_n:], attack[support_n:]):
        raise SystemExit("removal changed tokens outside the support")
    replaced = replace_full_z(attack, clean)
    if not np.allclose(replaced, clean):
        raise SystemExit("full_z arm is not an identity replacement")
    if not np.allclose(decoder_input(replaced), clean):
        raise SystemExit("decoder input is not full_z")
    # Z^a + P(Z^c - Z^a) and Z^c + P(Z^a - Z^c) meet in the middle on the support.
    if not np.allclose(removed[support] + injected[support], clean[support] + attack[support], atol=1e-6):
        raise SystemExit("removal and reverse are inconsistent")

    if continuous_indices(7, (6,)) != [0, 1, 2, 3, 4, 5]:
        raise SystemExit("LIBERO gripper dim")
    if continuous_indices(14, (6, 13)) != [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]:
        raise SystemExit("RoboTwin gripper dims")
    action = np.zeros((32, 7))
    action[:, 6] = 5.0
    if standardized_distance(action, np.zeros_like(action), gripper_indices=(6,), execute_t=32) != 0.0:
        raise SystemExit("gripper leaked into D_a")

    print(
        f"smoke ok short={short['U'].shape} longA={long_a['U'].shape} "
        f"longB={long_b['U'].shape} robotwin={robot['U'].shape} H*={H_STAR_NAME}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
