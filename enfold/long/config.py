"""LIBERO Long constants.

H* = n.e., site = full_z. Two bases, each k = 128, ambient 79872.
Tasks 0, 2, 4, 6, 8 load U128_B. Tasks 1, 3, 5, 7, 9 load U128_A.
D_a uses 32 steps. The env commits 10 actions per replan.
"""

from __future__ import annotations

from enfold.constants import *  # noqa: F403
from enfold.paths import CHECKPOINTS, PROTOCOL_LONG, RESULTS_ROOT, STATS, apply_runtime_env

apply_runtime_env()

SUITE = "libero"
SUITE_NAME = "libero_10"
H_STAR = ()
H_STAR_NAME = "n.e."
SITE = "full_z"
RANK_K = LONG_RANK
AMBIENT_DIM = LONG_AMBIENT
EXECUTE_ACTIONS = 32
ENV_REPLAN = LIBERO_REPLAN
GRIPPER_INDICES = (6,)
ACTION_DIM = 7
SIGMA = LIBERO_SIGMA
MAX_STEPS = 520
FOLD_A = (0, 2, 4, 6, 8)
FOLD_B = (1, 3, 5, 7, 9)

RUN_ROOT = RESULTS_ROOT / "long"
U_A_PATH = PROTOCOL_LONG / "U128_A.npz"
U_B_PATH = PROTOCOL_LONG / "U128_B.npz"
U_A_META_PATH = PROTOCOL_LONG / "U128_A_META.json"
U_B_META_PATH = PROTOCOL_LONG / "U128_B_META.json"
PROTOCOL_PATH = PROTOCOL_LONG / "PROTOCOL.json"
CKPT = CHECKPOINTS["libero"]
STATS_PATH = STATS["libero"]
