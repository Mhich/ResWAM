"""Frozen Fast-WAM LIBERO Long constants.

Same checkpoint and the same S18 / U512 as Short. Do not refit U on Long
and do not reselect the block. D_a prefix is 10; decode chunk is 32.
"""

from __future__ import annotations

from fastwam.constants import *  # noqa: F403
from fastwam.paths import CHECKPOINTS, PROTOCOL_LONG, RESULTS_ROOT, STATS, apply_runtime_env

apply_runtime_env()

SUITE = "libero"
SUITE_NAME = "libero_10"
H_STAR = S18_LAYERS
H_STAR_NAME = "S18"
EXECUTE_ACTIONS = 10
GRIPPER_INDICES = (6,)
ACTION_DIM = 7
MAX_STEPS = 700

RUN_ROOT = RESULTS_ROOT / "long"
U512_PATH = PROTOCOL_LONG / "U512.npz"
U512_META_PATH = PROTOCOL_LONG / "U512_META.json"
PROTOCOL_PATH = PROTOCOL_LONG / "PROTOCOL.json"
CKPT = CHECKPOINTS["libero"]
STATS_PATH = STATS["libero"]
