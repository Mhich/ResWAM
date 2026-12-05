"""Frozen Light-WAM LIBERO Short (Spatial / Object / Goal) constants.

H* = {s8, s16}, k=64. Do not reselect on held-out evaluation.
"""

from __future__ import annotations
from lightwam.constants import *  # noqa: F403
from lightwam.paths import (
    CHECKPOINTS as OFFICIAL_CHECKPOINTS,
    DATA_SHORT,
    PROTOCOL_SHORT,
    RESULTS_ROOT,
    STATS as OFFICIAL_STATS,
    apply_runtime_env,
)

apply_runtime_env()

SCHEMA_VERSION = "lightwam_short_v1"
H_STAR = (8, 16)
H_ALTERNATIVES = ((8, 24), (16, 24))
H_SINGLES = ((8,), (16,), (24,))

INFER_SEED_BASE = 34_000_000
L0_REPEAT_GATE = 0.05
L0_N_REPEAT = 3
N_BOOT = 5000
BOOT_SEED = 20260920
RANDOM_BASIS_SEED = 20260920
STRONGER_PGD_STEPS = 20
LARGE_EPSILON_PIXEL = 16.0 / 255.0
HELD_OUT_MIN_SUCCESSES = 10

RUN_ROOT = RESULTS_ROOT / "short"
CLEAN_REFERENCE = DATA_SHORT / "clean_reference"
CLEAN_DISCOVERY = DATA_SHORT / "clean_discovery"
ACTION_SCALE_PATH = DATA_SHORT / "analysis" / "summary.json"
RESIDUAL_PAIRS = RUN_ROOT / "residual_pairs"
HELD_OUT_DIR = RUN_ROOT / "heldout_clean"
CALIBRATION_DIR = RUN_ROOT / "calibration_clean"
REFERENCE_DIR = CLEAN_REFERENCE

U64_PATH = PROTOCOL_SHORT / "U64.npz"
U64_META_PATH = PROTOCOL_SHORT / "U64_META.json"
PROTOCOL_PATH = PROTOCOL_SHORT / "PROTOCOL.json"

CHECKPOINTS = {
    "libero_goal": OFFICIAL_CHECKPOINTS["libero_goal"],
    "libero_object": OFFICIAL_CHECKPOINTS["libero_object"],
    "libero_spatial": OFFICIAL_CHECKPOINTS["libero_spatial"],
}

DISCOVERY_REFERENCE = {
    "libero_goal": tuple(f"ep_{i:04d}" for i in range(0, 6)),
    "libero_object": tuple(f"ep_{i:04d}" for i in range(18, 24)),
    "libero_spatial": tuple(f"ep_{i:04d}" for i in range(36, 42)),
}
DISCOVERY_CALIBRATION = {
    "libero_goal": ("ep_0000", "ep_0001", "ep_0002"),
    "libero_object": ("ep_0008", "ep_0009", "ep_0010"),
    "libero_spatial": ("ep_0016", "ep_0017", "ep_0018"),
}
EVAL_OPENLOOP = {
    "libero_goal": tuple(f"ep_{i:04d}" for i in range(0, 6)),
    "libero_object": tuple(f"ep_{i:04d}" for i in range(20, 26)),
    "libero_spatial": tuple(f"ep_{i:04d}" for i in range(40, 46)),
}
EVAL_CLOSEDLOOP = {
    "libero_goal": tuple(f"ep_{i:04d}" for i in range(0, 10)),
    "libero_object": tuple(f"ep_{i:04d}" for i in range(20, 30)),
    "libero_spatial": tuple(f"ep_{i:04d}" for i in range(40, 50)),
}

DISCOVERY_EPISODE_PREFIXES = {
    "libero_goal:0": tuple(f"ep_{i:04d}" for i in range(0, 10)),
    "libero_object:0": tuple(f"ep_{i:04d}" for i in range(32, 42)),
    "libero_spatial:0": tuple(f"ep_{i:04d}" for i in range(64, 74)),
}
REFERENCE_EPISODES = {
    "libero_goal:0": tuple(f"ep_{i:04d}" for i in range(0, 6)),
    "libero_object:0": tuple(f"ep_{i:04d}" for i in range(18, 24)),
    "libero_spatial:0": tuple(f"ep_{i:04d}" for i in range(36, 42)),
}

DISCOVERY_PREMISE = {
    "D_adv": 5.1735,
    "D_s8": 0.8446,
    "D_s16": 4.1853,
    "D_s24": 4.9978,
    "D_s8_s16": 0.1391,
    "D_s8_s24": 0.7067,
    "D_s16_s24": 4.0096,
    "D_all": 0.0,
    "closed_loop_s8_s16": "9/9",
    "closed_loop_rank64": "9/9",
    "rho_clean": 0.919,
    "rho_adv": 0.010,
}

METHOD_ROOT = RUN_ROOT.parent
CAUSAL_ROOT = RUN_ROOT
from lightwam.paths import LIGHTWAM_ROOT as LIGHT_ROOT  # noqa: E402

STATS_PATHS = OFFICIAL_STATS
