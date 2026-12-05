"""Architecture constants shared by all Light-WAM suites.

Suite-specific frozen H* / U / episode splits live in short/long/robotwin
config modules. Do not reselect these values on held-out data.
"""

from __future__ import annotations
LEVELS = (8, 16, 24)
SOURCE_NAME = "adapted"

EPSILON_PIXEL = 8.0 / 255.0
STEP_SIZE_PIXEL = 2.0 / 255.0
PGD_STEPS = 10
ATTACK_STEPS = 10
PGD_RANDOM_START = True
ATTACK_RANDOM_START = True

HORIZON = 32
EXECUTE_ACTIONS = 10
WARMUP_STEPS = 30
MAX_REPLANS = 100
GRIPPER_INDEX = -1
WORLD_INTERFACE_KEY = "fused_world_state"

RANK_K = 64
AMBIENT_DIM = 3072
RANK_CANDIDATES = (16, 32, 64, 128)
RANK_FALLBACK = (256,)
RANK_ETA_MARGIN = 0.05
REG_EPS = 1e-8

PROBE_PERCENTILES = (0.2, 0.4, 0.6, 0.8)
EXTRA_PERCENTILES = (0.1, 0.3, 0.5, 0.7)
POSITION_DOFS = (0, 1, 2)
