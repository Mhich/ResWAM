"""Architecture constants for Fast-WAM ResWAM.

The intervention tensor is the MoT video-value cache read out as
``world_effect``: at each layer, the mean of action-visible video values.
``S18`` is eighteen layers. The joint state is their concatenation.

Per-layer width is the video hidden size. The joint ambient dimension is
``len(S18) * per_layer_dim``. Held-out evaluation keeps this block and rank.
"""

from __future__ import annotations

MODEL_NAME = "Fast-WAM"
INTERVENTION = "world_effect"
WORLD_EFFECT_FIELD = "v"

# Frozen after the block/KV search. Evaluation must refuse any other block.
S18_LAYERS = (
    11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
)
H_STAR_NAME = "S18"
NUM_MOT_LAYERS = 30

# Searched blocks of the same cardinality, plus the budget-6 controls.
# Step 1 may score them. After the protocol is frozen only S18 is legal.
CANDIDATE_BLOCKS = {
    "S18": S18_LAYERS,
    "random18": (
        1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 25, 26, 27,
    ),
    "low18": (
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 16, 19, 21, 22,
    ),
    "high6": (29, 28, 23, 25, 26, 27),
    "low6": (1, 2, 3, 5, 6, 7),
    "random6": (5, 13, 15, 17, 18, 19),
}

PER_LAYER_DIM = 3072
AMBIENT_DIM = len(S18_LAYERS) * PER_LAYER_DIM  # 55296
RANK_K = 512
RANK_CANDIDATES = (128, 256, 512)
RANK_ETA_MARGIN = 0.05
REG_EPS = 1e-8

EPSILON_PIXEL = 8.0 / 255.0
STEP_SIZE_PIXEL = 2.0 / 255.0
PGD_STEPS = 10
ATTACK_STEPS = 10
PGD_RANDOM_START = True
ATTACK_RANDOM_START = True
ATTACK_OPTIMIZERS = ("pgd", "mifgsm", "apgd")

HORIZON = 32
NUM_INFERENCE_STEPS = 20
SIGMA_SHIFT = None
EXECUTE_ACTIONS = 10
WARMUP_STEPS = 30
MAX_REPLANS = 100

# LIBERO action is 7-D; gripper is dim 6. RoboTwin overrides this.
GRIPPER_INDICES = (6,)
ACTION_DIM = 7
POSITION_DOFS = (0, 1, 2)

PROMPT_TEMPLATE = (
    "A video recorded from a robot's point of view executing the following instruction: {task}"
)

LIBERO_CAMERAS = ("agentview", "eye_in_hand")
LIBERO_VIEW_HW = (224, 224)
LIBERO_CANVAS_HW = (224, 448)  # two 224 views, horizontal concat

ROBOTWIN_CAMERAS = ("head", "left_wrist", "right_wrist")
# Official 3-camera canvas: head 256x320 on top, wrists 128x160 side by side.
ROBOTWIN_CANVAS_HW = (384, 320)
ROBOTWIN_HEAD_HW = (256, 320)
ROBOTWIN_WRIST_HW = (128, 160)
OIDN_VERSION = "2.3.3"
