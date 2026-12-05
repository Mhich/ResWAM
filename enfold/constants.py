"""Architecture constants for Enfold ResWAM.

``full_z`` is the visual action-condition the action head reads, before proprio
is appended. H* is n.e. The compact residual U is a rank-k subspace of a fixed
token support inside ``full_z``. Suite ranks live in the suite configs.
"""

from __future__ import annotations

MODEL_NAME = "Enfold"
INTERVENTION = "full_z"
H_STAR = ()
H_STAR_NAME = "n.e."

HIDDEN_DIM = 1024
LIBERO_N_VISUAL = 392
ROBOTWIN_N_VISUAL = 480
LIBERO_SUPPORT = 78
ROBOTWIN_SUPPORT = 96

SHORT_RANK = 12
SHORT_AMBIENT = LIBERO_SUPPORT * HIDDEN_DIM  # 79872
LONG_RANK = 128
LONG_AMBIENT = LIBERO_SUPPORT * HIDDEN_DIM  # 79872
ROBOTWIN_RANK = 32
ROBOTWIN_AMBIENT = ROBOTWIN_SUPPORT * HIDDEN_DIM  # 98304

RANK_GRID = (8, 16, 32, 64, 128)
RK_THRESHOLD = 0.9

EPSILON_PIXEL = 8.0 / 255.0
STEP_SIZE_PIXEL = 2.0 / 255.0
PGD_STEPS = 10
ATTACK_STEPS = 10
PGD_RANDOM_START = True
ATTACK_RANDOM_START = True
ATTACK_OPTIMIZERS = ("pgd", "mifgsm", "apgd")

HORIZON = 32
NUM_INFERENCE_STEPS = 10
# D_a temporal support on LIBERO. RoboTwin config overrides this to 24.
# The LIBERO env still commits the official 10-step replan; see LIBERO_REPLAN.
EXECUTE_ACTIONS = 32
LIBERO_REPLAN = 10
ROBOTWIN_REPLAN = 24
WARMUP_STEPS = 30

GRIPPER_INDICES = (6,)
ACTION_DIM = 7
POSITION_DOFS = (0, 1, 2)

PROMPT_TEMPLATE = (
    "A video recorded from a robot's point of view executing the following instruction: {task}"
)

LIBERO_CAMERAS = ("agentview", "wrist")
LIBERO_VIEW_HW = (224, 224)
LIBERO_CANVAS_HW = (224, 448)

ROBOTWIN_CAMERAS = ("head_camera", "left_camera", "right_camera")
ROBOTWIN_CANVAS_HW = (384, 320)
ROBOTWIN_HEAD_HW = (256, 320)
ROBOTWIN_WRIST_HW = (128, 160)
ROBOTWIN_PRE_HW = (240, 320)
OIDN_VERSION = "2.3.3"

# Continuous-action scales from the official dataset_stats (gripper excluded).
LIBERO_SIGMA = (
    0.31913281098078905,
    0.4277635506119718,
    0.4911851730918483,
    0.0423452455556921,
    0.07271195859641408,
    0.09627246594515153,
)
ROBOTWIN_SIGMA = (
    0.39944010972976685,
    1.0112872123718262,
    0.787507951259613,
    0.7001973986625671,
    0.28998735547065735,
    0.7010459899902344,
    0.3632676303386688,
    1.024082064628601,
    0.8047118186950684,
    0.7213900685310364,
    0.2726086974143982,
    0.7236123085021973,
)
