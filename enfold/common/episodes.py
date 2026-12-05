"""Episode and task splits released with the bases.

Short ids are the fit, held-out, and closed-loop pools. Long uses all ten
libero_10 tasks and a two-fold cross-fit. RoboTwin tasks are the split used
to fit ``protocol/robotwin/U32.npz``.
"""

from __future__ import annotations

SHORT_SUITES = ("libero_spatial", "libero_object", "libero_goal")
LONG_SUITE = "libero_10"

SHORT_FIT = {
    "libero_goal": ("ep_0000", "ep_0001", "ep_0002", "ep_0003"),
    "libero_object": ("ep_0032", "ep_0033", "ep_0034", "ep_0035"),
    "libero_spatial": ("ep_0064", "ep_0065", "ep_0066", "ep_0067"),
}
SHORT_OPENLOOP = {
    "libero_goal": ("ep_0004", "ep_0005", "ep_0006", "ep_0007", "ep_0008", "ep_0009"),
    "libero_object": ("ep_0036", "ep_0037", "ep_0038", "ep_0039", "ep_0040", "ep_0041"),
    "libero_spatial": ("ep_0068", "ep_0069", "ep_0070", "ep_0071", "ep_0072", "ep_0073"),
}
# Fresh reference pool. These ids were not used to fit U.
SHORT_CLOSEDLOOP = {
    "libero_goal": tuple(f"ep_{i:04d}" for i in range(0, 10)),
    "libero_object": tuple(f"ep_{i:04d}" for i in range(18, 28)),
    "libero_spatial": tuple(f"ep_{i:04d}" for i in range(36, 46)),
}

LONG_TASKS = tuple(range(10))
LONG_FOLD_A = (0, 2, 4, 6, 8)
LONG_FOLD_B = (1, 3, 5, 7, 9)
LONG_OPENLOOP_INITS = (0, 1, 2)
LONG_CLOSEDLOOP_INITS = (20, 21, 22)

ROBOTWIN_DISCOVERY = (
    "put_object_cabinet",
    "hanging_mug",
    "handover_block",
    "place_dual_shoes",
    "pick_dual_bottles",
    "shake_bottle_horizontally",
    "place_fan",
    "place_can_basket",
)
ROBOTWIN_OPENLOOP = (
    "place_a2b_left",
    "stack_bowls_three",
    "dump_bin_bigbin",
    "place_a2b_right",
    "place_mouse_pad",
    "place_cans_plasticbox",
    "stamp_seal",
    "place_object_scale",
    "pick_diverse_bottles",
    "press_stapler",
    "stack_blocks_two",
    "scan_object",
)
ROBOTWIN_CLOSEDLOOP = (
    "place_bread_basket",
    "click_alarmclock",
    "shake_bottle",
    "grab_roller",
    "stack_blocks_three",
    "move_can_pot",
    "rotate_qrcode",
    "turn_switch",
    "stack_bowls_two",
    "click_bell",
)
ROBOTWIN_SEEDS = (0, 1, 2)

CLOSED_LOOP_ARMS = ("clean", "attack", "U", "full_z")
