"""Frozen episode and task splits. Evaluation must not redraw them.

Short fit ids are the Spatial / Object / Goal reference episodes used to fit
U512. Long does not refit that basis. RoboTwin tasks are the stratified split
used to refit the RoboTwin basis; that basis is not the LIBERO file.
"""

from __future__ import annotations

SHORT_SUITES = ("libero_spatial", "libero_object", "libero_goal")
LONG_SUITE = "libero_10"

SHORT_FIT_EPISODES = (
    "ep_0000", "ep_0001", "ep_0002", "ep_0003", "ep_0004", "ep_0005",
    "ep_0018", "ep_0019", "ep_0020", "ep_0021", "ep_0022", "ep_0023",
    "ep_0036", "ep_0037", "ep_0038", "ep_0039", "ep_0040", "ep_0041",
)

# Held-out open-loop ids, disjoint from the fit list above.
SHORT_OPENLOOP = {
    "libero_goal": tuple(f"ep_{i:04d}" for i in range(6, 12)),
    "libero_object": tuple(f"ep_{i:04d}" for i in range(24, 30)),
    "libero_spatial": tuple(f"ep_{i:04d}" for i in range(42, 48)),
}
SHORT_CLOSEDLOOP = {
    "libero_goal": tuple(f"ep_{i:04d}" for i in range(12, 18)),
    "libero_object": tuple(f"ep_{i:04d}" for i in range(30, 36)),
    "libero_spatial": tuple(f"ep_{i:04d}" for i in range(48, 54)),
}

LONG_TASKS = tuple(range(10))
LONG_OPENLOOP_INITS = (20, 21, 22)
LONG_CLOSEDLOOP_INITS = (40, 41, 42)
PROBE_PROGRESS = (0.2, 0.4, 0.6, 0.8)

ROBOTWIN_DISCOVERY = (
    "click_alarmclock",
    "place_empty_cup",
    "open_laptop",
    "handover_block",
    "stack_blocks_two",
    "shake_bottle",
    "press_stapler",
    "pick_dual_bottles",
)
ROBOTWIN_OPENLOOP = (
    "click_bell",
    "turn_switch",
    "move_pillbottle_pad",
    "place_mouse_pad",
    "place_object_stand",
    "open_microwave",
    "hanging_mug",
    "handover_mic",
    "lift_pot",
    "stack_bowls_two",
    "blocks_ranking_rgb",
    "rotate_qrcode",
)
ROBOTWIN_CLOSEDLOOP = (
    "stamp_seal",
    "move_playingcard_away",
    "put_object_cabinet",
    "grab_roller",
    "stack_blocks_three",
    "dump_bin_bigbin",
    "place_phone_stand",
    "adjust_bottle",
)
ROBOTWIN_SEEDS = (0, 1, 2)

CLOSED_LOOP_ARMS = ("clean", "attack", "privileged_u512", "full_m")
