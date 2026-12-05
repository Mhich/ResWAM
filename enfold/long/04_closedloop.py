#!/usr/bin/env python3
"""LIBERO-Long closed loop. Four arms: clean / attack / U / full_z.

The env commits 10 actions per replan. D_a scores the 32-step chunk.
Without --execute this only prints the frozen split.
"""

from __future__ import annotations

import argparse
import sys

from enfold.common.episodes import CLOSED_LOOP_ARMS, LONG_CLOSEDLOOP_INITS, LONG_TASKS
from enfold.long.config import ENV_REPLAN, EXECUTE_ACTIONS
from enfold.paths import ensure_sys_path

ensure_sys_path()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print("arms", list(CLOSED_LOOP_ARMS))
    print("D_a T", EXECUTE_ACTIONS, "env replan", ENV_REPLAN)
    print("tasks", list(LONG_TASKS), "inits", list(LONG_CLOSEDLOOP_INITS))
    if not args.execute:
        return 0
    from enfold.common.arms import clean_action_only
    from enfold.common.io import write_json
    from enfold.hook.libero_rollout import rollout
    from enfold.long.config import MAX_STEPS
    from enfold.paths import RESULTS_ROOT

    def _clean(model, processor, canvas, state, instruction, noise):
        return clean_action_only(model, processor, canvas, state, instruction, noise, suite="libero")

    result = rollout(
        suite_name="libero_10",
        task_id=args.task_id,
        init_index=args.init,
        arm_action=_clean,
        max_steps=MAX_STEPS,
        execute_t=ENV_REPLAN,
        device=args.device,
    )
    out = RESULTS_ROOT / "long" / "closedloop_clean.json"
    write_json(out, result)
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
