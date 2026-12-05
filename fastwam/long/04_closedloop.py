#!/usr/bin/env python3
"""LIBERO-Long closed loop. Arms: clean / attack / U512 / full-M."""

from __future__ import annotations

import argparse
import sys

from fastwam.common.episodes import CLOSED_LOOP_ARMS, LONG_CLOSEDLOOP_INITS, LONG_TASKS
from fastwam.long.config import EXECUTE_ACTIONS, MAX_STEPS, SUITE_NAME
from fastwam.paths import ensure_sys_path

ensure_sys_path()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init", type=int, default=40)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print("suite", SUITE_NAME, "arms", list(CLOSED_LOOP_ARMS))
    print("tasks", list(LONG_TASKS), "closed-loop inits", list(LONG_CLOSEDLOOP_INITS))
    print("execute", EXECUTE_ACTIONS, "max_steps", MAX_STEPS)
    if not args.execute:
        return 0
    from fastwam.common.arms import clean_action_only
    from fastwam.hook.libero_rollout import rollout
    from fastwam.hook.runtime import prompt_for

    def _clean(loaded, canvas, state, instruction, noise):
        return clean_action_only(loaded, canvas, prompt_for(instruction), state, noise)

    result = rollout(
        suite_name=SUITE_NAME,
        task_id=args.task_id,
        init_index=args.init,
        arm_action=_clean,
        max_steps=MAX_STEPS,
        execute_t=EXECUTE_ACTIONS,
        device=args.device,
    )
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
