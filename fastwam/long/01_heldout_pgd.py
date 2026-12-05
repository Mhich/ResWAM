#!/usr/bin/env python3
"""Held-out PGD on libero_10. Same U512 as Short."""

from __future__ import annotations

import argparse
import sys

from fastwam.common.stage import score_npz
from fastwam.long.config import EXECUTE_ACTIONS, GRIPPER_INDICES, U512_PATH
from fastwam.paths import ensure_sys_path

ensure_sys_path()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    args = parser.parse_args()
    return score_npz("libero", args.npz, U512_PATH, GRIPPER_INDICES, EXECUTE_ACTIONS, "pgd", "long/heldout_pgd.json")


if __name__ == "__main__":
    sys.exit(main())
