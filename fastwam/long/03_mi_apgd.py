#!/usr/bin/env python3
"""MI-FGSM and APGD at the same budget. Does not retune epsilon."""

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
    parser.add_argument("--optimizer", choices=("mifgsm", "apgd"), default="mifgsm")
    args = parser.parse_args()
    return score_npz(
        "libero", args.npz, U512_PATH, GRIPPER_INDICES, EXECUTE_ACTIONS,
        args.optimizer, f"long/cross_{args.optimizer}.json",
    )


if __name__ == "__main__":
    sys.exit(main())
