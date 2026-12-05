#!/usr/bin/env python3
"""MI-FGSM or APGD on Long canvases, using the released cross-fit bases."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from enfold.common.stage import score_npz
from enfold.long.config import EXECUTE_ACTIONS, GRIPPER_INDICES, SIGMA
from enfold.paths import ensure_sys_path

ensure_sys_path()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--optimizer", choices=("mifgsm", "apgd"), required=True)
    args = parser.parse_args()
    return score_npz(
        "long", args.npz, GRIPPER_INDICES, EXECUTE_ACTIONS, args.optimizer,
        f"long/{args.optimizer}.json", np.asarray(SIGMA),
    )


if __name__ == "__main__":
    sys.exit(main())
