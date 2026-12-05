#!/usr/bin/env python3
"""Reverse injection: Z^c + P_U(Z^a - Z^c).

``--pairs`` is an npz with z_clean and z_attack, each [N, ambient].
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from fastwam.long.config import U512_PATH
from fastwam.paths import ensure_sys_path
from fastwam.step2_rca.basis import inject_joint, load_u512, project_delta, repair_joint

ensure_sys_path()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    args = parser.parse_args()
    blob = np.load(args.pairs)
    basis = load_u512(U512_PATH)
    components = basis["components"]
    clean = np.asarray(blob["z_clean"], dtype=np.float64)
    attack = np.asarray(blob["z_attack"], dtype=np.float64)
    for index in range(clean.shape[0]):
        removed = repair_joint(attack[index], clean[index], components)
        injected = inject_joint(attack[index], clean[index], components)
        proj = project_delta(clean[index] - attack[index], components)
        if not np.allclose(removed, attack[index] + proj):
            raise SystemExit("removal formula drifted")
        if not np.allclose(injected, clean[index] - proj):
            raise SystemExit("reverse formula drifted")
    print(f"reverse ok on {clean.shape[0]} rows; U={U512_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
