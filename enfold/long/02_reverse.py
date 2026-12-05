#!/usr/bin/env python3
"""Reverse injection: Z^c + P_U(Z^a - Z^c) on the frozen support.

``--pairs`` is an npz with z_clean and z_attack, each ``[N, tokens, hidden]``.
``--task-id`` selects the opposite-fold basis.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from enfold.paths import ensure_sys_path
from enfold.step2_rca.basis import basis_path, inject_support, load_basis, repair_support
from enfold.step2_rca.project import project_support

ensure_sys_path()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--task-id", type=int, required=True)
    args = parser.parse_args()
    blob = np.load(args.pairs)
    path = basis_path("long", args.task_id)
    loaded = load_basis(path)
    clean = np.asarray(blob["z_clean"], dtype=np.float64)
    attack = np.asarray(blob["z_attack"], dtype=np.float64)
    if clean.ndim == 4:
        clean = clean[:, 0]
        attack = attack[:, 0]
    for index in range(clean.shape[0]):
        removed = repair_support(attack[index], clean[index], loaded)
        injected = inject_support(attack[index], clean[index], loaded)
        support = loaded["support"]
        delta = (clean[index, support] - attack[index, support]).reshape(-1)
        proj = project_support(delta, loaded["U"], int(loaded["rank"])).reshape(len(support), -1)
        if not np.allclose(removed[support], attack[index, support] + proj):
            raise SystemExit("removal is not Z^a + P_U(Z^c - Z^a)")
        if not np.allclose(injected[support] + removed[support], clean[index, support] + attack[index, support]):
            raise SystemExit("reverse is not Z^c + P_U(Z^a - Z^c)")
    print(f"reverse ok on {clean.shape[0]} rows; U={path.name} task={args.task_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
