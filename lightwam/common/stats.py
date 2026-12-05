#!/usr/bin/env python3
"""Episode-level bootstrap statistics."""

from __future__ import annotations
from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np

from lightwam.short.config import BOOT_SEED, N_BOOT


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    boots = np.asarray(
        [float(np.mean(rng.choice(arr, size=arr.size, replace=True))) for _ in range(n_boot)]
    )
    return {
        "mean": float(np.mean(arr)),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "n": int(arr.size),
    }


def episode_means(rows: Iterable[Mapping], key: str) -> list[float]:
    by: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by[str(row["episode_id"])].append(float(row[key]))
    return [float(np.mean(v)) for v in by.values()]


def paired_diff_ci(rows: Sequence[Mapping], left: str, right: str) -> dict:
    by: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by[str(row["episode_id"])].append(float(row[left]) - float(row[right]))
    means = [float(np.mean(v)) for v in by.values()]
    return bootstrap_ci(means)
