"""Episode-level bootstrap. Queries are averaged inside an episode first."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np


def bootstrap_ci(values: Sequence[float], *, n_boot: int = 5000, seed: int = 0) -> dict:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(int(seed))
    draws = np.array(
        [float(np.mean(rng.choice(arr, size=arr.size, replace=True))) for _ in range(int(n_boot))]
    )
    return {
        "mean": float(np.mean(arr)),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "n": int(arr.size),
    }


def episode_means(rows: Iterable[Mapping], key: str, episode_key: str = "episode_id") -> list[float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row[episode_key])].append(float(row[key]))
    return [float(np.mean(values)) for values in grouped.values()]
