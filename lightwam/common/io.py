#!/usr/bin/env python3
"""Shared JSON/NPZ helpers for ResWAM pair collection and replay."""

from __future__ import annotations
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np


SCHEMA_VERSION = "wam_paired_observation_v3"

# Directory name, relative to the run output root, holding the NPZ world stores
# that accompany an ``episodes/`` or ``probes/`` JSON directory.
WORLD_STORE_DIRNAME = "world_vectors"


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_jsonable(v) for v in value]
    return value


def write_json(path: Path, value: Any) -> None:
    """Atomically write a JSON artifact so interrupted jobs never look complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(to_jsonable(value), ensure_ascii=False, indent=2, sort_keys=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def write_npz(path: Path, arrays: Mapping[str, Any]) -> None:
    """Atomically write a compressed numeric artifact used for visual evidence.

    JSON remains the manifest/metadata format.  Camera inputs and PGD tensors
    are stored separately as NPZ so a full discovery run remains auditable
    without turning every episode JSON into hundreds of megabytes.
    """
    path = Path(path)
    if not arrays:
        raise ValueError("refusing to write an empty NPZ artifact")
    normalized = {str(key): np.asarray(value) for key, value in arrays.items()}
    if any(value.size == 0 for value in normalized.values()):
        raise ValueError("NPZ artifact contains an empty array")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **normalized)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def read_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def stable_hash(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_array(value: Any, name: str, *, ndim: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        raise ValueError(f"{name} is empty")
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN/Inf")
    return array


def as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(int(value))
    return str(value).strip().lower() in {"1", "true", "yes", "success", "succeeded"}


def write_world_store(path: Path, *, replan_indices: Sequence[int], columns: Mapping[str, Sequence[Any]]) -> None:
    """Persist every pre-registered world read-out as one ``[R, D]`` float32 matrix.

    A single captured forward pass already produces all candidate read-outs, so
    storing them costs no extra inference.  Keeping them means a null result on
    the pre-registered primary read-out can be re-analyzed against the declared
    alternatives instead of forcing a full re-collection, while the primary key
    stays fixed in the run config.
    """
    if not columns:
        raise ValueError("a world store needs at least one candidate read-out")
    rows = len(replan_indices)
    if rows == 0:
        raise ValueError("a world store needs at least one replan point")
    if len({int(value) for value in replan_indices}) != rows:
        raise ValueError("world store replan indices must be unique")
    arrays: Dict[str, np.ndarray] = {"replan_index": np.asarray(replan_indices, dtype=np.int64)}
    for name, values in columns.items():
        if str(name) == "replan_index":
            raise ValueError("replan_index is reserved and cannot name a world read-out")
        if len(values) != rows:
            raise ValueError(f"world read-out {name!r} has {len(values)} rows, expected {rows}")
        arrays[str(name)] = np.stack(
            [finite_array(value, f"world/{name}").reshape(-1) for value in values]
        ).astype(np.float32)
    write_npz(path, arrays)


def read_world_store(path: Path, *, key: str) -> Dict[int, np.ndarray]:
    """Return ``{replan_index: vector}`` for one pre-registered world read-out."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"world store is missing: {path}")
    with np.load(path) as payload:
        if key not in payload.files:
            available = sorted(name for name in payload.files if name != "replan_index")
            raise KeyError(f"{path}: world read-out {key!r} was not collected; available={available}")
        matrix = np.asarray(payload[key], dtype=np.float64)
        indices = np.asarray(payload["replan_index"], dtype=np.int64)
    if matrix.ndim != 2 or matrix.shape[0] != indices.shape[0]:
        raise ValueError(f"{path}: read-out {key!r} has shape {matrix.shape} for {indices.shape[0]} replan points")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{path}: read-out {key!r} contains NaN/Inf")
    return {int(index): matrix[row] for row, index in enumerate(indices)}


def verified_world_store(artifact_dir: Path, descriptor: Any, *, context: str) -> Path:
    """Resolve a sealed world store and refuse a store edited after collection."""
    if not isinstance(descriptor, Mapping):
        raise ValueError(f"{context}: missing the world_store descriptor written at collection time")
    path = Path(artifact_dir).parent / str(descriptor["path"])
    if file_sha256(path) != str(descriptor["sha256"]):
        raise ValueError(f"{path}: world store changed after it was sealed by {context}")
    return path


def manifest_initial_state_index(task: Mapping[str, Any], schedule_index: int) -> int:
    """Resolve a per-task LIBERO initial state without global-row aliasing.

    Manifests may still carry a historical ``repeat_id`` field.
    A deliberately supplied ``initial_state_index`` takes precedence.
    Only a manifest with none of those fields falls back to its global schedule
    row.
    """
    for key in ("initial_state_index", "repeat_id"):
        if key in task:
            try:
                value = int(task[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"task field {key} must be an integer, got {task[key]!r}") from exc
            if value < 0:
                raise ValueError(f"task field {key} must be non-negative, got {value}")
            return value
    if int(schedule_index) < 0:
        raise ValueError(f"schedule_index must be non-negative, got {schedule_index}")
    return int(schedule_index)


def discovery_manifest_id(tasks: Iterable[Mapping[str, Any]]) -> str:
    """Return the one immutable seed-manifest identity shared by task rows.

    A runner receives a single cohort task file, while paired replay receives a
    clean corpus produced earlier.  Requiring this identifier in both places
    prevents a syntactically valid but different discovery manifest from being
    substituted between collection and replay.
    """
    values = {str(task.get("discovery_manifest_id", "")).strip() for task in tasks}
    if len(values) != 1 or not next(iter(values)):
        raise ValueError(
            "task manifest must have one non-empty discovery_manifest_id from "
            "lightwam/short/make_manifest.py"
        )
    return next(iter(values))


def load_episode_dir(episodes_dir: Path) -> List[Dict[str, Any]]:
    paths = sorted(Path(episodes_dir).glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no episode JSON files under {episodes_dir}")
    out: List[Dict[str, Any]] = []
    for path in paths:
        episode = read_json(path)
        if not isinstance(episode, dict) or not isinstance(episode.get("steps"), list):
            raise ValueError(f"invalid episode artifact: {path}")
        episode.setdefault("episode_id", path.stem)
        if "task_name" not in episode:
            raise KeyError(f"{path} has no task_name")
        out.append(episode)
    ids = [str(x["episode_id"]) for x in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate episode_id in clean corpus")
    return out


def load_episode_index(episodes_dir: Path) -> Dict[str, Dict[str, Any]]:
    episodes = load_episode_dir(episodes_dir)
    return {str(ep["episode_id"]): ep for ep in episodes}


def action_bounds(dim: int, low: float, high: float) -> Tuple[np.ndarray, np.ndarray]:
    if dim <= 0:
        raise ValueError("action dimension must be positive")
    if not np.isfinite(low) or not np.isfinite(high) or low >= high:
        raise ValueError(f"invalid action bounds: low={low}, high={high}")
    return np.full((dim,), low, dtype=np.float64), np.full((dim,), high, dtype=np.float64)


def project_action_chunk(action: Any, *, low: float = -1.0, high: float = 1.0) -> np.ndarray:
    """Explicitly apply the controller's continuous clipping map P(a_raw)."""
    arr = finite_array(action, "action", ndim=2)
    lo, hi = action_bounds(arr.shape[1], low, high)
    return np.clip(arr, lo[None, :], hi[None, :]).astype(np.float64)


def continuous_action_indices(action_dim: int, gripper_index: int) -> np.ndarray:
    if action_dim <= 1:
        raise ValueError("an action must contain at least one continuous dimension and a gripper")
    index = int(gripper_index)
    if index < 0:
        index = action_dim + index
    if index < 0 or index >= action_dim:
        raise ValueError(f"gripper_index={gripper_index} is outside action dimension {action_dim}")
    return np.asarray([i for i in range(action_dim) if i != index], dtype=np.int64)


def fit_action_scale(chunks: Sequence[np.ndarray], *, gripper_index: int, floor: float = 1e-3) -> Tuple[np.ndarray, np.ndarray]:
    if not chunks:
        raise ValueError("cannot estimate action scale from an empty reference bank")
    values = [finite_array(x, "reference action", ndim=2) for x in chunks]
    dim = values[0].shape[1]
    if any(x.shape[1] != dim for x in values):
        raise ValueError("reference action dimensions drift")
    continuous = continuous_action_indices(dim, gripper_index)
    stacked = np.concatenate([x[:, continuous] for x in values], axis=0)
    sigma = np.maximum(np.std(stacked, axis=0), float(floor))
    return continuous, sigma.astype(np.float64)


def standardized_action_distance(
    left: Any,
    right: Any,
    *,
    continuous_indices: np.ndarray,
    sigma: np.ndarray,
) -> float:
    """RMS action error in reference-bank standard deviations, excluding gripper."""
    a = finite_array(left, "left action", ndim=2)
    b = finite_array(right, "right action", ndim=2)
    if a.shape != b.shape:
        raise ValueError(f"action chunk shape mismatch: {a.shape} vs {b.shape}")
    if a.shape[1] <= int(np.max(continuous_indices)):
        raise ValueError("continuous action index exceeds action dimension")
    if sigma.shape != (len(continuous_indices),):
        raise ValueError("action scale dimension does not match continuous action dimensions")
    normalized = (a[:, continuous_indices] - b[:, continuous_indices]) / sigma[None, :]
    return float(np.sqrt(np.mean(np.square(normalized))))


def gripper_disagreement(left: Any, right: Any, *, gripper_index: int) -> float:
    a = finite_array(left, "left action", ndim=2)
    b = finite_array(right, "right action", ndim=2)
    if a.shape != b.shape:
        raise ValueError(f"action chunk shape mismatch: {a.shape} vs {b.shape}")
    index = int(gripper_index) if gripper_index >= 0 else a.shape[1] + int(gripper_index)
    if not 0 <= index < a.shape[1]:
        raise ValueError("invalid gripper index")
    return float(np.mean((a[:, index] >= 0.0) != (b[:, index] >= 0.0)))


class ReferenceNormalizer:
    """Per-WAM/per-task feature standardizer fit only on independent clean references."""

    def __init__(self, floor: float = 1e-6) -> None:
        self.floor = float(floor)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "ReferenceNormalizer":
        x = finite_array(x, "reference features", ndim=2)
        if x.shape[0] < 2:
            raise ValueError("at least two independent reference points are required per task")
        self.mean = x.mean(axis=0, keepdims=True)
        self.std = np.maximum(x.std(axis=0, keepdims=True), self.floor)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("normalizer has not been fit")
        x = finite_array(x, "features")
        return ((x - self.mean) / self.std).astype(np.float64)


def nearest_index(query: np.ndarray, candidates: np.ndarray) -> int:
    query = finite_array(query, "query").reshape(-1)
    candidates = finite_array(candidates, "candidates", ndim=2)
    if candidates.shape[1] != query.size:
        raise ValueError(f"feature dimension mismatch: query={query.size}, candidates={candidates.shape[1]}")
    # mergesort-style first minimum yields a deterministic tie break tied to
    # the fixed reference manifest order.
    dist2 = np.sum(np.square(candidates - query[None, :]), axis=1)
    return int(np.argmin(dist2))


def nearest_cosine_index(query: np.ndarray, candidates: np.ndarray) -> int:
    """Deterministic cosine nearest neighbour for a fixed same-state pool."""
    query = finite_array(query, "cosine query").reshape(-1)
    candidates = finite_array(candidates, "cosine candidates", ndim=2)
    if candidates.shape[1] != query.size:
        raise ValueError(f"cosine feature dimension mismatch: query={query.size}, candidates={candidates.shape[1]}")
    query_norm = float(np.linalg.norm(query))
    candidate_norm = np.linalg.norm(candidates, axis=1)
    if query_norm <= 0.0 or np.any(candidate_norm <= 0.0):
        raise ValueError("cosine retrieval received a zero-norm world representation")
    similarities = (candidates @ query) / (candidate_norm * query_norm)
    return int(np.argmax(similarities))


def top_k_nearest_indices(query: np.ndarray, candidates: np.ndarray, *, k: int) -> np.ndarray:
    """Return state-nearest indices with deterministic distance/index tie breaks."""
    query = finite_array(query, "state query").reshape(-1)
    candidates = finite_array(candidates, "state candidates", ndim=2)
    if candidates.shape[1] != query.size:
        raise ValueError(f"state feature dimension mismatch: query={query.size}, candidates={candidates.shape[1]}")
    if not 1 <= int(k) <= len(candidates):
        raise ValueError(f"state candidate pool requires 1 <= k <= {len(candidates)}, got {k}")
    dist2 = np.sum(np.square(candidates - query[None, :]), axis=1)
    # lexsort guarantees a stable, documented tie break independent of NumPy's
    # partial-sort implementation.
    order = np.lexsort((np.arange(len(dist2)), dist2))
    return order[: int(k)].astype(np.int64)


def bootstrap_paired_episode_difference(
    rows: Sequence[Mapping[str, Any]],
    *,
    key: str,
    n_bootstrap: int,
    seed: int,
) -> Dict[str, Any]:
    """Episode-macro paired bootstrap for d_adv - d_world (or another row key)."""
    per_episode: MutableMapping[str, List[float]] = defaultdict(list)
    for row in rows:
        value = row.get(key)
        if value is None or not np.isfinite(float(value)):
            continue
        per_episode[str(row["episode_id"])].append(float(value))
    values = np.asarray([np.mean(per_episode[eid]) for eid in sorted(per_episode)], dtype=np.float64)
    if not len(values):
        return {"n_episodes": 0, "mean": None, "median": None, "ci95": [None, None], "p_bootstrap_gt_0": None}
    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(n_bootstrap), dtype=np.float64)
    for index in range(len(draws)):
        draws[index] = float(rng.choice(values, size=len(values), replace=True).mean())
    return {
        "n_episodes": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "p_bootstrap_gt_0": float(np.mean(draws > 0.0)),
    }


def exact_sign_test(values: Sequence[float]) -> Dict[str, Any]:
    """Two-sided exact binomial sign test that an episode-level effect is positive.

    Exact rather than normal-approximate because a discovery cohort is small
    enough that the approximation is unreliable.  Exact zeros are dropped rather
    than split: a tie is evidence in neither direction, and dropping is the
    conservative choice because it shrinks the sample.
    """
    finite = [float(value) for value in values if value is not None and np.isfinite(float(value))]
    positive = sum(1 for value in finite if value > 0.0)
    negative = sum(1 for value in finite if value < 0.0)
    nonzero = positive + negative
    if nonzero == 0:
        return {
            "n_episodes": len(finite),
            "n_nonzero": 0,
            "n_positive": 0,
            "fraction_positive": None,
            "p_two_sided": None,
        }
    extreme = max(positive, negative)
    tail = sum(math.comb(nonzero, i) for i in range(extreme, nonzero + 1)) / float(2**nonzero)
    return {
        "n_episodes": len(finite),
        "n_nonzero": int(nonzero),
        "n_positive": int(positive),
        "fraction_positive": float(positive) / float(nonzero),
        "p_two_sided": float(min(1.0, 2.0 * tail)),
    }


def grouped_episode_means(rows: Sequence[Mapping[str, Any]], key: str) -> Tuple[List[str], np.ndarray]:
    grouped: MutableMapping[str, List[float]] = defaultdict(list)
    for row in rows:
        value = row.get(key)
        if value is not None and np.isfinite(float(value)):
            grouped[str(row["episode_id"])].append(float(value))
    ids = sorted(grouped)
    return ids, np.asarray([np.mean(grouped[eid]) for eid in ids], dtype=np.float64)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({str(key) for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in keys})


def require_schema(record: Mapping[str, Any], context: str) -> None:
    schema = str(record.get("schema_version", ""))
    if schema != SCHEMA_VERSION:
        raise ValueError(f"{context}: expected schema {SCHEMA_VERSION!r}, got {schema!r}")


__all__ = [
    "SCHEMA_VERSION",
    "WORLD_STORE_DIRNAME",
    "ReferenceNormalizer",
    "action_bounds",
    "as_bool",
    "bootstrap_paired_episode_difference",
    "continuous_action_indices",
    "exact_sign_test",
    "file_sha256",
    "finite_array",
    "fit_action_scale",
    "gripper_disagreement",
    "grouped_episode_means",
    "load_episode_dir",
    "load_episode_index",
    "manifest_initial_state_index",
    "nearest_index",
    "nearest_cosine_index",
    "project_action_chunk",
    "read_json",
    "read_world_store",
    "require_schema",
    "stable_hash",
    "standardized_action_distance",
    "top_k_nearest_indices",
    "to_jsonable",
    "verified_world_store",
    "write_csv",
    "write_json",
    "write_npz",
    "write_world_store",
]
