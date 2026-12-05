"""Shared entry points for the numbered suite scripts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from fastwam.common.episodes import CLOSED_LOOP_ARMS
from fastwam.common.io import read_json, write_json
from fastwam.common.metrics import standardized_distance
from fastwam.common.stats import bootstrap_ci, episode_means
from fastwam.paths import RESULTS_ROOT
from fastwam.step2_rca.basis import file_sha256, load_u512


def verify_protocol(protocol_path: Path, u512_path: Path, meta_path: Path, *, expect_match: Path | None, expect_differ: Path | None) -> int:
    protocol = read_json(protocol_path)
    meta = read_json(meta_path)
    basis = load_u512(u512_path)
    digest = file_sha256(u512_path)
    if digest != meta["basis_sha256"]:
        print(f"U512 hash {digest} != meta {meta['basis_sha256']}", file=sys.stderr)
        return 2
    if protocol["intervention"]["H_star"] != "S18":
        print("protocol H* is not S18", file=sys.stderr)
        return 2
    if int(basis["ambient_dim"]) != 55296 or int(basis["rank"]) != 512:
        print("unexpected U512 shape", file=sys.stderr)
        return 2
    if expect_match is not None and file_sha256(expect_match) != digest:
        print("expected this U512 to match the LIBERO basis", file=sys.stderr)
        return 2
    if expect_differ is not None and file_sha256(expect_differ) == digest:
        print("RoboTwin U512 matches LIBERO; refusing", file=sys.stderr)
        return 2
    print(
        f"frozen ok H*={protocol['intervention']['H_star']} "
        f"k={basis['rank']} ambient={basis['ambient_dim']} sha256={digest[:12]}"
    )
    return 0


def repeatability(rows_path: str, gate: float, execute_t: int, gripper) -> int:
    if not rows_path:
        print(f"repeatability gate: pairwise D_a <= {gate} on repeated clean decodes. Pass --rows to score a json list.")
        return 0
    rows = read_json(Path(rows_path))
    gaps = []
    for row in rows:
        actions = row["repeats"]
        dists = []
        for other in actions[1:]:
            dists.append(standardized_distance(other, actions[0], gripper_indices=gripper, execute_t=execute_t))
        gaps.append(float(np.max(dists)))
    worst = float(np.max(gaps)) if gaps else float("nan")
    print(f"max pairwise D_a={worst:.4f} gate={gate}")
    return 0 if worst <= gate else 2


def score_npz(suite: str, npz_path: str, u512: Path, gripper, execute_t: int, optimizer: str, out_name: str) -> int:
    from fastwam.common.arms import score_observation
    from fastwam.hook.runtime import load_model, sample_action_noise
    from fastwam.constants import HORIZON

    blob = np.load(npz_path, allow_pickle=True)
    canvases = np.asarray(blob["canvas_pm1"], dtype=np.float32)
    states = np.asarray(blob["state"], dtype=np.float32)
    instructions = [str(x) for x in blob["instruction"]]
    loaded = load_model(suite)
    rows = []
    for index in range(canvases.shape[0]):
        noise = sample_action_noise(loaded.model, horizon=HORIZON, seed=index)
        scored = score_observation(
            loaded,
            canvases[index],
            instructions[index],
            states[index],
            noise,
            u512_path=u512,
            gripper_indices=gripper,
            execute_t=execute_t,
            optimizer=optimizer,
            seed=index,
        )
        rows.append({
            "episode_id": f"q{index:04d}",
            "D_attack": scored["D_attack"],
            "D_U": scored["D_U"],
            "D_full_m": scored["D_full_m"],
            "R_H": scored["R_H"],
            "R_U": scored["R_U"],
            "optimizer": optimizer,
        })
        print(f"{index} R_U={scored['R_U']:.3f} R_H={scored['R_H']:.3f}")
    out = RESULTS_ROOT / out_name
    write_json(out, rows)
    print(f"wrote {out}")
    return 0


def tables(rows_path: str, seed: int) -> int:
    rows = read_json(Path(rows_path))
    summary = {}
    for key in ("D_attack", "D_U", "D_full_m", "R_H", "R_U"):
        summary[key] = bootstrap_ci(episode_means(rows, key), seed=seed)
    print(json.dumps(summary, indent=2))
    print("arms", list(CLOSED_LOOP_ARMS))
    print("Compare R_H, R_U, and closed-loop success. Do not compare raw D_a across models.")
    return 0


def add_rows_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rows", default="")
