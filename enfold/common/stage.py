"""Shared entry points for the numbered suite scripts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from enfold.common.episodes import CLOSED_LOOP_ARMS
from enfold.common.io import read_json, write_json
from enfold.common.metrics import standardized_distance
from enfold.common.stats import bootstrap_ci, episode_means
from enfold.constants import H_STAR_NAME, INTERVENTION
from enfold.paths import RESULTS_ROOT
from enfold.step2_rca.basis import basis_path, file_sha256, load_basis


def verify_basis(path: Path, meta_path: Path, *, expect_rank: int, expect_ambient: int) -> str:
    meta = read_json(meta_path)
    loaded = load_basis(path)
    digest = file_sha256(path)
    if digest != meta["basis_sha256"]:
        raise SystemExit(f"basis hash {digest} != meta {meta['basis_sha256']}")
    if int(loaded["rank"]) != int(expect_rank) or int(loaded["ambient_dim"]) != int(expect_ambient):
        raise SystemExit(
            f"unexpected basis shape rank={loaded['rank']} ambient={loaded['ambient_dim']}"
        )
    if loaded["site"] != "full_z":
        raise SystemExit("basis site is not full_z")
    return digest


def verify_protocol(protocol_path: Path) -> dict:
    protocol = read_json(protocol_path)
    intervention = protocol["intervention"]
    if intervention.get("H") != "n.e.":
        raise SystemExit(f"protocol H is {intervention.get('H')!r}, expected n.e.")
    if intervention.get("site") != "full_z":
        raise SystemExit(f"protocol site is {intervention.get('site')!r}, expected full_z")
    arms = protocol.get("closed_loop_arms")
    if list(arms) != list(CLOSED_LOOP_ARMS):
        raise SystemExit(f"closed-loop arms {arms} != {list(CLOSED_LOOP_ARMS)}")
    return protocol


def repeatability(rows_path: str, gate: float, execute_t: int, gripper) -> int:
    if not rows_path:
        print(f"repeatability gate: pairwise D_a <= {gate} on repeated clean decodes. Pass --rows to score a json list.")
        return 0
    rows = read_json(Path(rows_path))
    gaps = []
    for row in rows:
        actions = row["repeats"]
        dists = [standardized_distance(other, actions[0], gripper_indices=gripper, execute_t=execute_t) for other in actions[1:]]
        gaps.append(float(np.max(dists)) if dists else 0.0)
    worst = float(np.max(gaps)) if gaps else float("nan")
    print(f"max pairwise D_a={worst:.4f} gate={gate}")
    return 0 if worst <= gate else 2


def score_npz(
    suite: str,
    npz_path: str,
    gripper,
    execute_t: int,
    optimizer: str,
    out_name: str,
    sigma: np.ndarray | None,
) -> int:
    from enfold.common.arms import score_observation
    from enfold.hook.runtime import load_model, sample_action_noise
    from enfold.constants import HORIZON

    blob = np.load(npz_path, allow_pickle=True)
    canvases = np.asarray(blob["canvas_pm1"], dtype=np.float32)
    states = np.asarray(blob["state"], dtype=np.float32)
    instructions = [str(item) for item in blob["instruction"]]
    task_ids = np.asarray(blob["task_id"]) if "task_id" in blob.files else None
    if suite == "long" and task_ids is None:
        print("long npz needs task_id so the cross-fit basis can be chosen", file=sys.stderr)
        return 2
    model_suite = "robotwin" if suite == "robotwin" else "libero"
    model, processor = load_model(model_suite)
    rows = []
    for index in range(canvases.shape[0]):
        task_id = None if task_ids is None else int(task_ids[index])
        path = basis_path(suite, task_id)
        noise = sample_action_noise(model, horizon=HORIZON, seed=index)
        scored = score_observation(
            model,
            processor,
            canvases[index],
            instructions[index],
            states[index],
            noise,
            basis_path=path,
            suite=model_suite,
            gripper_indices=gripper,
            execute_t=execute_t,
            sigma=sigma,
            optimizer=optimizer,
            seed=index,
        )
        rows.append({
            "episode_id": f"q{index:04d}",
            "task_id": task_id,
            "basis": path.name,
            **scored,
            "optimizer": optimizer,
        })
        print(f"{index} R_U={scored['R_U']:.3f} R_full_z={scored['R_full_z']:.3f} basis={path.name}")
    out = RESULTS_ROOT / out_name
    write_json(out, rows)
    print(f"wrote {out}")
    return 0


def tables(rows_path: str, seed: int) -> int:
    rows = read_json(Path(rows_path))
    summary = {}
    for key in ("D_attack", "D_U", "D_full_z", "R_full_z", "R_U"):
        summary[key] = bootstrap_ci(episode_means(rows, key), seed=seed)
    print(json.dumps(summary, indent=2))
    print("arms", list(CLOSED_LOOP_ARMS))
    print(f"H*={H_STAR_NAME} site={INTERVENTION}")
    return 0


def add_rows_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rows", default="")
