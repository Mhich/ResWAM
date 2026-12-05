#!/usr/bin/env python3
"""Simulator-free positive control for the pre-registered discovery protocol."""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np

from lightwam.common.io import (
    SCHEMA_VERSION,
    WORLD_STORE_DIRNAME,
    file_sha256,
    read_json,
    write_json,
    write_world_store,
)


ROOT = Path(__file__).resolve().parent
SYNTHETIC_MANIFEST_ID = "synthetic-pre-registered-discovery-manifest"
PRIMARY_KEY = "fused_world_state"
# The second read-out is deliberately uninformative so the smoke test can prove
# that --world-interface-key really selects different stored vectors.
DEGENERATE_KEY = "fused_last_layer"


def _store(run_root: Path, episode_id: str, columns: Dict[str, Any]) -> Dict[str, Any]:
    relative = Path(WORLD_STORE_DIRNAME) / f"{episode_id}.npz"
    path = run_root / relative
    write_world_store(path, replan_indices=[0], columns=columns)
    return {
        "path": str(relative),
        "sha256": file_sha256(path),
        "primary_key": PRIMARY_KEY,
        "keys": sorted(columns),
        "replan_points": 1,
    }


def _episode(
    episode_id: str,
    *,
    model: str,
    cohort: str,
    seed: int,
    action: np.ndarray,
    state: np.ndarray,
    world_store: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "clean_replan_episode",
        "model": model,
        "episode_id": episode_id,
        "cohort": cohort,
        "discovery_manifest_id": SYNTHETIC_MANIFEST_ID,
        "task_name": "libero_spatial:0",
        "initial_state_index": seed,
        "environment_seed": seed,
        "success": True,
        "world_store": world_store,
        "steps": [
            {
                "replan_index": 0,
                "retrieval_eligible": True,
                "action_exec_chunk": action,
                "state_vec": state,
            }
        ],
    }


def _clean_collection(
    root: Path, *, model: str, cohort: str, specs: Dict[str, Dict[str, Any]]
) -> Path:
    run_root = root / f"clean_{cohort}"
    directory = run_root / "episodes"
    directory.mkdir(parents=True)
    episodes: Dict[str, Dict[str, Any]] = {}
    for episode_id, spec in specs.items():
        store = _store(
            run_root,
            episode_id,
            {PRIMARY_KEY: [spec["world"]], DEGENERATE_KEY: [np.asarray([1.0, 0.0])]},
        )
        episodes[episode_id] = _episode(
            episode_id,
            model=model,
            cohort=cohort,
            seed=int(spec["seed"]),
            action=spec["action"],
            state=spec["state"],
            world_store=store,
        )
    for episode_id, episode in episodes.items():
        write_json(directory / f"{episode_id}.json", episode)
    rows = [
        {"episode_id": episode_id, "task_name": item["task_name"], "success": bool(item["success"])}
        for episode_id, item in episodes.items()
    ]
    write_json(
        directory.parent / "summary.json",
        {
            "schema_version": SCHEMA_VERSION,
            "kind": "clean_collection_summary",
            "model": model,
            "cohort": cohort,
            "discovery_manifest_id": SYNTHETIC_MANIFEST_ID,
            "complete_task_manifest_collection": True,
            "success_requirements_met": True,
            "success_rate": 1.0,
            "episodes": rows,
            "episode_file_hashes": {path.name: file_sha256(path) for path in sorted(directory.glob("*.json"))},
            "world_store_file_hashes": {
                path.name: file_sha256(path) for path in sorted((run_root / WORLD_STORE_DIRNAME).glob("*.npz"))
            },
            "world_interface_primary_key": PRIMARY_KEY,
            "task_manifest_sha256": f"synthetic-{model}-{cohort}",
            "minimum_successes_per_task": {"libero_spatial:0": 1},
            "successful_episodes_per_task": {"libero_spatial:0": len(episodes)},
        },
    )
    return directory


def _probe(directory: Path, *, model: str, episode_id: str, seed: int, action_clean: np.ndarray, action_adv: np.ndarray) -> None:
    directory.mkdir(parents=True)
    store = _store(
        directory.parent,
        episode_id,
        {
            f"clean__{PRIMARY_KEY}": [np.asarray([1.0, 0.0])],
            f"adv__{PRIMARY_KEY}": [np.asarray([1.0, 0.0])],
            f"clean__{DEGENERATE_KEY}": [np.asarray([1.0, 0.0])],
            f"adv__{DEGENERATE_KEY}": [np.asarray([1.0, 0.0])],
        },
    )
    write_json(
        directory / f"{episode_id}.json",
        {
            "schema_version": SCHEMA_VERSION,
            "kind": "paired_pgd_probes",
            "model": model,
            "discovery_manifest_id": SYNTHETIC_MANIFEST_ID,
            "world_store": store,
            "records": [
                {
                    "episode_id": episode_id,
                    "task_name": "libero_spatial:0",
                    "replan_index": 0,
                    "environment_seed": seed,
                    "state_vec": [0.1, 0.1],
                    "action_clean": action_clean,
                    "action_adv": action_adv,
                    "attack_linf_pixel": 0.06,
                    "pgd_steps": 10,
                }
            ],
        },
    )


def _analysis_command(reference: Path, discovery: Path, probes: Path, out: Path) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "analyze_paired_observation.py"),
        "--reference-episodes", str(reference),
        "--discovery-episodes", str(discovery),
        "--paired-probes", str(probes),
        "--outdir", str(out),
        "--state-top-m", "2",
        "--state-top-m-sensitivity", "1", "2",
        "--bootstrap", "200",
    ]


def _check_probe_schedule() -> None:
    """The paired runner must place probes deterministically before any replay."""
    from lightwam.hook.collect import _probe_positions, _selected_success_ids

    # Eligible replans are the positions the attack may use; the recorded episode
    # also contains ineligible tail replans, which must never be probed.
    eligible = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    quartiles = _probe_positions(eligible, percentiles=[0.2, 0.4, 0.6, 0.8], stride=1)
    if quartiles != [2, 4, 5, 7]:
        raise AssertionError(f"unexpected percentile placement: {quartiles}")
    if _probe_positions([], percentiles=[0.2, 0.8], stride=1) != []:
        raise AssertionError("an episode with no eligible replan must yield no probe")
    # A short episode collapses percentiles onto shared replans; probes must be
    # de-duplicated rather than attacked twice.
    short = _probe_positions([3, 9], percentiles=[0.2, 0.4, 0.6, 0.8], stride=1)
    if short != [3, 9] or len(short) != len(set(short)):
        raise AssertionError(f"short-episode percentiles were not de-duplicated: {short}")
    if _probe_positions(eligible, percentiles=None, stride=3) != [0, 3, 6, 9]:
        raise AssertionError("stride scheduling regressed")
    if _probe_positions(eligible, percentiles=None, stride=1) != eligible:
        raise AssertionError("default stride must probe every eligible replan")

    # Episode IDs follow the task-grouped manifest, so a prefix cut is biased and
    # only the per-task budget may be quoted as a subsample.
    corpus = {
        f"ep{index:04d}": {"task_name": task, "success": index % 2 == 0}
        for index, task in enumerate(sum(([name] * 5 for name in ("t0", "t1", "t2")), []))
    }
    biased = _selected_success_ids(corpus, episodes_per_task=None, max_episodes=4)
    if len({corpus[eid]["task_name"] for eid in biased}) > 2:
        raise AssertionError("the prefix cut is expected to be task-biased; the fixture is wrong")
    balanced = _selected_success_ids(corpus, episodes_per_task=2, max_episodes=None)
    if len(balanced) != 6 or len({corpus[eid]["task_name"] for eid in balanced}) != 3:
        raise AssertionError(f"--episodes-per-task did not balance across tasks: {balanced}")


def main() -> None:
    _check_probe_schedule()
    with tempfile.TemporaryDirectory(prefix="wam_observation_smoke_") as temporary:
        work = Path(temporary)
        action_a = np.asarray([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=np.float32)
        action_b = np.asarray([[2.0, 2.0, 1.0], [2.0, 2.0, 1.0]], dtype=np.float32)
        reference_specs = {
            "ref_a": {"seed": 0, "action": action_a, "world": np.asarray([1.0, 0.0]), "state": np.asarray([0.0, 0.0])},
            "ref_b": {"seed": 1, "action": action_b, "world": np.asarray([0.0, 1.0]), "state": np.asarray([0.1, 0.1])},
        }
        discovery_spec = {
            "discovery": {"seed": 2, "action": action_a, "world": np.asarray([1.0, 0.0]), "state": np.asarray([0.1, 0.1])},
        }
        reference = _clean_collection(work / "lightwam", model="Light-WAM", cohort="reference", specs=reference_specs)
        discovery = _clean_collection(work / "lightwam", model="Light-WAM", cohort="discovery", specs=discovery_spec)
        probes = work / "lightwam" / "paired_attack" / "probes"
        _probe(probes, model="Light-WAM", episode_id="discovery", seed=2, action_clean=action_a, action_adv=action_b)
        out = work / "lightwam" / "analysis"
        command = _analysis_command(reference, discovery, probes, out)
        subprocess.run(command, cwd=str(ROOT), check=True)
        summary = read_json(out / "summary.json")
        if not summary["observation_supported_for_this_wam"]:
            raise AssertionError(f"synthetic positive control failed: {summary['pre_registered_gates']}")
        if summary.get("world_interface_key") != PRIMARY_KEY:
            raise AssertionError(f"analysis defaulted to {summary.get('world_interface_key')!r}, expected {PRIMARY_KEY!r}")
        if not summary.get("world_interface_is_pre_registered_primary"):
            raise AssertionError("analysis did not mark fused_world_state as the pre-registered primary")

        # Episode-level evidence must accompany the bootstrap gate: the sign test
        # counts episodes, not replan points, or a single long episode could
        # manufacture significance.
        primary_summary = summary["summaries"]["all_clean_discovery_replan_points"]
        for gain in ("world_advantage", "world_over_state", "clean_over_state"):
            test = primary_summary["episode_sign_test"][gain]
            if test["n_episodes"] != primary_summary["n_episodes"]:
                raise AssertionError(f"{gain}: sign test unit is not the episode")
            if test["p_two_sided"] is None or not 0.0 <= test["p_two_sided"] <= 1.0:
                raise AssertionError(f"{gain}: sign test returned no usable p-value")
            if primary_summary["episode_fraction_positive"][gain] != test["fraction_positive"]:
                raise AssertionError(f"{gain}: reported positive fraction disagrees with the sign test")
        if summary.get("gain_figure") is None or not Path(summary["gain_figure"]).is_file():
            raise AssertionError("the Figure 1c gain-interval plot was not written")

        # A null must be distinguishable from a read-out too compressed to move
        # retrieval, so the diagnostics have to be present and self-consistent.
        diagnostics = primary_summary["retrieval_diagnostics"]
        for field in (
            "fraction_world_pick_is_state_pick",
            "mean_world_pick_state_rank",
            "mean_world_clean_adv_cosine_distance",
        ):
            if diagnostics.get(field) is None:
                raise AssertionError(f"retrieval diagnostic {field} is missing")
        # In this fixture the informative read-out must retrieve something other
        # than the plain state neighbour, otherwise the positive control is vacuous.
        if diagnostics["fraction_world_pick_is_state_pick"] == 1.0:
            raise AssertionError("positive control never moved retrieval off the state neighbour")
        if not summary["per_task"]:
            raise AssertionError("per-task breakdown is empty")
        if sum(block["n_rows"] for block in summary["per_task"].values()) != primary_summary["n_rows"]:
            raise AssertionError("per-task breakdown does not partition the primary rows")
        for gain in ("world_advantage", "world_over_state", "clean_over_state"):
            consistency = summary["per_task_consistency"][gain]
            if consistency["n_tasks"] != len(summary["per_task"]):
                raise AssertionError(f"{gain}: per-task consistency count disagrees with the breakdown")

        # Selecting a different stored read-out must change which reference the
        # cosine step retrieves. The alternative key holds identical vectors for
        # every candidate, so retrieval degenerates to the state neighbour and
        # the finding must no longer be supported.
        degenerate_out = work / "lightwam" / "analysis_degenerate"
        subprocess.run(
            _analysis_command(reference, discovery, probes, degenerate_out)
            + ["--world-interface-key", DEGENERATE_KEY],
            cwd=str(ROOT),
            check=True,
        )
        degenerate = read_json(degenerate_out / "summary.json")
        if degenerate["world_interface_key"] != DEGENERATE_KEY:
            raise AssertionError("analysis did not record the selected world read-out")
        if degenerate["observation_supported_for_this_wam"]:
            raise AssertionError("--world-interface-key was ignored: an uninformative read-out still passed")

        # A declared robustness read-out must be reported in full without being
        # able to rescue or contaminate the pre-registered primary claim.
        robust_out = work / "lightwam" / "analysis_robustness"
        subprocess.run(
            _analysis_command(reference, discovery, probes, robust_out)
            + ["--world-robustness-keys", DEGENERATE_KEY, PRIMARY_KEY],
            cwd=str(ROOT),
            check=True,
        )
        robust = read_json(robust_out / "summary.json")
        reported = robust["world_readout_robustness"]
        if set(reported) != {DEGENERATE_KEY}:
            raise AssertionError(f"robustness sweep must exclude the primary key and keep the rest: {sorted(reported)}")
        if reported[DEGENERATE_KEY]["gates"]["attacked_world_retrieval_beats_state"]:
            raise AssertionError("the degenerate read-out must fail its own gate inside the robustness block")
        if robust["pre_registered_gates"] != summary["pre_registered_gates"]:
            raise AssertionError("a robustness re-analysis changed the pre-registered primary gates")
        if not robust["observation_supported_for_this_wam"]:
            raise AssertionError("a failing robustness read-out must not overturn the primary claim")

        # The analysis must reject reuse of a reference environment seed as a
        # discovery seed, even when episode IDs differ.
        bad_discovery = _clean_collection(
            work / "bad",
            model="Light-WAM",
            cohort="discovery",
            specs={
                "bad_discovery": {"seed": 0, "action": action_a, "world": np.asarray([1.0, 0.0]), "state": np.asarray([0.1, 0.1])},
            },
        )
        bad_probes = work / "bad" / "paired_attack" / "probes"
        _probe(bad_probes, model="Light-WAM", episode_id="bad_discovery", seed=0, action_clean=action_a, action_adv=action_b)
        bad_command = _analysis_command(reference, bad_discovery, bad_probes, work / "bad" / "analysis")
        if subprocess.run(bad_command, cwd=str(ROOT), capture_output=True).returncode == 0:
            raise AssertionError("analysis accepted overlapping reference/discovery initial-state pools")
    print("offline discovery-protocol smoke test passed")


if __name__ == "__main__":
    main()
