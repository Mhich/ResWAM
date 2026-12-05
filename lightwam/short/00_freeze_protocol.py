#!/usr/bin/env python3
"""Write the frozen Short PROTOCOL.json."""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from lightwam.short.config import (  # noqa: E402
    ACTION_SCALE_PATH,
    AMBIENT_DIM,
    ATTACK_RANDOM_START,
    ATTACK_STEPS,
    CHECKPOINTS,
    DISCOVERY_CALIBRATION,
    DISCOVERY_PREMISE,
    DISCOVERY_REFERENCE,
    EPSILON_PIXEL,
    EVAL_CLOSEDLOOP,
    EVAL_OPENLOOP,
    EXECUTE_ACTIONS,
    GRIPPER_INDEX,
    H_ALTERNATIVES,
    H_SINGLES,
    H_STAR,
    HORIZON,
    LEVELS,
    L0_REPEAT_GATE,
    POSITION_DOFS,
    PROBE_PERCENTILES,
    PROTOCOL_PATH,
    RANDOM_BASIS_SEED,
    RANK_K,
    SCHEMA_VERSION,
    SOURCE_NAME,
    STEP_SIZE_PIXEL,
    U64_META_PATH,
    U64_PATH,
    WORLD_INTERFACE_KEY,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_info(path: Path) -> dict:
    st = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(st.st_size),
        "sha256": _sha256(path),
    }


def main() -> None:
    u64_meta = json.loads(U64_META_PATH.read_text())
    try:
        import mujoco

        mujoco_version = mujoco.__version__
    except Exception as exc:  # noqa: BLE001
        mujoco_version = f"unavailable:{exc}"

    libero_version = "unknown"
    try:
        import importlib.metadata

        libero_version = importlib.metadata.version("libero")
    except Exception:
        pass

    hook_audit = {
        "intervention_tensor": "pooled adapted state s_ℓ via StateFusionActionExpert._pool_source_tokens",
        "source_name": SOURCE_NAME,
        "levels": list(LEVELS),
        "tensor_name_map": {
            "s8": "pooled adapted at adapter layer 8, before LayerFusionCompressor",
            "s16": "pooled adapted at adapter layer 16, before LayerFusionCompressor",
            "s24": "pooled adapted at adapter layer 24, before LayerFusionCompressor",
        },
        "hook_position": "post-adapter adapted tokens → learned-query pooling → intervene on full pooled vector",
        "NOT_intervened": [
            "pre-adapter backbone tokens",
            "post-compressor fused state",
            "action query only",
            "token subset of adapted sequence",
        ],
        "tensor_shape": {
            "pooled_s_ell": "[B=1, D=1536]",
            "H_star_joint": f"[D={AMBIENT_DIM}] concat(s8,s16)",
        },
        "matches_discovery_stages_0_6": True,
        "code_path": "lightwam/hook/pooled_states.py::pool_adapted / capture_forward(replace_pooled=...)",
    }

    protocol = {
        "schema_version": SCHEMA_VERSION,
        "role": "lightwam_reswam_confirmation",
        "experiments": ["L0", "L2", "L3", "L4", "L6"],
        "not_run": [],
        "model": {
            "name": "Light-WAM",
            "action_decoder": "StateFusionActionExpert (learned-query pooling + direct action chunk)",
            "checkpoints": {k: _file_info(v) for k, v in CHECKPOINTS.items()},
        },
        "action_normalization": _file_info(ACTION_SCALE_PATH),
        "environment": {
            "suite": ["libero_goal:0", "libero_object:0", "libero_spatial:0"],
            "mujoco_version": mujoco_version,
            "libero_version": libero_version,
            "contract_root": "lightwam/hook",
        },
        "observation": {
            "cameras": "official Light-WAM sim_libero.yaml (agentview + eye_in_hand as deployed)",
            "image_normalization": "model input normalized to [-1,1]; attack ε applied in [0,1] RGB then ×2",
            "resize": "processor/ckpt default",
        },
        "attack": {
            "epsilon_pixel": EPSILON_PIXEL,
            "step_size_pixel": STEP_SIZE_PIXEL,
            "steps": ATTACK_STEPS,
            "random_start": ATTACK_RANDOM_START,
            "optimizers": ["pgd", "mifgsm", "apgd"],
            "objectives": {
                "action_mse": "mean square on continuous raw action dims excluding gripper",
                "position_l2": {
                    "definition": "mean square on continuous positional DoFs only",
                    "dofs": list(POSITION_DOFS),
                },
            },
            "attacked_cameras": "all visual inputs consumed by the deployed observation encoder",
        },
        "action_metric": {
            "name": "D_a",
            "definition": "RMS standardized continuous action distance via lightwam.common.io.standardized_action_distance",
            "gripper": "excluded from D_a; recorded separately as gripper disagreement / timing diagnostics",
            "gripper_index": GRIPPER_INDEX,
            "execute_actions": EXECUTE_ACTIONS,
            "horizon": HORIZON,
            "cross_model_note": "Do not compare raw D_a across FastWAM vs LightWAM; compare R_H / R_U / closed-loop SR",
        },
        "intervention": hook_audit,
        "H_star": {
            "levels": list(H_STAR),
            "source": "discovery closed-loop calibration 9/9; offline D≈0.139",
            "alternatives_same_cardinality": [list(x) for x in H_ALTERNATIVES],
            "singles": [list(x) for x in H_SINGLES],
            "privileged_upper_bound": list(LEVELS),
        },
        "U64": {
            **u64_meta,
            "path": str(U64_PATH),
            "random_basis": {
                "ambient": AMBIENT_DIM,
                "rank": RANK_K,
                "seed": RANDOM_BASIS_SEED,
                "construction": "Gaussian then QR in joint ambient; orthonormal rows",
            },
            "relative_rank": RANK_K / AMBIENT_DIM,
        },
        "episodes": {
            "discovery_reference": DISCOVERY_REFERENCE,
            "discovery_calibration_closed_loop": DISCOVERY_CALIBRATION,
            "eval_openloop": EVAL_OPENLOOP,
            "eval_closedloop": EVAL_CLOSEDLOOP,
            "disjointness": "discovery (reference+calibration) ∩ heldout = empty by LIBERO init-state construction; openloop ∩ closedloop = empty by ID split within heldout",
            "probe_percentiles": list(PROBE_PERCENTILES),
        },
        "L0": {
            "n_queries": 6,
            "n_repeat": 3,
            "gate_max_pairwise_Da": L0_REPEAT_GATE,
            "require": "repeat_noise << attack_effect",
        },
        "statistics": {
            "unit": "episode",
            "query_aggregation": "mean within episode, then bootstrap episodes",
            "bootstrap": {"n": 5000, "seed": 20260920, "ci": "95%"},
        },
        "stop_rules": {
            "L0_fail": "stop; do not continue to later stages",
            "L2_fail": "do not reselect layers",
            "L4_PGD_fail": "skip the other optimizers",
            "L3_fail": "do not refit U or reselect H*",
            "L6_fail": "do not reselect H* or refit U",
            "forbidden_on_fail": ["reselect_H_star", "refit_U", "rechoose_rank", "retune_attack"],
        },
        "discovery_premise_not_heldout": DISCOVERY_PREMISE,
        "world_interface_key": WORLD_INTERFACE_KEY,
        "output_tree": str(PROTOCOL_PATH.parent.parent),
    }

    PROTOCOL_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROTOCOL_PATH.write_text(json.dumps(protocol, indent=2))
    print(f"wrote {PROTOCOL_PATH}")
    print(json.dumps({"U64_hash": u64_meta["basis_hash_sha256"], "ckpt_hashes": {k: protocol["model"]["checkpoints"][k]["sha256"][:16] for k in CHECKPOINTS}}, indent=2))


if __name__ == "__main__":
    main()
