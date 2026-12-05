# Light-WAM

ResWAM on **Light-WAM**. Do not import this package from other model folders.

## Setup

```bash
# from the ResWAM repo root
source lightwam/env.sh

# 1. Official Light-WAM code + checkpoints (not in this repo)
export LIGHTWAM_ROOT=/path/to/Light-WAM
huggingface-cli download l1ziang/lightwam-checkpoints \
  --local-dir "$LIGHTWAM_ROOT/checkpoints/lightwam-checkpoints"
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B \
  --local-dir "$LIGHTWAM_ROOT/checkpoints/Wan-AI/Wan2.1-T2V-1.3B"

# 2. LIBERO
export LIBERO_ROOT=/path/to/LIBERO

# 3. RoboTwin (only for robotwin/)
export ROBOTWIN_ROOT=/path/to/RoboTwin
export ROBOTWIN_ASSETS=/path/to/RoboTwin2.0/assets

source lightwam/env.sh
```

`env.sh` must export `LIGHTWAM_ROOT`, `LIBERO_ROOT`, and (for RoboTwin) `ROBOTWIN_ROOT` / `ROBOTWIN_ASSETS`.

## Frozen sites (do not reselect)

| Suite | \(\mathcal{H}^\star\) | \(U\) | \(D_a\) support \(T\) |
|---|---|---|---|
| Short | `{s8, s16}` | `protocol/short/U64.npz` (k=64, dim 3072) | full decode chunk **32** (env executes 10 / replan) |
| Long | `{s8, s24}` | `protocol/long/U64_A.npz`, `U64_B.npz` | **32** |
| RoboTwin | `{s8, s24}` | `protocol/robotwin/U64.npz` (refit on RoboTwin residuals) | **24** executed / 32 decode |

Intervention tensor: learned-query **pooled adapted** state, before
`LayerFusionCompressor`. Not `fused_world_state`, not backbone tokens.
Short `{s8,s16}` did **not** transfer to Long or RoboTwin; those suites freeze `{s8,s24}`.

## Run

```bash
# Step 1–2 discovery (Short)
python lightwam/step1_identify/00_hook_check.py
python lightwam/step1_identify/01_collect_pairs.py
python lightwam/step1_identify/02_aggregate_gain.py
python lightwam/step1_identify/03_select_H.py
python lightwam/step2_rca/05_fit_U.py

# Held-out confirmation (Short)
python lightwam/short/00_freeze_protocol.py
python lightwam/short/01_repeatability.py
python lightwam/short/03_openloop_pgd.py
python lightwam/short/05_closedloop.py

# Long / RoboTwin
bash lightwam/long/run_chain.sh
bash lightwam/robotwin/run_chain.sh
```

Compare \(R_H\), \(R_U\), closed-loop success — not raw \(D_a\) — across models.
