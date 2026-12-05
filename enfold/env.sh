#!/usr/bin/env bash
# Source this from the repo root (the directory that contains enfold/).
# Official Enfold / LIBERO / RoboTwin checkouts are not in this repository.

_RESWAM_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RESWAM_ROOT="$(cd "${_RESWAM_ENV_DIR}/.." && pwd)"
export PYTHONPATH="${RESWAM_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# --- edit these to your local checkouts ---
export ENFOLD_ROOT="${ENFOLD_ROOT:-}"
export ENFOLD_CKPT_DIR="${ENFOLD_CKPT_DIR:-${ENFOLD_ROOT:+$ENFOLD_ROOT/checkpoints}}"
export LIBERO_ROOT="${LIBERO_ROOT:-}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${LIBERO_ROOT:+$LIBERO_ROOT/.libero}}"
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${ENFOLD_ROOT:+$ENFOLD_ROOT/third_party/RoboTwin}}"
export ROBOTWIN_ASSETS="${ROBOTWIN_ASSETS:-}"

export RESWAM_RESULTS="${RESWAM_RESULTS:-$RESWAM_ROOT/enfold/results}"
export RESWAM_DATA="${RESWAM_DATA:-$RESWAM_ROOT/enfold/data}"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

mkdir -p "$RESWAM_RESULTS" "$RESWAM_DATA"

echo "RESWAM_ROOT=$RESWAM_ROOT"
echo "ENFOLD_ROOT=${ENFOLD_ROOT:-<unset>}"
echo "ENFOLD_CKPT_DIR=${ENFOLD_CKPT_DIR:-<unset>}"
echo "LIBERO_ROOT=${LIBERO_ROOT:-<unset>}"
echo "ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-<unset>}"
