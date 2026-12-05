#!/usr/bin/env bash
# Source this from the repo root (the directory that contains fastwam/).
# Official Fast-WAM / LIBERO / RoboTwin checkouts are not in this repository.

_RESWAM_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RESWAM_ROOT="$(cd "${_RESWAM_ENV_DIR}/.." && pwd)"
export PYTHONPATH="${RESWAM_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# --- edit these to your local checkouts ---
export FASTWAM_ROOT="${FASTWAM_ROOT:-}"
export FASTWAM_CKPT_DIR="${FASTWAM_CKPT_DIR:-${FASTWAM_ROOT:+$FASTWAM_ROOT/checkpoints/fastwam_release}}"
export LIBERO_ROOT="${LIBERO_ROOT:-}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${LIBERO_ROOT:+$LIBERO_ROOT/.libero}}"
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${FASTWAM_ROOT:+$FASTWAM_ROOT/third_party/RoboTwin}}"
export ROBOTWIN_ASSETS="${ROBOTWIN_ASSETS:-}"

export RESWAM_RESULTS="${RESWAM_RESULTS:-$RESWAM_ROOT/fastwam/results}"
export RESWAM_DATA="${RESWAM_DATA:-$RESWAM_ROOT/fastwam/data}"

export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"
if [[ -n "${FASTWAM_ROOT}" ]]; then
  export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-$FASTWAM_ROOT/checkpoints}"
fi
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

mkdir -p "$RESWAM_RESULTS" "$RESWAM_DATA"

echo "RESWAM_ROOT=$RESWAM_ROOT"
echo "FASTWAM_ROOT=${FASTWAM_ROOT:-<unset>}"
echo "FASTWAM_CKPT_DIR=${FASTWAM_CKPT_DIR:-<unset>}"
echo "LIBERO_ROOT=${LIBERO_ROOT:-<unset>}"
echo "ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-<unset>}"
