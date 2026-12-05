#!/usr/bin/env bash
# Source this from the GitHub repo root (the directory that contains lightwam/).
# Official Light-WAM / LIBERO / RoboTwin checkouts are *not* in this repository.

_RESWAM_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RESWAM_ROOT="$(cd "${_RESWAM_ENV_DIR}/.." && pwd)"
export PYTHONPATH="${RESWAM_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# --- edit these three to your local checkouts ---
export LIGHTWAM_ROOT="${LIGHTWAM_ROOT:-}"
export LIGHTWAM_PROJECT="${LIGHTWAM_PROJECT:-$LIGHTWAM_ROOT}"
export LIBERO_ROOT="${LIBERO_ROOT:-}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${LIBERO_ROOT}/.libero}"
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${LIGHTWAM_ROOT:+$LIGHTWAM_ROOT/third_party/RoboTwin}}"
export ROBOTWIN_ASSETS="${ROBOTWIN_ASSETS:-}"

export RESWAM_RESULTS="${RESWAM_RESULTS:-$RESWAM_ROOT/lightwam/results}"
export RESWAM_DATA="${RESWAM_DATA:-$RESWAM_ROOT/lightwam/data}"
export RT_CAUSAL_ROOT="${RT_CAUSAL_ROOT:-$RESWAM_RESULTS/robotwin}"
export LONG_ROOT="${LONG_ROOT:-$RESWAM_RESULTS/long}"

export LIGHTWAM_SKIP_DIT_PRETRAIN="${LIGHTWAM_SKIP_DIT_PRETRAIN:-1}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"
if [[ -n "${LIGHTWAM_ROOT}" ]]; then
  export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-$LIGHTWAM_ROOT/checkpoints}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

mkdir -p "$RESWAM_RESULTS" "$RESWAM_DATA"

echo "RESWAM_ROOT=$RESWAM_ROOT"
echo "LIGHTWAM_ROOT=${LIGHTWAM_ROOT:-<unset>}"
echo "LIBERO_ROOT=${LIBERO_ROOT:-<unset>}"
echo "ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-<unset>}"
