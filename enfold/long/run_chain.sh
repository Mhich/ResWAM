#!/usr/bin/env bash
# LIBERO-Long chain: freeze, held-out PGD, reverse, MI/APGD, closed loop, tables.
# Source enfold/env.sh first. Pass the held-out npz as $1 (canvas_pm1, state,
# instruction, task_id). Pass paired full_z as optional $2.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
: "${ENFOLD_ROOT:?set ENFOLD_ROOT to the official Enfold checkout}"
: "${LIBERO_ROOT:?set LIBERO_ROOT to the official LIBERO checkout}"

PY="${PYTHON:-python}"
NPZ="${1:?pass a held-out npz (canvas_pm1, state, instruction, task_id)}"
PAIRS="${2:-}"
cd "$ROOT"

"$PY" -u enfold/long/00_freeze.py
"$PY" -u enfold/long/01_heldout_pgd.py --npz "$NPZ"
if [[ -n "$PAIRS" ]]; then
  "$PY" -u enfold/long/02_reverse.py --pairs "$PAIRS" --task-id 0
fi
"$PY" -u enfold/long/03_mi_apgd.py --npz "$NPZ" --optimizer mifgsm
"$PY" -u enfold/long/03_mi_apgd.py --npz "$NPZ" --optimizer apgd
"$PY" -u enfold/long/04_closedloop.py
"$PY" -u enfold/long/05_tables.py --rows "${RESWAM_RESULTS:-$ROOT/enfold/results}/long/heldout_pgd.json"
