#!/usr/bin/env bash
# LIBERO-Long chain: freeze, held-out PGD, reverse, MI/APGD, closed loop, tables.
# Source fastwam/env.sh first. Pass the held-out npz as $1.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
: "${FASTWAM_ROOT:?set FASTWAM_ROOT to the official Fast-WAM checkout}"
: "${LIBERO_ROOT:?set LIBERO_ROOT to the official LIBERO checkout}"

PY="${PYTHON:-python}"
NPZ="${1:?pass a held-out npz (canvas_pm1, state, instruction)}"
PAIRS="${2:-}"
cd "$ROOT"

"$PY" -u fastwam/long/00_freeze.py
"$PY" -u fastwam/long/01_heldout_pgd.py --npz "$NPZ"
if [[ -n "$PAIRS" ]]; then
  "$PY" -u fastwam/long/02_reverse.py --pairs "$PAIRS"
fi
"$PY" -u fastwam/long/03_mi_apgd.py --npz "$NPZ" --optimizer mifgsm
"$PY" -u fastwam/long/03_mi_apgd.py --npz "$NPZ" --optimizer apgd
"$PY" -u fastwam/long/04_closedloop.py
"$PY" -u fastwam/long/05_tables.py --rows "${RESWAM_RESULTS:-$ROOT/fastwam/results}/long/heldout_pgd.json"
