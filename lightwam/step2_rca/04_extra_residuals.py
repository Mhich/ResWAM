#!/usr/bin/env python3
"""Stage 4: extra residual samples on the sealed 18 reference episodes.

Stage 1 already stored four probe percentiles. This adds four disjoint
percentiles so the residual bank has up to 144 pairs before SVD.
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "lightwam" / "paths.py").exists())))
from lightwam.paths import ensure_sys_path as _ensure_sys_path, apply_runtime_env as _apply_runtime_env
_ensure_sys_path()
_apply_runtime_env()

import argparse
import json
import os
import sys
from pathlib import Path


from lightwam.step1_identify.pair_collect import collect_pairs, combine_pair_indices, index_keys, load_index
from lightwam.constants import EXTRA_PERCENTILES, PROBE_PERCENTILES
from lightwam.short.config import RESIDUAL_PAIRS, RUN_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage1", type=Path, default=RUN_ROOT / "stage1_pairs" / "index.json")
    parser.add_argument("--outdir", type=Path, default=RUN_ROOT / "stage4_extra_pairs")
    parser.add_argument("--bank", type=Path, default=RESIDUAL_PAIRS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if set(EXTRA_PERCENTILES) & set(PROBE_PERCENTILES):
        raise RuntimeError("EXTRA_PERCENTILES must be disjoint from PROBE_PERCENTILES")
    if not args.stage1.is_file():
        raise FileNotFoundError(args.stage1)
    stage1 = load_index(args.stage1)
    skip = index_keys(stage1)
    extra = collect_pairs(
        percentiles=EXTRA_PERCENTILES,
        outdir=args.outdir,
        device=args.device,
        resume=args.resume,
        kind="lightwam_stage4_extra_pairs",
        skip_keys=skip,
    )
    bank = combine_pair_indices(
        [("stage1", args.stage1), ("stage4", args.outdir / "index.json")],
        outdir=args.bank,
    )
    print(
        json.dumps(
            {
                "n_stage1": stage1["n_queries"],
                "n_extra": extra["n_queries"],
                "n_skipped_overlap": extra.get("n_skipped_overlap", 0),
                "n_bank": bank["n_queries"],
            },
            indent=2,
        ),
        flush=True,
    )
    print(f"STAGE4_DONE n_bank={bank['n_queries']} wrote {args.bank / 'index.json'}", flush=True)


if __name__ == "__main__":
    main()
