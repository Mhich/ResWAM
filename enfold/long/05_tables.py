#!/usr/bin/env python3
"""Bootstrap the Long rows."""

from __future__ import annotations

import argparse
import sys

from enfold.common.stage import tables
from enfold.paths import ensure_sys_path

ensure_sys_path()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", required=True)
    parser.add_argument("--seed", type=int, default=20260920)
    args = parser.parse_args()
    return tables(args.rows, args.seed)


if __name__ == "__main__":
    sys.exit(main())
