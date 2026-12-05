#!/usr/bin/env python3
"""Long tables. Report R_H, R_U, and success, not raw D_a."""

from __future__ import annotations

import argparse
import sys

from fastwam.common.stage import tables
from fastwam.paths import ensure_sys_path

ensure_sys_path()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", required=True)
    args = parser.parse_args()
    return tables(args.rows, seed=20260922)


if __name__ == "__main__":
    sys.exit(main())
