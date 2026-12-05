#!/usr/bin/env python3
"""Lock Long to S18 and the frozen LIBERO U512. Does not refit."""

from __future__ import annotations

import sys

from fastwam.common.stage import verify_protocol
from fastwam.long.config import PROTOCOL_PATH, U512_META_PATH, U512_PATH
from fastwam.paths import PROTOCOL_SHORT, ensure_sys_path

ensure_sys_path()


def main() -> int:
    return verify_protocol(
        PROTOCOL_PATH, U512_PATH, U512_META_PATH,
        expect_match=PROTOCOL_SHORT / "U512.npz",
        expect_differ=None,
    )


if __name__ == "__main__":
    sys.exit(main())
