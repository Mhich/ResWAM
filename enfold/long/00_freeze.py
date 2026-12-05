#!/usr/bin/env python3
"""Check the Long protocol and the two cross-fit bases."""

from __future__ import annotations

import sys

from enfold.common.stage import verify_basis, verify_protocol
from enfold.long.config import AMBIENT_DIM, PROTOCOL_PATH, RANK_K, U_A_META_PATH, U_A_PATH, U_B_META_PATH, U_B_PATH
from enfold.paths import PROTOCOL_SHORT, ensure_sys_path
from enfold.step2_rca.basis import file_sha256

ensure_sys_path()


def main() -> int:
    protocol = verify_protocol(PROTOCOL_PATH)
    digest_a = verify_basis(U_A_PATH, U_A_META_PATH, expect_rank=RANK_K, expect_ambient=AMBIENT_DIM)
    digest_b = verify_basis(U_B_PATH, U_B_META_PATH, expect_rank=RANK_K, expect_ambient=AMBIENT_DIM)
    short = file_sha256(PROTOCOL_SHORT / "U12.npz")
    if len({digest_a, digest_b, short}) != 3:
        print("Long bases are not distinct from each other and from Short", file=sys.stderr)
        return 2
    if protocol["U"]["sha256"]["A"] != digest_a or protocol["U"]["sha256"]["B"] != digest_b:
        print("PROTOCOL.json hashes do not match the npz files", file=sys.stderr)
        return 2
    print(f"frozen ok H={protocol['intervention']['H']} site=full_z k={RANK_K} cross-fit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
