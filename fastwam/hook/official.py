"""Import the official Fast-WAM package without replacing this one.

Both trees use the top-level name ``fastwam``. Callers that need the official
classes enter :func:`use_official_fastwam`, then this package is put back.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Iterator

from fastwam.paths import require_fastwam_root


@contextmanager
def use_official_fastwam() -> Iterator[None]:
    root = require_fastwam_root()
    # src must be ahead of this repo. An editable install may already list it later.
    front = [str(root / "src"), str(root / "experiments" / "libero")]
    stash = {
        key: sys.modules.pop(key)
        for key in list(sys.modules)
        if key == "fastwam" or key.startswith("fastwam.")
    }
    saved_path = list(sys.path)
    for extra in reversed(front):
        while extra in sys.path:
            sys.path.remove(extra)
        sys.path.insert(0, extra)
    try:
        yield
    finally:
        for key in list(sys.modules):
            if key == "fastwam" or key.startswith("fastwam."):
                del sys.modules[key]
        sys.modules.update(stash)
        sys.path[:] = saved_path
