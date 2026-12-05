"""Fast-WAM MoT video-KV hook.

Reads and writes ``world_effect``: action-visible video values in the MoT cache.
Does not pool adapted states and does not read a present-only action token.
"""

from fastwam.hook.world_effect import (
    concat_world_effect,
    split_world_effect,
    world_effect_from_values,
)

__all__ = [
    "concat_world_effect",
    "split_world_effect",
    "world_effect_from_values",
]
