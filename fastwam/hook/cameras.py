"""RGB layouts the released Fast-WAM checkpoints actually consume.

LIBERO: two 224 views concatenated horizontally to 224x448.
RoboTwin: three cameras composed into the official 384x320 canvas
(head 256x320 on top; left and right wrists 128x160 on the bottom).

Attacks are applied on that canvas, which is every RGB pixel the policy eats.
Pixel budget is L_inf in [0, 1]; the model sees the same tensor mapped to [-1, 1].
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from fastwam.constants import (
    LIBERO_CANVAS_HW,
    LIBERO_VIEW_HW,
    ROBOTWIN_CANVAS_HW,
    ROBOTWIN_HEAD_HW,
    ROBOTWIN_WRIST_HW,
)


def _resize_rgb(image: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of an RGB uint8 or float image to ``(H, W)``."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected HWC RGB, got {image.shape}")
    height, width = int(hw[0]), int(hw[1])
    if image.shape[0] == height and image.shape[1] == width:
        return image
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Pillow is required to resize camera views") from exc
    if np.issubdtype(image.dtype, np.floating):
        array = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
    else:
        array = np.asarray(image, dtype=np.uint8)
    resized = Image.fromarray(array).resize((width, height), resample=Image.BILINEAR)
    return np.asarray(resized)


def compose_libero(agentview: np.ndarray, wrist: np.ndarray) -> np.ndarray:
    """Return uint8 canvas ``[224, 448, 3]``."""
    primary = _resize_rgb(agentview, LIBERO_VIEW_HW)
    hand = _resize_rgb(wrist, LIBERO_VIEW_HW)
    canvas = np.concatenate([primary, hand], axis=1)
    if canvas.shape[:2] != LIBERO_CANVAS_HW:
        raise RuntimeError(f"LIBERO canvas {canvas.shape} != {LIBERO_CANVAS_HW}")
    return np.asarray(canvas, dtype=np.uint8)


def compose_robotwin(head: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return uint8 canvas ``[384, 320, 3]`` matching the released policy."""
    top = _resize_rgb(head, ROBOTWIN_HEAD_HW)
    wrist_l = _resize_rgb(left, ROBOTWIN_WRIST_HW)
    wrist_r = _resize_rgb(right, ROBOTWIN_WRIST_HW)
    bottom = np.concatenate([wrist_l, wrist_r], axis=1)
    canvas = np.concatenate([top, bottom], axis=0)
    if canvas.shape[:2] != ROBOTWIN_CANVAS_HW:
        raise RuntimeError(f"RoboTwin canvas {canvas.shape} != {ROBOTWIN_CANVAS_HW}")
    return np.asarray(canvas, dtype=np.uint8)


def canvas_to_model(canvas_uint8: np.ndarray) -> np.ndarray:
    """uint8 HWC -> float32 CHW in [-1, 1], batch left to the caller."""
    image = np.asarray(canvas_uint8)
    if image.dtype != np.uint8:
        image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    chw = np.transpose(image.astype(np.float32) / 255.0, (2, 0, 1))
    return chw * 2.0 - 1.0


def model_to_canvas_uint8(chw_pm1: np.ndarray) -> np.ndarray:
    """float CHW in [-1, 1] -> uint8 HWC."""
    chw = np.asarray(chw_pm1, dtype=np.float32)
    if chw.ndim == 4:
        chw = chw[0]
    unit = np.clip((chw + 1.0) * 0.5, 0.0, 1.0)
    hwc = np.transpose(unit, (1, 2, 0))
    return np.clip(np.rint(hwc * 255.0), 0, 255).astype(np.uint8)


def check_canvas(canvas: np.ndarray, hw: Sequence[int]) -> None:
    if tuple(int(x) for x in canvas.shape[:2]) != (int(hw[0]), int(hw[1])):
        raise ValueError(f"canvas {canvas.shape} does not match {tuple(hw)}")
