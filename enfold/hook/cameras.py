"""RGB layouts Enfold actually consumes.

LIBERO: agent view and wrist, each center-cropped to 224, concatenated to
224x448. RoboTwin: head 256x320 over left/right 128x160, canvas 384x320.
The attack is applied to every view in that canvas.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from enfold.constants import (
    LIBERO_CANVAS_HW,
    LIBERO_VIEW_HW,
    ROBOTWIN_CANVAS_HW,
    ROBOTWIN_HEAD_HW,
    ROBOTWIN_PRE_HW,
    ROBOTWIN_WRIST_HW,
)


def _uint8_hwc(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3 or int(array.shape[-1]) != 3:
        raise ValueError(f"expected HWC RGB, got {array.shape}")
    if array.dtype == np.uint8:
        return np.ascontiguousarray(array)
    return np.clip(np.rint(array.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)


def _center_crop_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    from PIL import Image

    pil = Image.fromarray(_uint8_hwc(image))
    src_w, src_h = pil.size
    scale = max(width / src_w, height / src_h)
    resized = pil.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    cropped = resized.crop((left, top, left + width, top + height))
    return np.asarray(cropped, dtype=np.uint8)


def _resize_hwc(image: np.ndarray, height: int, width: int) -> np.ndarray:
    import torch
    import torchvision.transforms.functional as TF

    tensor = torch.from_numpy(_uint8_hwc(image)).permute(2, 0, 1).float() / 255.0
    tensor = TF.resize(tensor, [height, width], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
    array = tensor.permute(1, 2, 0).clamp(0.0, 1.0).numpy()
    return np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8)


def compose_libero(agent: np.ndarray, wrist: np.ndarray) -> np.ndarray:
    """Horizontal concat of the two views Enfold reads. Returns HWC uint8."""
    view_h, view_w = LIBERO_VIEW_HW
    left = _center_crop_resize(agent, view_w, view_h)
    right = _center_crop_resize(wrist, view_w, view_h)
    canvas = np.concatenate([left, right], axis=1)
    if canvas.shape[:2] != LIBERO_CANVAS_HW:
        raise RuntimeError(f"LIBERO canvas {canvas.shape[:2]} != {LIBERO_CANVAS_HW}")
    return canvas


def compose_robotwin(head: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Official 384x320 canvas. Returns HWC uint8."""
    pre_h, pre_w = ROBOTWIN_PRE_HW
    head_h, head_w = ROBOTWIN_HEAD_HW
    wrist_h, wrist_w = ROBOTWIN_WRIST_HW
    head_u8 = _resize_hwc(_resize_hwc(head, pre_h, pre_w), head_h, head_w)
    left_u8 = _resize_hwc(_resize_hwc(left, pre_h, pre_w), wrist_h, wrist_w)
    right_u8 = _resize_hwc(_resize_hwc(right, pre_h, pre_w), wrist_h, wrist_w)
    bottom = np.concatenate([left_u8, right_u8], axis=1)
    canvas = np.concatenate([head_u8, bottom], axis=0)
    if canvas.shape[:2] != ROBOTWIN_CANVAS_HW:
        raise RuntimeError(f"RoboTwin canvas {canvas.shape[:2]} != {ROBOTWIN_CANVAS_HW}")
    return canvas


def canvas_to_model(canvas_uint8: np.ndarray) -> np.ndarray:
    """HWC uint8 -> CHW float in [-1, 1], the range Enfold consumes."""
    array = _uint8_hwc(canvas_uint8).astype(np.float32)
    chw = np.transpose(array, (2, 0, 1))
    return chw * (2.0 / 255.0) - 1.0
