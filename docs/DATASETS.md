# Datasets (third-party; not included)

Three **shared** suites. Fast-WAM, Light-WAM, and Enfold all use these.

## 1. LIBERO Short — Spatial / Object / Goal

- Simulator: https://github.com/Lifelong-Robot-Learning/LIBERO
- Raw data: https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets
- WAM-preprocessed: https://huggingface.co/datasets/yuanty/LIBERO-fastwam
- Light-WAM uses per-suite checkpoints; 2 cameras; 7-D action (gripper excluded from \(D_a\)).

## 2. LIBERO Long — libero_10

- Same LIBERO install, suite `libero_10`.
- Light-WAM checkpoint: `lightwam_libero_10` step_080000.

## 3. RoboTwin 2.0

- Simulator: https://github.com/RoboTwin-Platform/RoboTwin
- Assets: https://huggingface.co/datasets/TianxingChen/RoboTwin2.0
  (`embodiments`, `objects`, `background_texture`) — symlink into the
  official RoboTwin `assets/` (not included in this repository).
- WAM-preprocessed: https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam
- 3 cameras (head / left / right), 14-D action, grippers at dims 6 and 13.

Renderer note (RoboTwin): evaluation used OpenImageDenoise **2.3.3**.
Do not mix results from the older 2.0.1 build.
