# Models (third-party; not included)

All three WAMs are used **frozen**. Download official checkpoints.
Always pair each `*.pt` with its official `dataset_stats`.

## Fast-WAM

- Paper: https://arxiv.org/abs/2603.16666
- Code: https://github.com/yuantianyuan01/FastWAM
- Weights: https://huggingface.co/yuanty/fastwam
- Typical files: `libero_uncond_2cam224.pt`, `robotwin_uncond_3cam_384.pt`
- ResWAM internals: video KV `world_effect`; frozen \(\mathcal{H}=\) S18, \(U_{512}\)

## Light-WAM

- Paper: https://arxiv.org/abs/2606.08242
- Official training/eval code is not included; set `LIGHTWAM_ROOT` to your checkout
- Weights: https://huggingface.co/l1ziang/lightwam-checkpoints
- Backbone: https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B
- Files used here:
  - Short: `lightwam_libero_spatial` step_055000, `object` step_012500, `goal` step_060000
  - Long: `lightwam_libero_10` step_080000
  - RoboTwin: `lightwam_robotwin` step_460000 + matching `dataset_stats.json`
- ResWAM internals: pooled adapted states \(s_8,s_{16},s_{24}\) (dim 1536)
- Frozen \(\mathcal{H}^\star\): Short `{8,16}`; Long and RoboTwin `{8,24}`
- Frozen rank: \(k=64\) on concat dim 3072 (refit U on RoboTwin; do not reuse LIBERO U)

## Enfold

- Paper: https://arxiv.org/abs/2607.26657
- Code: https://github.com/zwl666666/enfold
- Weights: https://huggingface.co/richardxyt/Enfold (`enfold_libero.pt`, `enfold_robotwin.pt` + stats)
- ResWAM internals: present-only `full_z` (392 x 1024 on LIBERO, 480 x 1024 on RoboTwin). \(\mathcal{H}^\star\) is n.e.
- Frozen compact \(U\): Short k=12, ambient 79872; Long k=128 cross-fit, ambient 79872; RoboTwin k=32, ambient 98304 (fit on RoboTwin residuals)
- \(D_a\): T=32 on LIBERO (env replan 10), T=24 on RoboTwin
