# Models (third-party; not included)

All three WAMs are used **frozen**. Download official checkpoints.
Always pair each `*.pt` with its official `dataset_stats`.

## Fast-WAM

- Paper: https://arxiv.org/abs/2603.16666
- Code: https://github.com/yuantianyuan01/FastWAM
- Weights: https://huggingface.co/yuanty/fastwam

## Light-WAM

- Paper: https://arxiv.org/abs/2606.08242
- Official training/eval code is not included; set `LIGHTWAM_ROOT` to your checkout
- Weights: https://huggingface.co/l1ziang/lightwam-checkpoints
- Backbone: https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B

## Enfold

- Paper: https://arxiv.org/abs/2607.26657
- Code: https://github.com/zwl666666/enfold
- Weights: https://huggingface.co/richardxyt/Enfold (`enfold_libero.pt`, `enfold_robotwin.pt` + stats)
