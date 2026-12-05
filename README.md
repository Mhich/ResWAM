# ResWAM

Training-free residual analysis on frozen World Action Models (WAMs).
The method has two steps:

1. **Internal State Identification** — intervene on candidate internal locations, aggregate restoration gain, select \(\mathcal{H}^\star\).
2. **Residual Component Analysis (RCA)** — uncentered SVD on \(\Delta Z = Z^c - Z^a\) at the chosen site, project, remove the residual, decode \(A^{-U}\).

Enfold intervenes on `full_z`, so \(\mathcal{H}^\star\) is n.e. Fast-WAM and Light-WAM select a site.

This repository does **not** train or release WAMs. It only hooks official frozen checkpoints.
Official model code, weights, and datasets must be downloaded separately (`docs/MODELS.md`, `docs/DATASETS.md`).

## Three models, three shared benchmarks

Fast-WAM, Light-WAM, and Enfold are evaluated on the **same three suites** with the **same attack budget** (\(\varepsilon=8/255\), step \(2/255\), \(K=10\); PGD then MI-FGSM / APGD).

| Model | In this repo | Official code | Official weights |
|---|---|---|---|
| Fast-WAM | `fastwam/` | [yuantianyuan01/FastWAM](https://github.com/yuantianyuan01/FastWAM) | [yuanty/fastwam](https://huggingface.co/yuanty/fastwam) |
| Light-WAM | `lightwam/` | Official Light-WAM checkout (set `LIGHTWAM_ROOT`) | [l1ziang/lightwam-checkpoints](https://huggingface.co/l1ziang/lightwam-checkpoints) |
| Enfold | `enfold/` | [zwl666666/enfold](https://github.com/zwl666666/enfold) | [richardxyt/Enfold](https://huggingface.co/richardxyt/Enfold) |

Each model package is self-contained (`hook/`, `step1_identify/`, `step2_rca/`, `short/`, `long/`, `robotwin/`). Do not import across models.

To reproduce a paper table, enter **one** model folder and follow its README.

## Layout

```text
ResWAM/
  lightwam/   # Light-WAM
  fastwam/    # Fast-WAM (world_effect, S18, U512)
  enfold/     # Enfold (full_z, H* = n.e., compact U)
  docs/
```
