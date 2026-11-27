# Predicting Trivial-Solution Collapse in Hardware-Aware Training of Analog In-Memory Neural Networks with a Noisy Forward Pass

Code, logs, trained weights and per-point figure data for the manuscript (single author: Baki Gökgöz, Gümüşhane University).

## Contents
- `scripts/` Colab cells, one per experiment step (`stepNN.py`); steps whose cell is not in this folder are reproducible from the logged configuration in their JSON files and the cell is available from the author on request. Each writes its results to `results/paper7_stepNN/` and resumes from Drive if interrupted. Run inside the `hwa` conda environment: `mamba create -n hwa -c conda-forge python=3.11 aihwkit-gpu=1.0.0 pytorch=2.5.1 "cuda-version=12.6" pillow numpy`.
- `results/paper7_step15 ... step31/` raw JSON logs of every run (dose curves, read-backs, logged losses). `results/MANIFEST`-style map of steps to manuscript sections is in `MANIFEST.json` and in the table below.
- `weights/` digital checkpoints trained for the paper (scratch denoisers, ResNet-18 CIFAR-10/100, VGG-8). KAIR DnCNN/FFDNet checkpoints are from https://github.com/cszn/KAIR (not redistributed).
- `figures/` Fig. 1–6 and the per-point files `fig1_points.json`, `fig2_points_labeled.json`, `objective_collapse_labels.json` (every run behind Figs. 2–5 and Section 5.2), plus `make_figs.py`.

## Step to section map
| step | content |
|---|---|
| 15 | residual-energy penalty controls (Sec. 5.8, Series I) |
| 16 | FFDNet hardware-aware run (Table 8) |
| 17–18 | ResNet-18 CIFAR-10 dose runs and seed repeats (Table 1, Sec. 5.1) |
| 19–21 | FFDNet output statistics, BSD68, one-shot predictor on scratch networks |
| 22 | dose curves R(σ_w), Series II runs at 0.03–0.07, long DnCNN-25 runs (Fig. 3, Tables 4, 6) |
| 23 | DnCNN-15 / DnCNN-50 / ResNet-18 CIFAR-100 curves and runs |
| 24 | phase-change programming-noise model (Table 9) |
| 25 | 2000-step runs, three seeds (Fig. 5, Table 6); 25b twenty-draw R statistics |
| 26 | Rasch-style clipping (Table 5) |
| 27c | batch-size and batch-normalization controls (Fig. 6, Sec. 5.6) |
| 28 | FFDNet R with the zero-image trivial loss |
| 29 | VGG-8 dose curves, runs, logit contraction (Table 7) |
| 30 | hundred-draw R with bootstrap intervals (Table 3) |
| 31 | seed replication (seeds 1, 2) of the Table 4 safe-dose runs, Table 5 clipping runs, Section 5.6 frozen-BN controls and VGG-8 dose runs. The two `tight_*` runs in this folder started from a collapsed read-back (`step11/Cdig.pth`, 20.8 dB) rather than the digital scratch-tight checkpoint and are not used in the paper |

## Citation
See `CITATION.cff` once the DOI is assigned. Release v1.0.
