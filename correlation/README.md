# Correlation Study: What Makes a Good Remote Sensing Training Set?

This folder implements the 4-step research plan from [`correlation.md`](../correlation.md).

## Goal

Learn a mapping `dataset descriptors → model performance (F1, mIoU)` so we can
understand what properties of a 1% LEVIR-CD subset predict downstream Tiny-CD
performance.

---

## Execution Order

### 0. Prerequisites (run once, in order)

```bash
# From the repo root (coreset-cd/)

# 0a. Generate 1000 random 1% subsets of LEVIR-CD (4 samples each)
python correlation/step1_generate_subsets.py \
    --dataset levir_cd \
    --data-root downloads/LEVIR-CD \
    --n-subsets 1000 \
    --out-json correlation/subsets_levir_cd.json
#or
python correlation/step1_generate_subsets.py \
    --dataset levir_cd \
    --data-root downloads/LEVIR-CD \
    --keep-ratio 0.01 \
    --n-subsets 1000 \
    --n-strata 10 \
    --strata-per-bin 20 \
    --min-coverage-frac 0.1 \
    --out-json correlation/subsets_levir_cd.json

# redd

python correlation/step1_generate_subsets.py \
    --dataset reddplus \
    --data-root downloads/exports_reddplus_cloud0.10 \
    --csv-path  downloads/exports_reddplus_cloud0.10/forest_train.csv \
    --keep-ratio 0.01 \
    --n-subsets 500 \
    --out-json correlation/subsets_reddplus.json
#or
python correlation/step1_generate_subsets.py \
    --dataset reddplus \
    --data-root downloads/exports_reddplus_cloud0.10 \
    --csv-path  downloads/exports_reddplus_cloud0.10/forest_train.csv \
    --keep-ratio 0.05 \
    --n-subsets 100 \
    --n-strata 10 \
    --strata-per-bin 20 \
    --min-coverage-frac 0.1 \
    --out-json correlation/subsets_reddplus-005.json

# 0b. Precompute the feature centroid of the full LEVIR-CD training set
#     (445 pairs → 890 feature vectors → 1 centroid)
python correlation/compute_centroid.py \
    --dataset reddplus \
    --data-root downloads/exports_reddplus_cloud0.10 \
    --csv-path  downloads/exports_reddplus_cloud0.10/forest_train.csv \
    --encoder resnet18 \
    --out-path correlation/reddplus_centroid_resnet18.npy
#or
python correlation/compute_centroid.py \
    --dataset levir_cd \
    --data-root downloads/LEVIR-CD \
    --encoder resnet18 \
    --out-path correlation/levir_cd_centroid_resnet18.npy
# or
python correlation/compute_centroid.py \
    --dataset levir_cd \
    --data-root downloads/LEVIR-CD \
    --encoder dinov3-vitl-sat493m \
    --out-path correlation/levir_cd_centroid_dinov3-vitl-sat493m.npy
# or
python correlation/compute_centroid.py \
    --dataset levir_cd \
    --data-root downloads/LEVIR-CD \
    --encoder dinov3-vitl-lvd1689m \
    --out-path correlation/levir_cd_centroid_dinov3-vitl-lvd1689m.npy
```

> To use DINOv3 instead of ResNet-18, add `--encoder dinov3-vitl-sat493m` (satellite-pretrained
> ViT-L, 1024-d) or `--encoder dinov3-vitl-lvd1689m` (general ViT-B, 1024-d) to both commands.
> Both variants are **gated on HuggingFace** — request access at the links below and
> set `HF_TOKEN` or run `huggingface-cli login` before proceeding:
> - ViT-B: https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m
> - ViT-L: https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m (recommended)

---

### 1. Train 3000 Models (1000 subsets × 3 seeds)

Launch one script per GPU from the repo root. Each runs independently:

```bash
bash correlation/run_gpu0.sh &   # subsets    0-166, CUDA_VISIBLE_DEVICES=0
bash correlation/run_gpu1.sh &   # subsets  167-333, CUDA_VISIBLE_DEVICES=1
bash correlation/run_gpu2.sh &   # subsets  334-499, CUDA_VISIBLE_DEVICES=2
bash correlation/run_gpu3.sh &   # subsets  500-666, CUDA_VISIBLE_DEVICES=3
bash correlation/run_gpu4.sh &   # subsets  667-833, CUDA_VISIBLE_DEVICES=4
bash correlation/run_gpu5.sh &   # subsets  834-999, CUDA_VISIBLE_DEVICES=5
wait
```

Results land in `correlation/results/levir_cd/subset_XXXX/seed_{0,1,2}/metrics.json`
and `avg_metrics.json` (averaged across seeds).

**REDDPlus**: Edit the GPU scripts to point to the REDDPlus data root and CSV,
or call `step1_train.py` directly with `--dataset reddplus`.

---

### 2. Compute Descriptors

```bash
k=1
python correlation/step2_descriptors.py \
    --dataset reddplus \
    --data-root downloads/exports_reddplus_cloud0.10 \
    --csv-path  downloads/exports_reddplus_cloud0.10/forest_train.csv \
    --subsets-json "correlation/subsets_reddplus-00${k}.json" \
    --centroid-path correlation/reddplus_centroid_resnet18.npy \
    --encoder resnet18 \
    --out-path "correlation/descriptors_reddplus_resnet18-00${k}.npy"
# or
k=1
python correlation/step2_descriptors.py \
    --dataset levir_cd \
    --data-root downloads/LEVIR-CD \
    --subsets-json "correlation/subsets_levir_cd-00${k}.json" \
    --centroid-path correlation/levir_cd_centroid_resnet18.npy \
    --encoder resnet18 \
    --out-path "correlation/descriptors_levir_cd_resnet18-00${k}.npy"
# or
python correlation/step2_descriptors.py \
    --dataset levir_cd \
    --data-root downloads/LEVIR-CD \
    --subsets-json correlation/subsets_levir_cd.json \
    --centroid-path correlation/levir_cd_centroid_dinov3-vitl-sat493m.npy \
    --encoder dinov3-vitl-sat493m \
    --out-path correlation/descriptors_levir_cd_dinov3-vitl-sat493m.npy
# or
python correlation/step2_descriptors.py \
    --dataset levir_cd \
    --data-root downloads/LEVIR-CD \
    --subsets-json correlation/subsets_levir_cd.json \
    --centroid-path correlation/levir_cd_centroid_dinov3-vitl-lvd1689m.npy \
    --encoder dinov3-vitl-lvd1689m \
    --out-path correlation/descriptors_levir_cd_dinov3-vitl-lvd1689m.npy
```

### 2b. Compute Descriptors for Pruning Methods (optional overlay)

Run every model-free coreset method and compute its 11-descriptor fingerprint.
This allows overlaying the pruner points on the analysis scatter plots.

```bash
# All model-free pruners (default):
k=1
python correlation/step2_pruner_descriptors.py \
    --dataset reddplus \
    --data-root downloads/exports_reddplus_cloud0.10 \
    --csv-path  downloads/exports_reddplus_cloud0.10/forest_train.csv \
    --keep-ratio "0.0${k}" \
    --centroid-path correlation/reddplus_centroid_resnet18.npy \
    --encoder resnet18 \
    --checkpoint-dir results/reddplus/tinycd/warmup \
    --backbone tinycd \
    --out-json "correlation/pruner_descriptors_reddplus_resnet18-00${k}.json"

python correlation/step2_pruner_descriptors.py \
    --dataset levir_cd \
    --data-root downloads/LEVIR-CD \
    --keep-ratio "0.0${k}" \
    --centroid-path correlation/levir_cd_centroid_resnet18.npy \
    --encoder resnet18 \
    --checkpoint-dir results/levir_cd/tinycd/warmup \
    --backbone tinycd \
    --out-json "correlation/pruner_descriptors_levir_cd_resnet18-00${k}.json"

```

Output: `pruner_descriptors_levir_cd_resnet18.json` — one entry per pruner:
```json
{
  "cdi-s": {
    "pruner_name": "cdi-s",
    "keep_ratio": 0.01,
    "n_selected": 4,
    "indices": [...],
    "descriptors": [L1, L2, L3, L4, I1, I2, I3, F1, F2, F3, F4],
    "descriptor_names": [...]
  },
  ...
}
```

> Results are saved **incrementally** after each pruner, so a crash is safe to resume.

---


---

### 3. Build (X, Y) Matrices

```bash
python correlation/step3_build_matrix.py \
    --dataset reddplus \
    --results-dir correlation/results-005 \
    --descriptors-path correlation/descriptors_reddplus_resnet18-005.npy \
    --out-dir correlation/analysis/reddplus_resnet18-005

python correlation/step3_build_matrix.py \
    --dataset levir_cd \
    --results-dir correlation/results-005 \
    --descriptors-path correlation/descriptors_levir_cd_resnet18-005.npy \
    --out-dir correlation/analysis/levir_cd_resnet18-005
# or 0.01
python correlation/step3_build_matrix.py \
    --dataset reddplus \
    --results-dir correlation/results \
    --descriptors-path correlation/descriptors_reddplus_resnet18.npy \
    --out-dir correlation/analysis/reddplus_resnet18

python correlation/step3_build_matrix.py \
    --dataset levir_cd \
    --results-dir correlation/results \
    --descriptors-path correlation/descriptors_levir_cd_resnet18.npy \
    --out-dir correlation/analysis/levir_cd_resnet18
# or
python correlation/step3_build_matrix.py \
    --dataset levir_cd \
    --results-dir correlation/results \
    --descriptors-path correlation/descriptors_levir_cd_dinov3-vitl-sat493m.npy \
    --out-dir correlation/analysis/levir_cd_dinov3-vitl-sat493m
# or
python correlation/step3_build_matrix.py \
    --dataset levir_cd \
    --results-dir correlation/results \
    --descriptors-path correlation/descriptors_levir_cd_dinov3-vitl-lvd1689m.npy \
    --out-dir correlation/analysis/levir_cd_dinov3-vitl-lvd1689m
```

Output: `X.npy` [n×11], `Y.npy` [n×2], plus JSON metadata.

---

### 4. Regression Analysis
```bash

# redd 0.05
python correlation/step4_analysis.py \
    --analysis-dir correlation/analysis/reddplus_resnet18-005 \
    --target F1_change \
    --out-dir correlation/figures/reddplus_resnet18-005-f1 \
    --pruner-json correlation/pruner_descriptors_reddplus_resnet18-005.json \
    --results-dir results \
    --dataset reddplus \
    --backbone tinycd

python correlation/step4_analysis.py \
    --analysis-dir correlation/analysis/reddplus_resnet18-005 \
    --target mIoU \
    --out-dir correlation/figures/reddplus_resnet18-005-miou \
    --pruner-json correlation/pruner_descriptors_reddplus_resnet18-005.json \
    --results-dir results \
    --dataset reddplus \
    --backbone tinycd

# redd 0.01
python correlation/step4_analysis.py \
    --analysis-dir correlation/analysis/reddplus_resnet18 \
    --target F1_change \
    --out-dir correlation/figures/reddplus_resnet18-f1 \
    --pruner-json correlation/pruner_descriptors_reddplus_resnet18.json \
    --results-dir results \
    --dataset reddplus \
    --backbone tinycd

python correlation/step4_analysis.py \
    --analysis-dir correlation/analysis/reddplus_resnet18 \
    --target mIoU \
    --out-dir correlation/figures/reddplus_resnet18-miou \
    --pruner-json correlation/pruner_descriptors_reddplus_resnet18.json \
    --results-dir results \
    --dataset reddplus \
    --backbone tinycd

# lev

python correlation/step4_analysis.py \
    --analysis-dir correlation/analysis/levir_cd_resnet18-005 \
    --target F1_change \
    --out-dir correlation/figures/levir_cd_resnet18-005-f1 \
    --pruner-json correlation/pruner_descriptors_levir_cd_resnet18-005.json \
    --results-dir results \
    --dataset levir_cd \
    --backbone tinycd

python correlation/step4_analysis.py \
    --analysis-dir correlation/analysis/levir_cd_resnet18-005 \
    --target mIoU \
    --out-dir correlation/figures/levir_cd_resnet18-005-miou \
    --pruner-json correlation/pruner_descriptors_levir_cd_resnet18-005.json \
    --results-dir results \
    --dataset levir_cd \
    --backbone tinycd

python correlation/step4_analysis.py \
    --analysis-dir correlation/analysis/levir_cd_resnet18 \
    --target F1_change \
    --out-dir correlation/figures/levir_cd_resnet18-f1 \
    --pruner-json correlation/pruner_descriptors_levir_cd_resnet18.json \
    --results-dir results \
    --dataset levir_cd \
    --backbone tinycd

python correlation/step4_analysis.py \
    --analysis-dir correlation/analysis/levir_cd_resnet18 \
    --target mIoU \
    --out-dir correlation/figures/levir_cd_resnet18-miou \
    --pruner-json correlation/pruner_descriptors_levir_cd_resnet18.json \
    --results-dir results \
    --dataset levir_cd \
    --backbone tinycd

# or
python correlation/step4_analysis.py \
    --analysis-dir correlation/analysis/levir_cd_resnet18 \
    --target F1_change \
    --out-dir correlation/figures/levir_cd_resnet18
# or
python correlation/step4_analysis.py \
    --analysis-dir correlation/analysis/levir_cd_dinov3-vitl-sat493m \
    --target F1_change \
    --out-dir correlation/figures/levir_cd_dinov3-vitl-sat493m
# or
python correlation/step4_analysis.py \
    --analysis-dir correlation/analysis/levir_cd_dinov3-vitl-lvd1689m \
    --target F1_change \
    --out-dir correlation/figures/levir_cd_dinov3-vitl-lvd1689m
```

Pipeline order inside `step4_analysis.py`:

1. **4.3** Pairwise correlation heatmap on all 11 descriptors; drop redundant
   pairs with `|r| > 0.6` (keep the member with higher univariate R² vs target).
2. **4.1–4.2** Univariate R² and scatter plots on the **kept** descriptors only.
3. **4.4–4.6** Lasso, RF, and CV R² on the kept set (avoids multicollinearity).

Use `--no-prune` or `--corr-threshold 1.0` to run regression on the full set.

Figures produced:
| File | Contents |
|------|---------|
| `correlation_heatmap.png` | Descriptor × descriptor Pearson correlation (full set) |
| `dropped_descriptors.json` | Redundant descriptors removed before regression |
| `univariate_r2_F1_change.png` | Bar chart: R² of each kept descriptor vs F1 |
| `scatter/scatter_*_F1_change.png` | One scatter per kept descriptor |
| `lasso_coef_F1_change.png` | Lasso coefficients (alpha from 5-fold CV) |
| `rf_importance_F1_change.png` | Random Forest permutation importance |
| `cv_r2_F1_change.png` | Cross-validated R² across models |
| `cv_r2_F1_change.csv` | Table of cross-validated R² |

Repeat with `--target mIoU` for the second metric.

---

## File Layout

```
correlation/
  __init__.py
  encoder_utils.py            # Frozen ResNet-18 / DINOv2 encoder utilities
  step1_generate_subsets.py   # Generate subsets.json
  compute_centroid.py         # Precompute full-dataset centroid for F3
  step1_train.py              # Train 300 models (parallelised across GPUs)
  step2_descriptors.py        # Compute 11 descriptors per subset
  step3_build_matrix.py       # Assemble (X, Y) matrices
  step4_analysis.py           # Regression analysis + figures
  run_gpu{0..5}.sh            # One-per-GPU launch scripts

  subsets_levir_cd.json       (generated)
  levir_cd_centroid_*.npy     (generated)
  descriptors_*.npy           (generated)
  results/                    (generated by step1_train.py)
    levir_cd/
      subset_0000/
        seed_0/metrics.json
        seed_1/metrics.json
        seed_2/metrics.json
        avg_metrics.json
      ...
  analysis/                   (generated by step3)
    levir_cd_resnet18/
      X.npy  Y.npy  *.json
  figures/                    (generated by step4)
    levir_cd_resnet18/
      *.png  *.csv
```

---

## Descriptor Reference

| ID | Name | What it captures |
|----|------|-----------------|
| L1 | Change Ratio | Class imbalance |
| L2 | Label Spatial Entropy | Spatial distribution |
| L3 | Morphological Complexity | Shape irregularity |
| L4 | CC Density | Fragmentation |
| I1 | Mean Absolute Difference | Raw change magnitude |
| I2 | Difference Image Entropy | Change signal spread |
| I3 | Intra-Set Image Diversity | Near-duplicate detection |
| F1 | Intra-Set Feature Diversity | Semantic diversity |
| F2 | Pre/Post Feature Distance | Semantic change magnitude |
| F3 | Distance to Centroid | Typicality vs. full dataset |
| F4 | Label-Feature Consistency | Label / appearance alignment |
