# Fidelity-Diversity-Consistency (FDC): Data Pruning for Remote Sensing Change Detection

Official implementation of the paper: [Fidelity-Diversity-Consistency (FDC): Data Pruning for Remote Sensing Change Detection]().

> **Research question:** Can importance-score-based coreset selection methods —
> adapted for bi-temporal paired inputs and extreme class imbalance — prune large
> change detection training sets by 90–99% while preserving performance on forest
> change and building change events?

---

## Quick Start

### 1. Environment setup

```bash
uv venv coreset_cd --python 3.10
source coreset_cd/bin/activate      # Linux/macOS

# Install PyTorch (CUDA 12.1)
uv pip install torch==2.1.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

git clone https://github.com/likyoo/open-cd.git
uv pip install -e "open-cd/[optional]"

# Install remaining dependencies
uv pip install -r requirements.txt
uv pip install -U openmim
mim install mmengine
uv pip install numpy==1.26.0
mim install "mmcv>=2.0.0,<2.2.0"
uv pip install numpy==1.26.0
mim install "mmsegmentation>=1.2.0,<1.3.0"
mim install mmpretrain
mim install mmdet

python scripts/check_env.py
```

```bash
wget https://download.pytorch.org/models/efficientnet_b4_rwightman-7eb33cd5.pth
wget https://download.pytorch.org/models/resnet18-f37072fd.pth; wget https://download.pytorch.org/models/resnet50-11ad3fa6.pth
wget https://download.openmmlab.com/mmclassification/v1/vit_sam/vit-base-p16_sam-pre_3rdparty_sa1b-1024px_20230411-2320f9cc.pth
mv *pth ~/.cache/torch/hub/checkpoints/
```

### 2. Data

> **Note:** The data directory on disk is `downloads/`.
> All commands below use `downloads/` to match the actual path.

**LEVIR-CD** (already in `downloads/LEVIR-CD`):
```
downloads/LEVIR-CD/
  train/  A/  B/  label/
  val/    A/  B/  label/
  test/   A/  B/  label/
```

**REDDPlus** (already in `downloads/exports_reddplus_cloud0.10`):
```
downloads/exports_reddplus_cloud0.10/
  exports_images_{train,val,test}/
  exports_labels_{train,val,test}_agree0.9/
  forest_{train,val,test}.csv
```

**GLAD-S2** (needs GEE export — see `gee_scripts/`):
```bash
# 1. Run gee_scripts/export_glad_s2_patches.js in the GEE Code Editor
# 2. Download the GeoTIFF to downloads/glad_s2_raw/
# 3. Split into patch triplets:
python gee_scripts/split_patches.py \
  --src-dir downloads/glad_s2_raw \
  --out-dir downloads/glad_s2_forest
```

---

## Running Experiments

### Single experiment

```bash
# 1. (EL2N only) Warm-up + scoring:
python score.py \
  --dataset levir_cd --backbone bit \
  --data-root downloads/LEVIR-CD \
  --work-dir results/levir_cd/bit

# 2. Prune (select coreset):
python prune.py \
  --dataset levir_cd --backbone bit --pruner el2n \
  --keep-ratio 0.10 \
  --data-root downloads/LEVIR-CD \
  --scores-path results/levir_cd/bit/scores.npy \
  --work-dir results/levir_cd/bit/el2n/k0.10

# 3. Train on coreset:
python train.py \
  --dataset levir_cd --backbone bit \
  --data-root downloads/LEVIR-CD \
  --coreset-indices results/levir_cd/bit/el2n/k0.10/coreset_indices.npy \
  --work-dir results/levir_cd/bit/el2n/k0.10

# 4. Evaluate:
python evaluate.py \
  --dataset levir_cd --backbone bit \
  --data-root downloads/LEVIR-CD \
  --checkpoint results/levir_cd/bit/el2n/k0.10/best.pth \
  --out-json results/levir_cd/bit/el2n/k0.10/metrics.json
```

### Model-free pruners (random / kcenter / fa / fd) — no warm-up needed

```bash
# Prune directly:
python prune.py \
  --dataset levir_cd --backbone bit --pruner kcenter \
  --keep-ratio 0.10 \
  --data-root downloads/LEVIR-CD \
  --work-dir results/levir_cd/bit/kcenter/k0.10

# Then train + evaluate as above.
```

### REDDPlus

```bash
python prune.py \
  --dataset reddplus --backbone tinycd --pruner fa \
  --keep-ratio 0.10 \
  --data-root downloads/exports_reddplus_cloud0.10 \
  --csv-path  downloads/exports_reddplus_cloud0.10/forest_train.csv \
  --work-dir  results/reddplus/tinycd/fa/k0.10
```

### Full sweep (all 138 experiments)

```bash
python run_experiment.py --sweep \
  --levir-root  downloads/LEVIR-CD \
  --glad-root   downloads/glad_s2_forest \
  --reddplus-root       downloads/exports_reddplus_cloud0.10 \
  --reddplus-csv-train  downloads/exports_reddplus_cloud0.10/forest_train.csv \
  --reddplus-csv-val    downloads/exports_reddplus_cloud0.10/forest_val.csv \
  --reddplus-csv-test   downloads/exports_reddplus_cloud0.10/forest_test.csv \
  --results-dir results \
  --device cuda \
  --batch-size 8 \
  --num-workers 4
```

### Full table

Grouped by dataset. Replace BACKBONE with ttp, bit, or tinycd.

LEVIR-CD
```bash
# ── Step 0 (EL2N only): warm-up + scoring ─────────────────────────────────
python score.py --dataset levir_cd --backbone BACKBONE \
  --data-root downloads/LEVIR-CD \
  --work-dir  results/levir_cd/BACKBONE

# ── random | 100% (full baseline, run once per backbone) ───────────────────
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner random --keep-ratio 1.0 \
  --data-root downloads/LEVIR-CD --results-dir results

# ── random | 10% / 5% / 1% ────────────────────────────────────────────────
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner random --keep-ratio 0.10 \
  --data-root downloads/LEVIR-CD --results-dir results
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner random --keep-ratio 0.05 \
  --data-root downloads/LEVIR-CD --results-dir results
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner random --keep-ratio 0.01 \
  --data-root downloads/LEVIR-CD --results-dir results

# ── el2n | 10% / 5% / 1% ──────────────────────────────────────────────────
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner el2n --keep-ratio 0.10 \
  --data-root downloads/LEVIR-CD --results-dir results
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner el2n --keep-ratio 0.05 \
  --data-root downloads/LEVIR-CD --results-dir results
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner el2n --keep-ratio 0.01 \
  --data-root downloads/LEVIR-CD --results-dir results

# ── kcenter | 10% / 5% / 1% ───────────────────────────────────────────────
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner kcenter --keep-ratio 0.10 \
  --data-root downloads/LEVIR-CD --results-dir results
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner kcenter --keep-ratio 0.05 \
  --data-root downloads/LEVIR-CD --results-dir results
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner kcenter --keep-ratio 0.01 \
  --data-root downloads/LEVIR-CD --results-dir results

# ── fa | 10% / 5% / 1% ────────────────────────────────────────────────────
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner fa --keep-ratio 0.10 \
  --data-root downloads/LEVIR-CD --results-dir results
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner fa --keep-ratio 0.05 \
  --data-root downloads/LEVIR-CD --results-dir results
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner fa --keep-ratio 0.01 \
  --data-root downloads/LEVIR-CD --results-dir results

# ── fd | 10% / 5% / 1% ────────────────────────────────────────────────────
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner fd --keep-ratio 0.10 \
  --data-root downloads/LEVIR-CD --results-dir results
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner fd --keep-ratio 0.05 \
  --data-root downloads/LEVIR-CD --results-dir results
python run_experiment.py --dataset levir_cd --backbone BACKBONE \
  --pruner fd --keep-ratio 0.01 \
  --data-root downloads/LEVIR-CD --results-dir results
```

GLAD-S2 Forest table — same pattern, swap dataset and root
```bash
python score.py --dataset glad_s2_forest --backbone BACKBONE \
  --data-root downloads/glad_s2_forest \
  --work-dir  results/glad_s2_forest/BACKBONE
python run_experiment.py --dataset glad_s2_forest --backbone BACKBONE \
  --pruner <PRUNER> --keep-ratio <RATIO> \
  --data-root downloads/glad_s2_forest --results-dir results
REDDPlus table — requires --csv-path
python score.py --dataset reddplus --backbone BACKBONE \
  --data-root downloads/exports_reddplus_cloud0.10 \
  --csv-path  downloads/exports_reddplus_cloud0.10/forest_train.csv \
  --work-dir  results/reddplus/BACKBONE
python run_experiment.py --dataset reddplus --backbone BACKBONE \
  --pruner <PRUNER> --keep-ratio <RATIO> \
  --data-root downloads/exports_reddplus_cloud0.10 \
  --csv-path  downloads/exports_reddplus_cloud0.10/forest_train.csv \
  --results-dir results
```

---

## Project Structure

```
coreset-cd/
├── datasets/
│   ├── base_cd_dataset.py      # Abstract base — all datasets inherit from this
│   ├── levir_cd.py             # LEVIR-CD building change
│   ├── glad_s2_forest.py       # GLAD-S2 Amazon forest loss
│   └── reddplus_dataset.py     # REDDPlus + DATASET_REGISTRY + get_dataset()
│
├── pruning/
│   ├── base_pruner.py          # Abstract base — all pruners inherit from this
│   ├── utils.py                # Pixel→sample score aggregation
│   ├── random_pruner.py        # Baseline: uniform random selection
│   ├── el2n_pruner.py          # EL2N (adapted for segmentation)
│   ├── kcenter_pruner.py       # k-Center Greedy (geometry-based)
│   ├── fa_pruner.py            # Feature Activation (Nogueira et al. 2026)
│   ├── fd_pruner.py            # Feature Diversity  (Nogueira et al. 2026)
│   └── __init__.py             # PRUNER_REGISTRY + get_pruner()
│
├── backbones/
│   ├── backbone_registry.py    # BACKBONE_CONFIGS + get_backbone()
│   └── __init__.py
│
├── configs/
│   ├── backbones/  {ttp,bit,tinycd}.yaml
│   ├── datasets/   {levir_cd,glad_s2_forest,reddplus}.yaml
│   └── pruning/    {random,el2n,kcenter,fa,fd}.yaml
│
├── gee_scripts/
│   ├── export_glad_s2_patches.js   # GEE script for GLAD-S2 export
│   └── split_patches.py            # Post-process GeoTIFFs into patch triplets
│
├── score.py            # Phase 1: warm-up training + EL2N scoring
├── prune.py            # Apply a pruner → coreset_indices.npy
├── train.py            # Phase 2: train on coreset for fixed steps
├── evaluate.py         # Compute F1/mIoU metrics on test set
├── run_experiment.py   # Orchestrator: full pipeline + sweep
├── requirements.txt
├── implementation.md   # Detailed design document
└── results/            # Auto-generated per experiment
```

---

## Backbone Models

| Backbone | Architecture | Training | Open-CD config |
|---|---|---|---|
| **TTP** | SAM-ViT-B + LoRA + time-travel gate | PEFT only (frozen encoder) | `ttp/ttp_vit-sam-b_512x512_10k_levircd.py` |
| **TTP-L** | SAM-ViT-L + LoRA + time-travel gate | PEFT only | `ttp/ttp_vit-sam-l_512x512_300e_levircd.py` |
| **BIT** | ResNet-50 + Transformer tokens | Full model | `bit/bit_r50_512x512_10k_levircd.py` |
| **TinyCD** | Siamese EfficientNet-B4 + mix-pool | Full model | `tinycd/tinycd_512x512_10k_levircd.py` |

---

## Pruning Methods

| Method | Type | Model needed | Adaptation for CD |
|---|---|---|---|
| **random** | Baseline | No | — |
| **el2n** | Score-based | Yes (warm-up) | Per-pixel `‖sigmoid(f)−y‖²` with change-weighted aggregation |
| **kcenter** | Geometry | No | Features from `\|T2−T1\|` diff image |
| **fa** | Activation | No | Mean activation on `\|T2−T1\|` diff features (Nogueira et al. 2026) |
| **fd** | Diversity | No | k-means on `\|T2−T1\|` diff features (Nogueira et al. 2026) |

---

## Evaluation Metrics

Primary metric: **F1 on changed pixels** (accounts for extreme class imbalance).

| Metric | Description |
|---|---|
| `F1_change` | F1 score on changed pixels — primary metric |
| `Recall_change` | Recall on changed pixels (sensitivity to rare disturbance) |
| `Precision_change` | Precision on changed pixels |
| `mIoU` | Mean IoU over both classes |
| `OA` | Overall accuracy (misleading under imbalance) |
| `F1_vs_full` | F1_change relative to 100%-data baseline |

---

## Experiment Matrix

138 total runs: 3 backbones × 3 datasets × (1 full + 5 pruners × 3 keep ratios)

Keep ratios: **100%, 10%, 5%, 1%**

All runs use **10,000 fixed gradient steps** regardless of dataset size
(standard fair comparison in data pruning research — same compute budget).

---

## References

| Resource | Link |
|---|---|
| Open-CD toolbox | https://github.com/likyoo/open-cd |
| DeepCore coreset library | https://github.com/PatrickZH/DeepCore |
| EL2N (Paul et al. 2021) | https://arxiv.org/abs/2107.07075 |
| k-Center (Sener & Savarese 2018) | https://arxiv.org/abs/1708.00489 |
| FA/FD (Nogueira et al. 2026) | https://arxiv.org/abs/2505.01225 |
| FA/FD code | https://github.com/microsoft/data-centric-satellite-segmentation |
| LEVIR-CD dataset | https://justchenhao.github.io/LEVIR/ |
| GLAD-S2 alerts | https://glad.umd.edu/dataset/glad-forest-alerts |
| TTP paper | https://arxiv.org/abs/2305.14767 |
| BIT paper | https://arxiv.org/abs/2103.00208 |
| TinyCD paper | https://arxiv.org/abs/2207.13159 |
