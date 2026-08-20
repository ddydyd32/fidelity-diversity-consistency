"""
train.py — Train a change detection model on a (pruned) dataset.

This script is Phase 2: given a coreset index file (or no file for 100% data),
it trains the chosen backbone for exactly TOTAL_ITERS gradient steps using
Open-CD's IterBasedTrainLoop (fixed-step training for fair comparison across
different dataset sizes — see §3.3 of implementation.md).

Usage:
    # Full dataset (100% baseline):
    python train.py --dataset levir_cd --backbone bit \
        --data-root downloads/LEVIR-CD --work-dir results/levir_cd/bit/full

    # Pruned coreset:
    python train.py --dataset levir_cd --backbone bit \
        --data-root downloads/LEVIR-CD \
        --coreset-indices results/.../coreset_indices.npy \
        --work-dir results/levir_cd/bit/el2n/k0.10

Output:
  <work-dir>/
    best.pth         <- best checkpoint by val F1
    last.pth         <- final checkpoint
    train_log.json   <- per-iteration metrics
    *.py             <- resolved config snapshot
"""

import argparse
import sys, os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from backbones import BACKBONE_CHOICES, get_backbone
from opencd_setup import (
    load_opencd_config,
    patch_config_for_headless,
    patch_opencd_dataset_paths,
)

# ── Fixed training hyperparameters ────────────────────────────────────────────
TOTAL_EPOCHS_LEVIR = 100
TOTAL_EPOCHS_GLAD  = 100
TOTAL_EPOCHS_REDDPLUS = int(os.getenv("TOTAL_EPOCHS_REDDPLUS", 100))  # allow override for quick tests
VAL_INTERVAL = 10
BATCH_SIZE   = 8


def patch_config(
    cfg,
    backbone_name: str,
    dataset_name: str,
    data_root: str,
    work_dir: str,
    csv_path: Optional[str] = None,
    coreset_indices: Optional[np.ndarray] = None,
    batch_size: int = BATCH_SIZE,
):
    """
    Patch an Open-CD config for epoch-based training on the correct dataset.

    This is applied every run regardless of backbone so all experiments
    share identical training dynamics (same max_epochs, same scheduler).

    When ``coreset_indices`` is set, passes them to the Open-CD dataset's
    ``indices`` field (mmengine BaseDataset subset API) so training uses the
    pruned coreset with the full Open-CD pipeline (InfiniteSampler, augments).
    """
    patch_config_for_headless(cfg)

    if dataset_name == "levir_cd":
        total_epochs = TOTAL_EPOCHS_LEVIR
        lr = 1e-4
    elif dataset_name == "glad_s2_forest":
        lr = 1e-4
        total_epochs = TOTAL_EPOCHS_GLAD
    elif dataset_name == "reddplus":
        lr = 1e-4
        total_epochs = TOTAL_EPOCHS_REDDPLUS

    cfg.train_cfg = dict(
        type="EpochBasedTrainLoop",
        max_epochs=total_epochs,
        val_interval=VAL_INTERVAL,
    )
    cfg.param_scheduler = [
        dict(type="LinearLR", start_factor=lr, by_epoch=True,
             begin=0, end=10),
        dict(type="PolyLR", eta_min=0.0, power=1.0, by_epoch=True,
             begin=10, end=total_epochs),
    ]
    # if 'optim_wrapper' in cfg and 'optimizer' in cfg.optim_wrapper:
    #     cfg.optim_wrapper.optimizer.lr = 0.001

    cfg.work_dir = work_dir
    cfg.train_dataloader.batch_size = batch_size
    # Switch from InfiniteSampler (iter-based) to DefaultSampler (epoch-based).
    # Without this, the sampler never signals end-of-epoch and EpochBasedTrainLoop
    # runs indefinitely past max_epochs.
    cfg.train_dataloader.sampler = dict(type="DefaultSampler", shuffle=True)
    # Switch CheckpointHook to save by epoch (→ epoch_X.pth).
    # Open-CD base configs default to by_epoch=False (→ iter_X.pth), which breaks
    # the epoch_*.pth glob in run_experiment.py even with EpochBasedTrainLoop.
    if cfg.get("default_hooks") and "checkpoint" in cfg.default_hooks:
        cfg.default_hooks.checkpoint.by_epoch = True
        cfg.default_hooks.checkpoint.interval = 100  # save every epoch

    patch_opencd_dataset_paths(cfg, dataset_name, data_root, csv_path)

    # Coreset subset — Open-CD LEVIR_CD_Dataset / _BaseCDDataset supports
    # arbitrary index lists via mmengine BaseDataset.indices (not just a prefix).
    if coreset_indices is not None and len(coreset_indices) > 0:
        cfg.train_dataloader.dataset.indices = (
            np.asarray(coreset_indices, dtype=int).tolist()
        )

    return cfg


def train_with_opencd(
    backbone_name: str,
    dataset_name: str,
    data_root: str,
    work_dir: str,
    coreset_indices: Optional[np.ndarray] = None,
    csv_path: Optional[str] = None,
    device: str = "cuda",
    batch_size: int = BATCH_SIZE,
    num_workers: int = 4,
    seed: int = 42,
):
    """
    Full training run using Open-CD's Runner.

    If `coreset_indices` is provided, sets ``train_dataloader.dataset.indices``
    in the Open-CD config so mmengine builds the pruned loader (Runner does not
    allow replacing ``train_dataloader`` after construction).

    Args:
        seed: Controls model initialisation and DataLoader shuffle order.
              Different seeds give independent training replicas on the same
              coreset, which are later averaged to reduce training noise.
    """
    try:
        from mmengine.runner import Runner
    except ImportError:
        raise ImportError(
            "mmengine is required for training. "
            "Install: pip install mmengine mmcv mmsegmentation"
        )

    # ── Seed everything before building the Runner ────────────────────────────
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"[train.py] Random seed set to {seed}")

    backbone = get_backbone(backbone_name)
    cfg      = load_opencd_config(backbone["config"])
    cfg      = patch_config(
        cfg,
        backbone_name,
        dataset_name,
        data_root,
        work_dir,
        csv_path,
        coreset_indices=coreset_indices,
        batch_size=batch_size,
    )

    # mmengine randomness config (controls Runner-level seed if supported)
    cfg.randomness = dict(seed=seed, deterministic=False)

    if coreset_indices is not None and len(coreset_indices) > 0:
        print(
            f"[train.py] Training on coreset: {len(coreset_indices)} samples "
            f"(dataset.indices)"
        )
    else:
        print("[train.py] Training on full dataset")

    runner = Runner.from_cfg(cfg)
    runner.train()
    return runner


def main():
    parser = argparse.ArgumentParser(description="Train a CD model with coreset-cd.")
    parser.add_argument("--dataset",    required=True,
                        choices=["levir_cd", "glad_s2_forest", "reddplus"])
    parser.add_argument("--backbone",   required=True, choices=BACKBONE_CHOICES)
    parser.add_argument("--data-root",  required=True)
    parser.add_argument("--work-dir",   required=True)
    parser.add_argument("--coreset-indices", default=None,
                        help="Path to coreset_indices.npy; omit for full-data training")
    parser.add_argument("--csv-path",   default=None, help="REDDPlus CSV path")
    parser.add_argument("--device",     default="cuda")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed",       type=int, default=42,
                        help="Random seed for model init and data shuffle (default: 42)")
    args = parser.parse_args()

    coreset_indices = None
    if args.coreset_indices and Path(args.coreset_indices).exists():
        coreset_indices = np.load(args.coreset_indices)
        print(f"[train.py] Loaded coreset: {len(coreset_indices)} indices "
              f"from {args.coreset_indices}")

    train_with_opencd(
        backbone_name=args.backbone,
        dataset_name=args.dataset,
        data_root=args.data_root,
        work_dir=args.work_dir,
        coreset_indices=coreset_indices,
        csv_path=args.csv_path,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
