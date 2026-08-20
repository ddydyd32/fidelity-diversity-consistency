"""
score.py — Phase 1: warm-up training and EL2N importance scoring.

Run this script to:
  1. Train the backbone model for WARMUP_ITERS steps on the full training set.
  2. Save N_CHECKPOINTS model snapshots at regular intervals.
  3. Score all training samples using EL2NPruner and save el2n_scores.npy.

Output:
  <work_dir>/
    warmup/
      checkpoint_<iter>.pth   <- N_CHECKPOINTS snapshots
    el2n_scores.npy                 <- float32 array [N_train]
    el2n_scores_meta.json           <- mapping: sample_id → score

Usage:
    python score.py --dataset levir_cd --backbone bit --work-dir results/levir_cd/bit

For non-EL2N pruners (random, kcenter, fa, fd), this script is NOT needed.
Those pruners are scored directly in prune.py.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

# Allow running from project root without installing as a package
sys.path.insert(0, str(Path(__file__).parent))

from backbones import BACKBONE_CHOICES, get_backbone
from datasets import get_dataset
from opencd_setup import (
    load_opencd_config,
    patch_config_for_headless,
    patch_opencd_dataset_paths,
)
from pruning import EL2NPruner

# ── Hyperparameters ────────────────────────────────────────────────────────────
TOTAL_EPOCHS    = 100
WARMUP_FRAC     = 0.10          # 10% of total epochs for warm-up scoring
WARMUP_EPOCHS   = int(TOTAL_EPOCHS * WARMUP_FRAC)   # 10 epochs
N_CHECKPOINTS   = 5             # save a snapshot every 2 epochs during warm-up
SNAPSHOT_EVERY  = WARMUP_EPOCHS // N_CHECKPOINTS
VAL_INTERVAL    = 1


def build_opencd_runner(backbone_name: str, dataset_name: str, work_dir: str,
                        max_epochs: int, data_root: str, split_file: str = None,
                        csv_path: str = None):
    """
    Build an Open-CD Runner for the given backbone + dataset.

    This patches the backbone's LEVIR-CD config to point at the correct
    dataset root and max_epochs.  For GLAD-S2 and REDDPlus, we swap out
    the dataset config entries.

    Args:
        backbone_name: One of "ttp", "bit", "tinycd".
        dataset_name:  One of "levir_cd", "glad_s2_forest", "reddplus".
        work_dir:      Output directory for checkpoints and logs.
        max_epochs:    Total training epochs.
        data_root:     Dataset root directory.
        split_file:    (REDDPlus only) path to TSV split file.
        csv_path:      Alias for split_file.

    Returns:
        mmengine Runner (not yet started).
    """
    try:
        from mmengine.runner import Runner
    except ImportError:
        raise ImportError(
            "mmengine is required for training. "
            "Install: pip install mmengine mmcv mmsegmentation"
        )

    backbone = get_backbone(backbone_name)
    cfg = load_opencd_config(backbone["config"])
    patch_config_for_headless(cfg)

    # ── Override training loop ────────────────────────────────────────────────
    cfg.train_cfg = dict(
        type="EpochBasedTrainLoop",
        max_epochs=max_epochs,
        val_interval=VAL_INTERVAL,
    )
    cfg.param_scheduler = [
        dict(type="LinearLR", start_factor=1e-6, by_epoch=True, begin=0, end=max_epochs // 4),
        dict(type="PolyLR",   eta_min=0.0,       power=1.0,     by_epoch=True,
             begin=max_epochs // 4, end=max_epochs),
    ]
    if 'optim_wrapper' in cfg and 'optimizer' in cfg.optim_wrapper:
        cfg.optim_wrapper.optimizer.lr = 0.001

    patch_opencd_dataset_paths(
        cfg, dataset_name, data_root, csv_path=csv_path or split_file
    )

    cfg.work_dir = work_dir
    # Epoch-based sampler and checkpoint hook (same as train.py patch_config).
    cfg.train_dataloader.sampler = dict(type="DefaultSampler", shuffle=True)
    if cfg.get("default_hooks") and "checkpoint" in cfg.default_hooks:
        cfg.default_hooks.checkpoint.by_epoch = True
        cfg.default_hooks.checkpoint.interval = SNAPSHOT_EVERY  # save every epoch

    return Runner.from_cfg(cfg)


def run_warmup(
    backbone_name: str,
    dataset_name: str,
    work_dir: str,
    data_root: str,
    device: str = "cuda",
    **dataset_kwargs,
) -> list:
    """
    Train for WARMUP_EPOCHS epochs and collect N_CHECKPOINTS snapshots.

    Snapshots are saved to <work_dir>/warmup/epoch_<epoch>.pth.

    Returns:
        List of loaded nn.Module checkpoints (length = N_CHECKPOINTS).
    """
    warmup_dir = Path(work_dir) / "warmup"
    warmup_dir.mkdir(parents=True, exist_ok=True)

    # Build runner that saves checkpoints at snapshot intervals
    runner = build_opencd_runner(
        backbone_name, dataset_name,
        work_dir=str(warmup_dir),
        max_epochs=WARMUP_EPOCHS,
        data_root=data_root,
        **dataset_kwargs,
    )

    # Patch checkpoint hook to save every SNAPSHOT_EVERY epochs
    for hook in runner.hooks:
        if hasattr(hook, "interval"):
            hook.interval = SNAPSHOT_EVERY

    runner.train()

    # Load all snapshots
    from mmengine.runner import Runner
    checkpoints = []
    for i in range(N_CHECKPOINTS):
        epoch = (i + 1) * SNAPSHOT_EVERY
        ckpt_path = warmup_dir / f"epoch_{epoch}.pth"
        if not ckpt_path.exists():
            # fallback name pattern
            candidates = sorted(warmup_dir.glob("epoch_*.pth"))
            if not candidates:
                raise FileNotFoundError(
                    f"No warmup checkpoints found in {warmup_dir}."
                )
            ckpt_path = candidates[min(i, len(candidates) - 1)]

        model = runner.model
        ckpt  = torch.load(ckpt_path, map_location=device)
        state = ckpt.get("state_dict", ckpt)
        model.load_state_dict(state, strict=False)
        checkpoints.append(model)

    return checkpoints


def save_sorted_score_meta(train_dataset, scores: np.ndarray, meta_path: Path) -> None:
    """Save sample scores ordered from highest score to lowest score."""
    ordered_indices = np.argsort(-np.asarray(scores).reshape(-1), kind="mergesort")
    meta = {
        train_dataset[i]["sample_id"]: float(scores[i])
        for i in ordered_indices
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Warm-up training + EL2N scoring for coreset-cd."
    )
    parser.add_argument("--dataset",    required=True, choices=["levir_cd", "glad_s2_forest", "reddplus"])
    parser.add_argument("--backbone",   required=True, choices=BACKBONE_CHOICES)
    parser.add_argument("--data-root",  required=True, help="Dataset root directory")
    parser.add_argument("--results-dir",required=True, help="Results directory")
    parser.add_argument("--csv-path",   default=None,  help="REDDPlus CSV path (reddplus only)")
    parser.add_argument("--split",      default="train")
    parser.add_argument("--aggregation", default="change_weighted",
                        choices=["mean", "change_only", "change_weighted"])
    parser.add_argument("--device",     default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    work_dir = Path(args.results_dir) / args.dataset / args.backbone
    work_dir.mkdir(parents=True, exist_ok=True)
    scores_path = work_dir / "el2n_scores.npy"
    meta_path = work_dir / "el2n_scores_meta.json"

    print(f"[score.py] Backbone: {args.backbone} | Dataset: {args.dataset} | work_dir: {work_dir}")

    # ── Load training dataset ─────────────────────────────────────────────────
    ds_kwargs = {"root": args.data_root, "split": args.split}
    if args.dataset == "reddplus":
        if args.csv_path is None:
            raise ValueError("--csv-path is required for the reddplus dataset.")
        ds_kwargs = {"root": args.data_root, "csv_path": args.csv_path}

    train_dataset = get_dataset(args.dataset, **ds_kwargs)
    print(f"[score.py] Training samples: {len(train_dataset)}. ds_kwargs: {ds_kwargs}")

    if scores_path.exists():
        print(f"[score.py] Found existing el2n_scores.npy in {work_dir}, regenerating sorted metadata and skipping warm-up/scoring.")
        scores = np.load(scores_path)
        save_sorted_score_meta(train_dataset, scores, meta_path)
        print(f"[score.py] Saved score metadata to {meta_path}")
        return

    # ── Phase 1: warm-up ──────────────────────────────────────────────────────
    wu_kwargs = {}
    if args.dataset == "reddplus":
        wu_kwargs["csv_path"] = args.csv_path

    checkpoints = run_warmup(
        backbone_name=args.backbone,
        dataset_name=args.dataset,
        work_dir=str(work_dir),
        data_root=args.data_root,
        device=args.device,
        **wu_kwargs,
    )
    print(f"[score.py] Collected {len(checkpoints)} checkpoint(s).")

    # ── Phase 1: scoring ──────────────────────────────────────────────────────
    pruner = EL2NPruner(
        keep_ratio=1.0,   # score all samples; actual selection in prune.py
        aggregation=args.aggregation,
        batch_size=args.batch_size,
        device=args.device,
        num_workers=args.num_workers,
    )

    scores = pruner.score_samples(train_dataset, model=checkpoints)
    np.save(scores_path, scores)
    print(f"[score.py] Saved scores to {scores_path}  shape={scores.shape}")

    # ── Save score metadata ───────────────────────────────────────────────────
    save_sorted_score_meta(train_dataset, scores, meta_path)
    print(f"[score.py] Saved score metadata to {meta_path}")


if __name__ == "__main__":
    main()
