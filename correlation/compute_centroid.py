"""
compute_centroid.py — Precompute the feature-space centroid of the full training set.

This is used for descriptor F3 (Feature Distance to Dataset Centroid), which
measures how typical or atypical a pruned subset is relative to the full
training distribution.

The centroid is computed by:
  1. Passing every pre-image AND post-image through a frozen encoder.
  2. Collecting all feature vectors (445 pairs → 890 vectors).
  3. Averaging to get a single centroid vector.

Usage:
    # ResNet-18 (default):
    python correlation/compute_centroid.py \\
        --dataset levir_cd \\
        --data-root downloads/LEVIR-CD \\
        --encoder resnet18 \\
        --out-path correlation/levir_centroid_resnet18.npy

    # DINOv2 ViT-S/14:
    python correlation/compute_centroid.py \\
        --dataset levir_cd \\
        --data-root downloads/LEVIR-CD \\
        --encoder dinov3-vitl \\
        --out-path correlation/levir_centroid_dinov3vitl.npy
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import get_dataset
from correlation.encoder_utils import build_encoder, extract_features_batch


def compute_centroid(
    dataset_name: str,
    data_root: str,
    encoder_name: str = "resnet18",
    device: str = "cuda",
    batch_size: int = 32,
    num_workers: int = 4,
    csv_path: str | None = None,
) -> np.ndarray:
    """
    Compute the mean feature vector over all pre and post images in the train split.

    For LEVIR-CD: 445 pairs → 890 feature vectors → 1 centroid.
    For REDDPlus:  N pairs → 2N feature vectors → 1 centroid.

    Returns:
        np.ndarray of shape [d], the centroid vector.
    """
    encoder = build_encoder(encoder_name, device)

    if dataset_name == "reddplus":
        if csv_path is None:
            raise ValueError("--csv-path is required for reddplus.")
        train_ds = get_dataset(dataset_name, root=data_root, csv_path=csv_path)
    else:
        train_ds = get_dataset(dataset_name, root=data_root, split="train")

    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )

    n_total = len(train_ds)
    print(f"[compute_centroid] Dataset: {dataset_name} ({n_total} pairs → {2*n_total} images)")
    print(f"[compute_centroid] Encoder: {encoder_name}")

    all_pre_feats = []
    all_post_feats = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            imgs = batch["img"].to(device)           # [B, 2, 3, H, W]
            pre  = imgs[:, 0]                        # [B, 3, H, W]
            post = imgs[:, 1]                        # [B, 3, H, W]

            f_pre  = extract_features_batch(encoder, pre,  device)   # [B, d]
            f_post = extract_features_batch(encoder, post, device)   # [B, d]

            all_pre_feats.append(f_pre.cpu().numpy())
            all_post_feats.append(f_post.cpu().numpy())

            if (batch_idx + 1) % 10 == 0:
                processed = min((batch_idx + 1) * batch_size, n_total)
                print(f"  [{processed}/{n_total}] pairs processed …")

    centroid   = np.concatenate(all_pre_feats + all_post_feats, axis=0).mean(axis=0) # [d]
    all_pre_feats = np.concatenate(all_pre_feats, axis=0) # [N, d]
    all_post_feats = np.concatenate(all_post_feats, axis=0) # [N, d]
    centroid_diff = np.abs(all_pre_feats - all_post_feats).mean(axis=0) # [d]
    print(f"[compute_centroid] Feature matrix: {all_pre_feats.shape}")
    print(f"[compute_centroid] Centroid shape : {centroid.shape} {centroid_diff.shape}")
    print(f"[compute_centroid] Centroid norm  : {np.linalg.norm(centroid):.4f}")
    print(f"[compute_centroid] Centroid diff norm: {np.linalg.norm(centroid_diff):.4f}")

    return centroid, centroid_diff


def main():
    parser = argparse.ArgumentParser(
        description="Precompute feature centroid for the full training split."
    )
    parser.add_argument("--dataset", default="levir_cd",
                        choices=["levir_cd", "reddplus"])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--csv-path",  default=None,
                        help="REDDPlus train CSV path")
    parser.add_argument("--encoder",   default="resnet18",
                        choices=["resnet18", "dinov3-vitb-lvd1689m","dinov3-vitl-lvd1689m","dinov3-vitl-sat493m"],
                        help="Encoder for centroid features (default: resnet18).\n")
    parser.add_argument("--out-path",  default=None,
                        help="Output .npy path (default: correlation/{dataset}_centroid_{encoder}.npy)")
    parser.add_argument("--device",    default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    out_path = args.out_path or (
        Path(__file__).parent / f"{args.dataset}_centroid_{args.encoder}.npy"
    )
    out_path = Path(out_path)

    if out_path.exists():
        print(f"[compute_centroid] Centroid already exists: {out_path}")
        print("  Delete it to recompute.  Exiting.")
        return

    centroid, centroid_diff = compute_centroid(
        dataset_name=args.dataset,
        data_root=args.data_root,
        encoder_name=args.encoder,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        csv_path=args.csv_path,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, centroid)
    np.save(out_path.with_name(f"{args.dataset}_centroid_diff_{args.encoder}.npy"), centroid_diff)
    print(f"[compute_centroid] Saved centroid → {out_path}")
    print(f"[compute_centroid] Saved centroid diff → {out_path.with_name(f'{args.dataset}_centroid_diff_{args.encoder}.npy')}")


if __name__ == "__main__":
    main()
