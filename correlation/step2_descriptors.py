"""
step2_descriptors.py — Compute the 14-dimensional descriptor vector for each subset.

All descriptors are computed from raw images and labels using a frozen encoder.
No trained Tiny-CD model is needed.

Descriptor table:

  Label-space (L):
    L1  Change Ratio               mean over subset of: sum(M) / (H*W)
    L2  Morphological Complexity   mean isoperimetric quotient per CC: perim²/(4π·area)
    L3  Connected Component Density count(CCs) / sum(changed pixels)

  Image-space (I):
    I1  Mean Absolute Difference   sum(|A - B|) / (H*W), mean over subset
    I2  Difference Image Entropy   Shannon entropy of histogram of |A - B|
    I3  Intra-Set Image Diversity  mean pairwise L2 distance among all pre-images

  Feature-space (F, frozen encoder):
    F1  Intra-Set Feature Diversity  mean pairwise cosine dist among 2*N feature vecs
    F2  Pre/Post Feature Distance     mean cosine_dist(f(A_i), f(B_i))
    F3  Distance to Centroid          mean cosine_dist(f(A_i), full-set centroid)
    F4  Label-Feature Consistency     Pearson corr of [feat_dist_i] vs [change_ratio_i]
    F5  Distance to Centroid-Diff     mean cosine_dist(|f(A_i)-f(B_i)|, centroid_diff)
    F6  Maximum Mean Discrepancy     RBF-kernel MMD between coreset and full pre-feat dist

  Cross-space (X):
    X1  Mask-Difference Calibration   Spearman corr between pixel-diff and change_ratio
    X2  Coreset Compression Fidelity  KL(subset || full) of label-ratio histograms

Usage:
    python correlation/step2_descriptors.py \\
        --dataset levir_cd \\
        --data-root downloads/LEVIR-CD \\
        --subsets-json correlation/subsets_levir_cd.json \\
        --centroid-path correlation/levir_cd_centroid_resnet18.npy \\
        --encoder resnet18 \\
        --out-path correlation/descriptors_levir_cd_resnet18.npy

Output:
    correlation/descriptors_{dataset}_{encoder}.npy  : float32 [100, 14]
    correlation/descriptor_names.json                : list of 14 names
"""

from __future__ import annotations
import traceback
import argparse
import json
import sys
import warnings
from pathlib import Path
from tqdm import tqdm
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import get_dataset
from correlation.encoder_utils import (
    build_encoder,
    extract_features_batch,
    mean_pairwise_cosine_distance,
)
from correlation.descriptors import (
    SampleData,
    L1, L2, L3,
    I1, I2,
    F1, F2, F3, F4, F5, F6,
    I3, X1, X2,
)


DESCRIPTOR_NAMES = [
    "L1_change_ratio",
    "L2_morpho_complexity",
    "L3_cc_density",
    "I1_mean_abs_diff",
    "I2_diff_entropy",
    "I3_image_diversity",
    "F1_feature_diversity",
    "F2_prepost_feat_dist",
    "F3_centroid_dist",
    "F4_label_feat_consistency",
    "F5_centroid_diff_dist",
    "F6_mmd",
    "X1_mask_diff_calibration",
    "X2_compression_fidelity",
]

N_DESCRIPTORS = len(DESCRIPTOR_NAMES)  # 14
LEGACY_N_DESCRIPTORS = 13


# ── Main descriptor computation ───────────────────────────────────────────────

def compute_descriptors_for_subset(
    indices:               list[int],
    dataset,
    encoder:               torch.nn.Module,
    centroid:              torch.Tensor,
    centroid_diff:         torch.Tensor,
    dataset_change_ratios: np.ndarray,
    device:                str,
    dataset_pre_feats:     torch.Tensor | None = None,
    descriptor_mask:       np.ndarray | None = None,
    existing:              np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute descriptors for one subset.

    Args:
        indices:               Sample indices into ``dataset``.
        dataset:               Loaded training dataset.
        encoder:               Frozen encoder module.
        centroid:              [d] mean feature vector of the full dataset (pre-images).
        centroid_diff:         [d] mean |pre_feat − post_feat| vector of the full dataset.
        dataset_change_ratios: [N_full] change ratios for every sample in the full dataset.
        device:                CUDA/CPU device string.
        dataset_pre_feats:     [N_full, d] pre-image features for F6 (optional).
        descriptor_mask:       bool [N_DESCRIPTORS]; True = recompute that slot.
        existing:              prior descriptor row to merge into (optional).

    Returns:
        np.ndarray of shape [N_DESCRIPTORS], dtype float32.
    """
    if descriptor_mask is None:
        descriptor_mask = np.ones(N_DESCRIPTORS, dtype=bool)

    out = (
        existing.astype(np.float32, copy=True)
        if existing is not None
        else np.full(N_DESCRIPTORS, np.nan, dtype=np.float32)
    )
    if not descriptor_mask.any():
        return out

    need_label = descriptor_mask[0:3].any()
    need_image = descriptor_mask[3:6].any() or descriptor_mask[12]
    need_feat  = descriptor_mask[[6, 7, 8, 9, 10, 11]].any()

    samples: list[SampleData] = []
    pre_tensors:  list[torch.Tensor] = []
    post_tensors: list[torch.Tensor] = []

    if need_label or need_image or need_feat:
        for idx in indices:
            sample = dataset[idx]
            img    = sample["img"]
            pre_t  = img[0]
            post_t = img[1]

            pre_np  = (pre_t .permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            post_np = (post_t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            mask_np = sample["gt_semantic_seg"].squeeze(0).numpy().astype(np.uint8)

            samples.append(SampleData(
                pre_img=pre_np,
                post_img=post_np,
                mask=mask_np,
                change_ratio=float(mask_np.mean()),
            ))
            pre_tensors.append(pre_t)
            post_tensors.append(post_t)

    change_ratios = np.array([s["change_ratio"] for s in samples], dtype=np.float32)

    pre_feats = post_feats = diff_feats = all_feats = None
    if need_feat:
        pre_batch  = torch.stack(pre_tensors).to(device)
        post_batch = torch.stack(post_tensors).to(device)

        with torch.no_grad():
            pre_feats  = extract_features_batch(encoder, pre_batch,  device)
            post_feats = extract_features_batch(encoder, post_batch, device)

        diff_feats = (pre_feats - post_feats).abs()
        all_feats  = torch.cat([pre_feats, post_feats], dim=0)

        for i, s in enumerate(samples):
            s["pre_feat"]  = pre_feats[i].cpu()
            s["post_feat"] = post_feats[i].cpu()
            s["diff_feat"] = diff_feats[i].cpu()

    centroid_cpu      = centroid.cpu()
    centroid_diff_cpu = centroid_diff.cpu()

    i1_per_sample = None
    if descriptor_mask[3] or descriptor_mask[12]:
        i1_per_sample = np.array([I1(s) for s in samples], dtype=np.float32)

    if descriptor_mask[0]:
        out[0] = float(np.mean([L1(s) for s in samples]))
    if descriptor_mask[1]:
        out[1] = float(np.mean([L2(s) for s in samples]))
    if descriptor_mask[2]:
        out[2] = float(np.mean([L3(s) for s in samples]))
    if descriptor_mask[3]:
        out[3] = float(np.mean(i1_per_sample))
    if descriptor_mask[4]:
        out[4] = float(np.mean([I2(s) for s in samples]))
    if descriptor_mask[5]:
        out[5] = I3([s["pre_img"] for s in samples])
    if descriptor_mask[6]:
        out[6] = F1(all_feats)
    if descriptor_mask[7]:
        out[7] = float(np.mean([F2(s) for s in samples]))
    if descriptor_mask[8]:
        out[8] = float(np.mean([F3(s, centroid_cpu) for s in samples]))
    if descriptor_mask[9]:
        out[9] = F4(pre_feats, post_feats, change_ratios)
    if descriptor_mask[10]:
        out[10] = float(np.mean([F5(s, centroid_diff_cpu) for s in samples]))
    if descriptor_mask[11]:
        if dataset_pre_feats is None:
            raise ValueError("dataset_pre_feats is required to compute F6")
        idx_t = torch.as_tensor(list(indices), dtype=torch.long)
        out[11] = F6(pre_feats, dataset_pre_feats[idx_t])
    if descriptor_mask[12]:
        if i1_per_sample is None:
            i1_per_sample = np.array([I1(s) for s in samples], dtype=np.float32)
        out[12] = X1(i1_per_sample, change_ratios)
    if descriptor_mask[13]:
        out[13] = X2(change_ratios, dataset_change_ratios)

    return out


def _precompute_dataset_pre_feats(
    dataset,
    encoder: torch.nn.Module,
    device: str,
    batch_size: int = 64,
) -> torch.Tensor:
    """Extract pre-image features for every sample in ``dataset`` (for F6)."""
    pre_tensors: list[torch.Tensor] = []
    for i in range(len(dataset)):
        pre_tensors.append(dataset[i]["img"][0])

    feats: list[torch.Tensor] = []
    for start in range(0, len(pre_tensors), batch_size):
        batch = torch.stack(pre_tensors[start:start + batch_size]).to(device)
        with torch.no_grad():
            feats.append(extract_features_batch(encoder, batch, device).cpu())
    return torch.cat(feats, dim=0)


def _load_or_init_descriptor_matrix(
    out_path: Path,
    n_subsets: int,
) -> np.ndarray:
    """Load an existing descriptor matrix and pad missing columns with NaN."""
    if not out_path.exists():
        return np.full((n_subsets, N_DESCRIPTORS), np.nan, dtype=np.float32)

    X = np.load(out_path).astype(np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.shape[0] != n_subsets:
        raise ValueError(
            f"Existing descriptor file has {X.shape[0]} rows but "
            f"{n_subsets} subsets were requested."
        )
    if X.shape[1] == LEGACY_N_DESCRIPTORS:
        migrated = np.full((n_subsets, N_DESCRIPTORS), np.nan, dtype=np.float32)
        migrated[:, 0:11] = X[:, 0:11]
        migrated[:, 12] = X[:, 11]   # X1
        migrated[:, 13] = X[:, 12]   # X2
        X = migrated
    elif X.shape[1] < N_DESCRIPTORS:
        pad = np.full(
            (n_subsets, N_DESCRIPTORS - X.shape[1]),
            np.nan,
            dtype=np.float32,
        )
        X = np.hstack([X, pad])
    elif X.shape[1] > N_DESCRIPTORS:
        X = X[:, :N_DESCRIPTORS]
    return X


def compute_all_descriptors(
    dataset_name:  str,
    data_root:     str,
    subsets:       list[dict],
    encoder_name:  str = "resnet18",
    centroid_path: str | None = None,
    device:        str = "cuda",
    csv_path:      str | None = None,
    existing:      np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute descriptors for all subsets.

    Returns:
        np.ndarray of shape [n_subsets, N_DESCRIPTORS].
    """
    # ── Load dataset ──────────────────────────────────────────────────────────
    if dataset_name == "reddplus":
        if csv_path is None:
            raise ValueError("--csv-path is required for reddplus")
        train_ds = get_dataset(dataset_name, root=data_root, csv_path=csv_path)
    else:
        train_ds = get_dataset(dataset_name, root=data_root, split="train")

    # ── Build encoder ─────────────────────────────────────────────────────────
    encoder = build_encoder(encoder_name, device)

    # ── Load centroid ─────────────────────────────────────────────────────────
    if centroid_path is None:
        default = (
            Path(__file__).parent
            / f"{dataset_name}_centroid_{encoder_name}.npy"
        )
        centroid_path = str(default)

    if not Path(centroid_path).exists():
        raise FileNotFoundError(
            f"Centroid file not found: {centroid_path}\n"
            f"Run compute_centroid.py first."
        )
    centroid = torch.from_numpy(np.load(centroid_path)).float()
    print(f"[step2_descriptors] Centroid loaded: {centroid.shape}")
    centroid_diff = torch.from_numpy(
        np.load(
            Path(centroid_path).with_name(
                f"{dataset_name}_centroid_diff_{encoder_name}.npy"
            )
        )
    ).float()
    print(f"[step2_descriptors] Centroid diff loaded: {centroid_diff.shape}")

    # ── Precompute full-dataset change ratios (needed for X2) ─────────────────
    print(f"[step2_descriptors] Precomputing dataset change ratios ({len(train_ds)} samples)…")
    dataset_change_ratios = np.array(
        [
            float(train_ds[i]["gt_semantic_seg"].squeeze(0).numpy().mean())
            for i in tqdm(range(len(train_ds)), desc="Dataset change ratios", leave=False)
        ],
        dtype=np.float32,
    )

    # ── Compute ───────────────────────────────────────────────────────────────
    n = len(subsets)
    X = (
        existing.astype(np.float32, copy=True)
        if existing is not None
        else np.full((n, N_DESCRIPTORS), np.nan, dtype=np.float32)
    )

    need_f6 = np.isnan(X[:, 11]).any()
    dataset_pre_feats = None
    if need_f6:
        print("[step2_descriptors] Precomputing full-dataset pre-image features for F6 …")
        dataset_pre_feats = _precompute_dataset_pre_feats(train_ds, encoder, device)

    for i, subset_info in enumerate(tqdm(subsets, desc="Computing descriptors")):
        sid     = subset_info["subset_id"]
        indices = subset_info["indices"]
        row_mask = np.isnan(X[i])
        if not row_mask.any():
            continue

        try:
            X[i] = compute_descriptors_for_subset(
                indices=indices,
                dataset=train_ds,
                encoder=encoder,
                centroid=centroid,
                centroid_diff=centroid_diff,
                dataset_change_ratios=dataset_change_ratios,
                device=device,
                dataset_pre_feats=dataset_pre_feats,
                descriptor_mask=row_mask,
                existing=X[i],
            )
        except Exception as e:
            print(f"[step2_descriptors] ERROR subset {sid}: {e}")
            traceback.print_exc()
            X[i, row_mask] = np.nan

        if (i + 1) % 10 == 0 or i == n - 1:
            print(f"  [{i + 1}/{n}] subset {sid:04d}: {X[i].round(4)}")

    return X


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Compute 14-dimensional descriptors for each random subset."
    )
    parser.add_argument("--dataset", default="levir_cd",
                        choices=["levir_cd", "reddplus"])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--csv-path", default=None,
                        help="REDDPlus train CSV path")
    parser.add_argument("--subsets-json", required=True,
                        help="JSON from step1_generate_subsets.py")
    parser.add_argument("--centroid-path", default=None,
                        help="Path to centroid .npy (from compute_centroid.py)")
    parser.add_argument("--encoder", default="resnet18",
                        choices=["resnet18", "dinov3-vitb", "dinov3-vitl"],
                        help="Frozen encoder for feature-space descriptors (default: resnet18).\n"
                             "  dinov3-vitb: ViT-B/16 LVD-1689M (768-d, gated)\n"
                             "  dinov3-vitl: ViT-L/16 SAT-493M  (1024-d, gated, recommended)")
    parser.add_argument("--out-path", default=None,
                        help="Output .npy path "
                             "(default: correlation/descriptors_{dataset}_{encoder}.npy)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_path = args.out_path or (
        Path(__file__).parent
        / f"descriptors_{args.dataset}_{args.encoder}.npy"
    )
    out_path = Path(out_path)

    with open(args.subsets_json) as f:
        subsets = json.load(f)
    print(f"[step2_descriptors] Loaded {len(subsets)} subsets from {args.subsets_json}")

    existing = _load_or_init_descriptor_matrix(out_path, len(subsets))
    n_missing = int(np.isnan(existing).any(axis=1).sum())
    if out_path.exists():
        print(
            f"[step2_descriptors] Loaded existing descriptors from {out_path} "
            f"({n_missing}/{len(subsets)} subsets need updates)."
        )
    elif n_missing == len(subsets):
        print("[step2_descriptors] No existing output; computing all descriptors.")

    X = compute_all_descriptors(
        dataset_name=args.dataset,
        data_root=args.data_root,
        subsets=subsets,
        encoder_name=args.encoder,
        centroid_path=args.centroid_path,
        device=args.device,
        csv_path=args.csv_path,
        existing=existing,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, X)
    print(f"\n[step2_descriptors] Saved descriptors: {X.shape} → {out_path}")

    names_path = out_path.with_name("descriptor_names.json")
    with open(names_path, "w") as f:
        json.dump(DESCRIPTOR_NAMES, f, indent=2)
    print(f"[step2_descriptors] Descriptor names → {names_path}")

    print("\n── Descriptor summary ───────────────────────────────────────────")
    for j, name in enumerate(DESCRIPTOR_NAMES):
        col = X[:, j]
        valid = col[np.isfinite(col)]
        if len(valid) > 0:
            print(f"  {name:35s}  mean={valid.mean():.4f}  std={valid.std():.4f}  "
                  f"[{valid.min():.4f}, {valid.max():.4f}]")
        else:
            print(f"  {name:35s}  ALL NaN")


if __name__ == "__main__":
    main()
