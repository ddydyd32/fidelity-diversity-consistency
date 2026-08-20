"""
Gaussian-Weighted Feature Diversity (GWFD) coreset selection for change detection.

This method uses Gaussian proximity weighting to bias selection toward a target band
of change ratios, combined with a Feature Diversity (clustering) step.
"""

import numpy as np
import torch
import torchvision.models as tvm
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import DataLoader

from .base_pruner import BasePruner


class GWFDPruner(BasePruner):
    """
    Gaussian-Weighted Feature Diversity (GWFD) coreset selection.

    Args:
        keep_ratio:   Fraction of samples to keep.
        diversity:    If True, run weighted k-means on features with Gaussian weights.
                      If False, select the top-k samples closest to the target change ratio.
        sigma_scale:  Multiplier for the change ratio standard deviation to control band width.
        batch_size:   Feature extraction batch size.
        device:       "cuda" or "cpu".
        n_init:       MiniBatchKMeans n_init (default 10).
        num_workers:  DataLoader workers.
        seed:         Random seed.
        structure:    Bi-temporal fusion strategy: "diff", "cat", "change".
    """

    name = "gwfd"

    def __init__(
        self,
        keep_ratio: float,
        diversity: bool = True,
        sigma_scale: float = 1.0,
        batch_size: int = 64,
        device: str = "cuda",
        n_init: int = 10,
        num_workers: int = 4,
        seed: int = 42,
        structure: str = "diff",
        filter_outliers: bool = True,
    ):
        super().__init__(keep_ratio, seed)
        self.diversity = diversity
        self.sigma_scale = sigma_scale
        self.batch_size = batch_size
        self.device = device
        self.n_init = n_init
        self.num_workers = num_workers
        self.structure = structure
        self.filter_outliers = filter_outliers
        self._encoder = None
        print(
            f"Initialized GWFD pruner with diversity={self.diversity}, "
            f"sigma_scale={self.sigma_scale}, structure={self.structure}, "
            f"batch_size={self.batch_size}, device={self.device}, seed={seed}, "
            f"filter_outliers={self.filter_outliers}"
        )

    def _get_encoder(self) -> torch.nn.Module:
        if self._encoder is None:
            backbone = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
            self._encoder = torch.nn.Sequential(
                *list(backbone.children())[:-1]
            ).to(self.device).eval()
        return self._encoder

    def _extract_features(self, dataset) -> np.ndarray:
        """Extract [N, D] features using the chosen bi-temporal fusion strategy."""
        enc = self._get_encoder()
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=(self.device == "cuda"),
        )
        feats = []
        with torch.no_grad():
            for batch in loader:
                imgs = batch["img"].to(self.device)           # [B, 2, C, H, W]
                pre, post = imgs[:, 0], imgs[:, 1]
                if self.structure == "change":
                    diff = (post - pre).abs()[:, :3]          # [B, 3, H, W]
                    f = enc(diff).squeeze(-1).squeeze(-1)     # [B, 512]
                elif self.structure == "cat":
                    f1 = enc(pre[:, :3]).squeeze(-1).squeeze(-1)   # [B, 512]
                    f2 = enc(post[:, :3]).squeeze(-1).squeeze(-1)  # [B, 512]
                    f = torch.cat([f1, f2], dim=1)                 # [B, 1024]
                elif self.structure == "diff":
                    f1 = enc(pre[:, :3]).squeeze(-1).squeeze(-1)   # [B, 512]
                    f2 = enc(post[:, :3]).squeeze(-1).squeeze(-1)  # [B, 512]
                    f = (f1 - f2).abs()                            # [B, 512]
                else:
                    raise ValueError(f"Unknown structure '{self.structure}'")
                feats.append(f.cpu().numpy())

        return np.concatenate(feats, axis=0)

    def score_samples(self, dataset, model=None) -> np.ndarray:
        """Not score-based, select directly overrides this."""
        return np.zeros(len(dataset), dtype=np.float32)

    def select(self, dataset, model=None) -> np.ndarray:
        # 1. Extract change ratios
        print(f"[GWFDPruner] Extracting change ratios for all {len(dataset)} samples...")
        change_ratios = []
        for i in range(len(dataset)):
            # Load item; change_ratio is float
            sample = dataset[i]
            change_ratios.append(sample["change_ratio"])
        change_ratios = np.array(change_ratios, dtype=np.float32)

        mu = change_ratios.mean()
        std = change_ratios.std()
        print(f"[GWFDPruner] Dataset change ratios: mean={mu:.4f}, std={std:.4f}")

        # Compute Gaussian proximity weights
        if std < 1e-8:
            w = np.ones(len(change_ratios), dtype=np.float32)
        else:
            sigma = std * self.sigma_scale
            w = np.exp(-0.5 * ((change_ratios - mu) / sigma) ** 2)

        if self.filter_outliers:
            if std > 1e-8:
                valid_mask = np.abs(change_ratios - mu) <= 1 * std
                valid_indices = np.where(valid_mask)[0]
                print(f"[GWFDPruner] Filtering outliers: keeping {len(valid_indices)}/{len(dataset)} samples within [{mu - 1*std:.4f}, {mu + 1*std:.4f}]")
            else:
                valid_indices = np.arange(len(dataset))
                print(f"[GWFDPruner] std is too small ({std:.4e}), skipping filtering.")
        else:
            valid_indices = np.arange(len(dataset))

        n_keep = max(1, int(np.ceil(self.keep_ratio * len(dataset))))
        n_keep = min(len(valid_indices), n_keep)

        # ABLATION PATH: diversity off
        if not self.diversity:
            print(f"[GWFDPruner] Diversity is OFF. Selecting top {n_keep} samples closest to the mean change ratio...")
            # Return top-k samples with highest weights among valid_indices
            valid_w = w[valid_indices]
            top_valid_indices = np.argsort(valid_w)[::-1][:n_keep]
            return valid_indices[top_valid_indices].copy()

        # DIVERSITY PATH: diversity on (weighted k-means)
        print(f"[GWFDPruner] Diversity is ON. Extracting features and running weighted k-means...")
        feats = self._extract_features(dataset)
        valid_feats = feats[valid_indices]
        valid_w = w[valid_indices]

        km = MiniBatchKMeans(
            n_clusters=n_keep,
            random_state=self.seed,
            n_init=self.n_init,
            batch_size=min(1024, len(valid_feats)),
        )
        km.fit(valid_feats)#, sample_weight=valid_w)
        labels = km.labels_

        selected = []
        for c in range(n_keep):
            cluster_indices = np.where(labels == c)[0]
            if len(cluster_indices) == 0:
                continue
            centroid = km.cluster_centers_[c]
            dists = np.linalg.norm(valid_feats[cluster_indices] - centroid, axis=1)
            best_idx_in_cluster = cluster_indices[int(np.argmin(dists))]
            selected.append(valid_indices[best_idx_in_cluster])

        # Handle potential empty clusters by filling from the highest weighted samples not yet selected
        if len(selected) < n_keep:
            n_missing = n_keep - len(selected)
            print(f"[GWFDPruner] Warning: Found {n_missing} empty clusters. Filling with highest-weight samples...")
            selected_set = set(selected)
            sorted_valid_by_weight = valid_indices[np.argsort(valid_w)[::-1]]
            for idx in sorted_valid_by_weight:
                if len(selected) >= n_keep:
                    break
                if idx not in selected_set:
                    selected.append(idx)
                    selected_set.add(idx)

        return np.array(selected, dtype=np.int64)
