"""
Feature Diversity (FD) coreset selection for bi-temporal change detection.

Adaptation of Nogueira et al. 2026 (IEEE Access) for bi-temporal CD:
  Original: k-means clustering on ResNet-18 features of single images;
            select the sample closest to each cluster centroid.
  Ours:     k-means on features of |post - pre| difference images, so clusters
            represent types of change (clearcut, fire, regrowth, partial
            disturbance) rather than static scene appearance.

Number of clusters k = ceil(keep_ratio × N), one representative per cluster.
No training required. Model-agnostic (frozen ImageNet ResNet-18 weights).

References:
    Nogueira et al., "Core-Set Selection for Data-efficient Land Cover
    Segmentation", IEEE Access 2026. https://arxiv.org/abs/2505.01225

    Code (FA, FD, LA, LD):
        https://github.com/microsoft/data-centric-satellite-segmentation
"""

import numpy as np
import torch
import torchvision.models as tvm
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import DataLoader

from .base_pruner import BasePruner


class FDPruner(BasePruner):
    """
    Feature Diversity (FD) coreset selection for bi-temporal CD.

    Clusters the feature space (computed with the chosen bi-temporal fusion
    strategy) into k groups and selects the sample closest to each cluster
    centroid.  This ensures the coreset covers all types of change observed
    in the full dataset.

    Args:
        keep_ratio:  Fraction of samples to keep (= n_clusters / N).
        batch_size:  Feature extraction batch size.
        device:      "cuda" or "cpu".
        n_init:      MiniBatchKMeans n_init (default 10).
        num_workers: DataLoader workers.
        seed:        Random seed for k-means initialisation.
        structure:   Bi-temporal fusion strategy:
                     ``"diff"``   (default) – |f(T1) − f(T2)|, element-wise
                     absolute difference of encoder features.
                     ``"cat"``    – [f(T1), f(T2)], concatenation of encoder
                     features (doubles feature dimension).
                     ``"change"`` – f(|T2 − T1|), encoder applied to the raw
                     pixel-level absolute difference image.
    """

    name = "fd"

    def __init__(
        self,
        keep_ratio: float,
        batch_size: int = 64,
        device: str = "cuda",
        n_init: int = 10,
        num_workers: int = 4,
        seed: int = 42,
        structure: str = "diff",  # diff: |f(T1)-f(T2)|, cat: [f(T1),f(T2)], change: f(|T2-T1|)
    ):
        super().__init__(keep_ratio, seed)
        self.batch_size  = batch_size
        self.device      = device
        self.n_init      = n_init
        self.num_workers = num_workers
        self.structure   = structure
        self._encoder    = None
        print(f"Initialized {self.name} pruner with structure={self.structure}, batch_size={batch_size}, device={device}, n_init={n_init}, seed={seed}")

    def _get_encoder(self) -> torch.nn.Module:
        if self._encoder is None:
            backbone = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
            self._encoder = torch.nn.Sequential(
                *list(backbone.children())[:-1]
            ).to(self.device).eval()
        return self._encoder

    def _extract_features(self, dataset) -> np.ndarray:
        """Extract [N, D] features using the chosen bi-temporal fusion strategy."""
        enc    = self._get_encoder()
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
                    f    = enc(diff).squeeze(-1).squeeze(-1)  # [B, 512]
                elif self.structure == "cat":
                    f1 = enc(pre[:, :3]).squeeze(-1).squeeze(-1)   # [B, 512]
                    f2 = enc(post[:, :3]).squeeze(-1).squeeze(-1)  # [B, 512]
                    f  = torch.cat([f1, f2], dim=1)               # [B, 1024]
                elif self.structure == "diff":
                    f1 = enc(pre[:, :3]).squeeze(-1).squeeze(-1)   # [B, 512]
                    f2 = enc(post[:, :3]).squeeze(-1).squeeze(-1)  # [B, 512]
                    f  = (f1 - f2).abs()                           # [B, 512]
                else:
                    raise ValueError(f"Unknown structure '{self.structure}'")
                feats.append(f.cpu().numpy())

        return np.concatenate(feats, axis=0)   # [N, D]

    def score_samples(self, dataset, model=None) -> np.ndarray:
        """FD selection is via clustering — scores are unused."""
        return np.zeros(len(dataset), dtype=np.float32)

    def select(self, dataset, model=None) -> np.ndarray:
        """
        Cluster features into k groups; return the index of the
        sample closest to each cluster centroid.

        MiniBatchKMeans is used for memory efficiency at scale.
        """
        feats  = self._extract_features(dataset)
        n_keep = max(1, int(np.ceil(self.keep_ratio * len(feats))))

        km = MiniBatchKMeans(
            n_clusters=n_keep,
            random_state=self.seed,
            n_init=self.n_init,
            batch_size=min(1024, len(feats)),
        )
        labels = km.fit_predict(feats)   # [N]

        selected = []
        for c in range(n_keep):
            cluster_indices = np.where(labels == c)[0]
            if len(cluster_indices) == 0:
                continue  # empty cluster — can happen at extreme keep ratios
            centroid = km.cluster_centers_[c]                  # [512]
            dists    = np.linalg.norm(feats[cluster_indices] - centroid, axis=1)
            selected.append(cluster_indices[int(np.argmin(dists))])

        return np.array(selected)
