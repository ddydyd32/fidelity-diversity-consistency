"""
k-Center Greedy coreset selection for bi-temporal change detection.

Selects the subset whose Voronoi cells cover the full dataset in feature space,
minimising the maximum distance from any unselected sample to its nearest
selected neighbour (minimax facility location / furthest-point sampling).

No labels needed; can be run before any training.

Feature extraction:
  Option A (default, model-free): frozen ImageNet ResNet-50 on the
    absolute difference image |post - pre|.  Difference features capture
    change magnitude/type rather than static scene appearance.
  Option B: pass a trained CD model as `encoder` to use its Siamese encoder.

Geometry reference:
    Sener & Savarese, "Active Learning for CNNs: A Coreset Approach"
    ICLR 2018. https://arxiv.org/abs/1708.00489

DeepCore reference:
    https://github.com/PatrickZH/DeepCore/blob/main/deepcore/methods/kcentergreedy.py
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from .base_pruner import BasePruner


class KCenterPruner(BasePruner):
    """
    k-Center Greedy coreset selection for bi-temporal change detection.

    Args:
        keep_ratio:  Fraction of samples to keep.
        encoder:     "imagenet_resnet50" (default) or a nn.Module that maps
                     [B, 3, H, W] → [B, D].
        batch_size:  Feature extraction batch size.
        device:      "cuda" or "cpu".
        num_workers: DataLoader workers.
        seed:        Random seed (for initial centre selection).
    """

    name = "kcenter"

    def __init__(
        self,
        keep_ratio: float,
        encoder: str | torch.nn.Module = "imagenet_resnet50",
        batch_size: int = 64,
        device: str = "cuda",
        num_workers: int = 4,
        seed: int = 42,
        structure: str = "diff",  # diff: |f(T1) - f(T2)|， cat: [f(T1), f(T2)], change: f(|T2 - T1|)
    ):
        super().__init__(keep_ratio, seed)
        self.encoder_name = encoder if isinstance(encoder, str) else "custom"
        self.batch_size   = batch_size
        self.device       = device
        self.num_workers  = num_workers
        self._encoder     = encoder if isinstance(encoder, torch.nn.Module) else None
        self.structure    = structure
        print(f"Initialized {self.name} pruner with structure={self.structure}, encoder={self.encoder_name}, batch_size={batch_size}, device={device}, seed={seed}")

    def _build_encoder(self) -> torch.nn.Module:
        """Build the frozen ImageNet ResNet-50 encoder (no FC head)."""
        import torchvision.models as tvm
        backbone = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        enc = torch.nn.Sequential(*list(backbone.children())[:-1])  # drop FC
        return enc.to(self.device).eval()

    def _get_encoder(self) -> torch.nn.Module:
        if self._encoder is None:
            self._encoder = self._build_encoder()
        return self._encoder

    def _extract_features(self, dataset) -> np.ndarray:
        """
        Extract a flat feature vector per (T1, T2) pair.

        Strategy: encode |T2 - T1| difference image with ResNet-50.
        This focuses the feature space on the change signal rather than
        static scene content, making k-Center geometry more meaningful
        for change-diverse coresets.
        """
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
                imgs = batch["img"].to(self.device)   # [B, 2, C, H, W]
                pre, post = imgs[:, 0], imgs[:, 1]
                # ResNet-50 → [B, 2048, 1, 1] → [B, 2048]

                if self.structure == 'change':
                    diff = (post - pre).abs()[:, :3]      # [B, 3, H, W] first 3 ch
                    f = enc(diff).squeeze(-1).squeeze(-1)
                elif self.structure == 'cat':
                    f1 = enc(pre[:, :3]).squeeze(-1).squeeze(-1)
                    f2 = enc(post[:, :3]).squeeze(-1).squeeze(-1)
                    f = torch.cat([f1, f2], dim=1)
                elif self.structure == 'diff':
                    f1 = enc(pre[:, :3]).squeeze(-1).squeeze(-1)
                    f2 = enc(post[:, :3]).squeeze(-1).squeeze(-1)
                    f = (f1 - f2).abs()
                else:
                    raise ValueError(f"Unknown structure {self.structure}")
                feats.append(f.cpu().numpy())

        return np.concatenate(feats, axis=0)   # [N, 2048]

    @staticmethod
    def _greedy_kcenter(
        features: np.ndarray,
        n_keep: int,
        seed: int = 42,
    ) -> np.ndarray:
        """
        Greedy furthest-point sampling.

        Iteratively selects the sample that is furthest from the current
        selected set (maximises the minimum distance to any selected centre).

        This is the O(N × k) greedy approximation to the NP-hard k-Center
        problem, commonly used in active learning and coreset literature.

        Args:
            features: np.ndarray[N, D] — feature matrix.
            n_keep:   Number of centres to select.
            seed:     Seed for the initial random centre.

        Returns:
            np.ndarray of int indices, length n_keep.
        """
        rng = np.random.default_rng(seed)
        N = len(features)
        selected = [int(rng.integers(N))]
        dists    = np.full(N, np.inf)

        for _ in range(n_keep - 1):
            last      = features[selected[-1]]
            new_dists = np.linalg.norm(features - last, axis=1)
            dists     = np.minimum(dists, new_dists)
            selected.append(int(np.argmax(dists)))

        return np.array(selected)

    def score_samples(self, dataset, model=None) -> np.ndarray:
        """k-Center is geometric — `select` is overridden directly."""
        return np.zeros(len(dataset), dtype=np.float32)

    def select(self, dataset, model=None) -> np.ndarray:
        """
        Select a coreset via greedy furthest-point sampling in feature space.
        """
        features = self._extract_features(dataset)
        n_keep   = max(1, int(np.ceil(self.keep_ratio * len(features))))
        return self._greedy_kcenter(features, n_keep, self.seed)
