"""
Feature Activation (FA) coreset selection for bi-temporal change detection.

Adaptation of Nogueira et al. 2026 (IEEE Access) for bi-temporal CD:
  Original: score(x) = mean activation magnitude of ResNet-18 penultimate
            layer on a single image → selects high-information samples.
  Ours:     score(x) = mean activation on |post - pre| difference image →
            selects samples with the strongest/most complex change signal.

No training required. Model-agnostic (frozen ImageNet ResNet-18 weights).

References:
    Nogueira et al., "Core-Set Selection for Data-efficient Land Cover
    Segmentation", IEEE Access 2026. https://arxiv.org/abs/2505.01225

    Code (FA + CB):
        https://github.com/keillernogueira/data-centric-rs-classification
    Code (FA, FD, LA, LD):
        https://github.com/microsoft/data-centric-satellite-segmentation
"""

import numpy as np
import torch
import torchvision.models as tvm
from torch.utils.data import DataLoader

from .base_pruner import BasePruner


class FAPruner(BasePruner):
    """
    Feature Activation (FA) coreset selection for bi-temporal CD.

    Selects samples with the highest mean absolute activation in the
    ResNet-18 feature space computed from the chosen bi-temporal fusion
    strategy.

    Args:
        keep_ratio:  Fraction of samples to keep.
        batch_size:  Feature extraction batch size.
        device:      "cuda" or "cpu".
        num_workers: DataLoader workers.
        seed:        Not used for scoring (deterministic), kept for API consistency.
        structure:   Bi-temporal fusion strategy:
                     ``"diff"``   (default) – |f(T1) − f(T2)|, element-wise
                     absolute difference of encoder features.
                     ``"cat"``    – [f(T1), f(T2)], concatenation of encoder
                     features (doubles feature dimension).
                     ``"change"`` – f(|T2 − T1|), encoder applied to the raw
                     pixel-level absolute difference image.
    """

    name = "fa"

    def __init__(
        self,
        keep_ratio: float,
        batch_size: int = 64,
        device: str = "cuda",
        num_workers: int = 4,
        seed: int = 42,
        structure: str = "diff",  # diff: |f(T1)-f(T2)|, cat: [f(T1),f(T2)], change: f(|T2-T1|)
    ):
        super().__init__(keep_ratio, seed)
        self.batch_size  = batch_size
        self.device      = device
        self.num_workers = num_workers
        self.structure   = structure
        self._encoder    = None
        print(f"Initialized {self.name} pruner with structure={self.structure}, batch_size={batch_size}, device={device}, seed={seed}")

    def _get_encoder(self) -> torch.nn.Module:
        """ResNet-18 up to and including the final average pooling layer."""
        if self._encoder is None:
            backbone = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
            # Drop the FC head; output is [B, 512, 1, 1] after avg pool
            self._encoder = torch.nn.Sequential(
                *list(backbone.children())[:-1]
            ).to(self.device).eval()
        return self._encoder

    def _extract_features(self, enc: torch.nn.Module, imgs: torch.Tensor) -> torch.Tensor:
        """
        Extract a feature vector per (T1, T2) pair using the chosen structure.

        Args:
            enc:  Frozen ResNet-18 encoder (no FC head).
            imgs: Tensor[B, 2, C, H, W] — stacked pre/post images.
        Returns:
            Tensor[B, D] — D=512 for ``"diff"``/``"change"``; D=1024 for ``"cat"``.
        """
        pre, post = imgs[:, 0], imgs[:, 1]
        if self.structure == "change":
            diff = (post - pre).abs()[:, :3]                      # [B, 3, H, W]
            f = enc(diff).squeeze(-1).squeeze(-1)                 # [B, 512]
        elif self.structure == "cat":
            f1 = enc(pre[:, :3]).squeeze(-1).squeeze(-1)          # [B, 512]
            f2 = enc(post[:, :3]).squeeze(-1).squeeze(-1)         # [B, 512]
            f = torch.cat([f1, f2], dim=1)                        # [B, 1024]
        elif self.structure == "diff":
            f1 = enc(pre[:, :3]).squeeze(-1).squeeze(-1)          # [B, 512]
            f2 = enc(post[:, :3]).squeeze(-1).squeeze(-1)         # [B, 512]
            f = (f1 - f2).abs()                                   # [B, 512]
        else:
            raise ValueError(f"Unknown structure '{self.structure}'")
        return f

    def score_samples(self, dataset, model=None) -> np.ndarray:
        """
        Compute FA score for every sample.

        FA score = mean absolute activation of the feature vector produced
        by the chosen bi-temporal fusion strategy.

        Returns:
            np.ndarray[N], dtype float32.  Higher = selected first.
        """
        enc    = self._get_encoder()
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=(self.device == "cuda"),
        )
        scores = []
        with torch.no_grad():
            for batch in loader:
                imgs  = batch["img"].to(self.device)              # [B, 2, C, H, W]
                feats = self._extract_features(enc, imgs)         # [B, D]
                score = feats.abs().mean(dim=1)                   # [B] — FA score
                scores.append(score.cpu().numpy())

        return np.concatenate(scores).astype(np.float32)
