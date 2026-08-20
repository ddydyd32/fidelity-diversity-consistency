"""
Label Activation (LA) coreset selection for bi-temporal change detection.

Adaptation of Nogueira et al. 2026 (IEEE Access) for binary CD:
  Original: score(x) = Shannon entropy of the multi-class label frequency
            histogram (high entropy → diverse classes present → high info).
  Ours:     score(x) = Shannon entropy of the binary change mask
            H(p) = -p·log₂(p) - (1-p)·log₂(1-p)
            where p = fraction of changed pixels (change_ratio).

Operates purely on pre-loaded change_ratio values — no image loading required.
Supports three scoring modes (ablation via `mode` arg):
  "entropy"      — H(change_ratio); peaks at p=0.5 (default)
  "change_ratio" — select highest fraction of changed pixels
  "rare_first"   — 1/change_ratio; prioritises sparsely changed patches

No images or training required.

References:
    Nogueira et al., "Core-Set Selection for Data-efficient Land Cover
    Segmentation", IEEE Access 2026. https://arxiv.org/abs/2505.01225

    Code (FA, FD, LA, LD):
        https://github.com/microsoft/data-centric-satellite-segmentation
    Code (FA + CB):
        https://github.com/keillernogueira/data-centric-rs-classification
"""

import numpy as np
from torch.utils.data import DataLoader

from .base_pruner import BasePruner


class LAPruner(BasePruner):
    """
    Label Activation (LA) coreset selection for bi-temporal change detection.

    Scores samples by the Shannon entropy of their binary change mask.
    Selects patches that are neither trivially empty (p≈0) nor trivially
    full (p≈1), as these carry the most label information.

    Compared to scoring by raw change_ratio, entropy scoring avoids
    over-representing large clearcuts (p→1) and favours partial / mixed
    disturbance patches that are harder for the model to learn.

    Args:
        keep_ratio:  Fraction of samples to keep.
        mode:        Scoring mode — one of:
                       "entropy"      (default) H(p), peaks at p=0.5
                       "change_ratio" raw change_ratio (highest fraction first)
                       "rare_first"   1/change_ratio (lowest fraction first;
                                      good for extreme imbalance datasets)
        eps:         Small value to avoid log(0). Default 1e-8.
        batch_size:  DataLoader batch size for collecting change_ratio values.
        num_workers: DataLoader workers.
        seed:        Not used for scoring (deterministic), kept for API consistency.
    """

    name = "la"

    _VALID_MODES = ("entropy", "change_ratio", "rare_first")

    def __init__(
        self,
        keep_ratio: float,
        mode: str = "entropy",
        eps: float = 1e-8,
        batch_size: int = 256,
        num_workers: int = 4,
        seed: int = 42,
        **unused_kwargs,
    ):
        super().__init__(keep_ratio, seed)
        if mode not in self._VALID_MODES:
            raise ValueError(
                f"Unknown mode '{mode}'. Choose from {self._VALID_MODES}."
            )
        self.mode        = mode
        self.eps         = eps
        self.batch_size  = batch_size
        self.num_workers = num_workers

    @staticmethod
    def _binary_entropy(p: np.ndarray, eps: float) -> np.ndarray:
        """
        Shannon entropy of a Bernoulli(p) variable, in bits.

        H(p) = -p·log₂(p) - (1-p)·log₂(1-p)

        Args:
            p:   np.ndarray of change ratios in [0, 1].
            eps: Clipping value to avoid log(0).
        Returns:
            np.ndarray of entropy values in [0, 1] (bits).
        """
        p = np.clip(p, eps, 1.0 - eps)
        return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))

    def score_samples(self, dataset, model=None) -> np.ndarray:
        """
        Collect change_ratio for every sample, then compute the chosen score.

        This is lightweight: only the "change_ratio" field from each batch
        dict is read, so dataset implementations that precompute or cache
        change ratios avoid full image loading entirely.

        Args:
            dataset: BaseCDDataset — must expose "change_ratio" in __getitem__.
            model:   Ignored (LA is model-free).

        Returns:
            np.ndarray[N], dtype float32.  Higher score = selected first.
        """
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
        ratios = []
        for batch in loader:
            # image: batch["img"] [B, 2, C, H, W]
            # label: batch["gt_semantic_seg"] [B, 1, H, W]
            ratios.append(batch["change_ratio"].numpy()) # [B, 1, H, W]
        ratios = np.concatenate(ratios).astype(np.float32)   # [N]

        if self.mode == "entropy":
            return self._binary_entropy(ratios, self.eps)

        if self.mode == "change_ratio":
            return ratios

        if self.mode == "rare_first":
            # Reward low change_ratio patches — captures hard negatives and
            # early-stage disturbance events that high-ratio methods discard.
            return 1.0 / (ratios + self.eps)

        raise ValueError(f"Unexpected mode '{self.mode}'")  # unreachable
