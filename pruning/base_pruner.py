"""
Abstract base class for all coreset selection / pruning methods.
"""

from abc import ABC, abstractmethod

import numpy as np


class BasePruner(ABC):
    """
    All pruning methods must implement `score_samples`.

    `select` is implemented here using the scores returned by `score_samples`,
    but geometric methods (k-Center, FD) override `select` directly because
    they don't produce per-sample scalar scores.

    Convention: higher score = more important = more likely to be kept.

    Args:
        keep_ratio: Fraction of samples to retain. Must be in (0, 1].
        seed:       Random seed for reproducibility.
    """

    def __init__(self, keep_ratio: float, seed: int = 42, **unused_kwargs):
        print(f"[base_pruner.py/BasePruner.__init__] unused_kwargs: {unused_kwargs}")
        if not (0.0 < keep_ratio <= 1.0):
            raise ValueError(
                f"keep_ratio must be in (0, 1], got {keep_ratio}."
            )
        self.keep_ratio = keep_ratio
        self.seed = seed

    @abstractmethod
    def score_samples(self, dataset, model=None) -> np.ndarray:
        """
        Compute a scalar importance score for every sample in `dataset`.

        Args:
            dataset: BaseCDDataset instance.
            model:   Trained/partially-trained CD model, or None for model-free
                     methods (Random, k-Center, FA, FD).

        Returns:
            scores: np.ndarray of shape [N], dtype float32.
                    Higher = more important.
        """
        ...

    def select(self, dataset, model=None) -> np.ndarray:
        """
        Return sorted indices of the top-k most important samples.

        k = ceil(keep_ratio × N).

        Geometric methods (KCenterPruner, FDPruner) override this method
        entirely since they perform selection without per-sample scores.

        Returns:
            np.ndarray of int indices, length k, sorted descending by score.
        """
        
        # example code:
        # loader = DataLoader(
        #     dataset,
        #     batch_size=self.batch_size,
        #     shuffle=False,
        #     num_workers=self.num_workers,
        #     pin_memory=(self.device == "cuda"),
        # )
        # feats = []
        # with torch.no_grad():
        #     for batch in loader:
        #         imgs = batch["img"].to(self.device)           # [B, 2, C, H, W]
        #         change_ratio = batch["change_ratio"].to(self.device)  # [B]
        #         masks = batch["gt_semantic_seg"].cpu()   # [B, 1, H, W]

        scores = self.score_samples(dataset, model)
        n_keep = max(1, int(np.ceil(self.keep_ratio * len(scores))))
        # argsort ascending → reverse for descending (highest score first)
        return np.argsort(scores)[::-1][:n_keep].copy()

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier used in filenames and logs."""
        ...
