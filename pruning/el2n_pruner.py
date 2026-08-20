"""
EL2N (Expected L2 Norm) pruner adapted for change detection segmentation.

Original (classification):
    score(x) = E[||softmax(f(x)) - onehot(y)||²] over early checkpoints
    Paul et al., "Deep Learning on a Data Diet" (NeurIPS 2021)
    https://arxiv.org/abs/2107.07075

Our adaptation (binary change detection):
    score(x) = E[aggregate(||sigmoid(f(x)_ij) - y_ij||²)] per pixel (i,j),
    aggregated to sample level with change_weighted strategy to handle the
    extreme class imbalance in forest disturbance datasets.

Requires a warm-up training phase (~10% of total steps) and N checkpoint
snapshots before scoring. The warm-up model is discarded after scoring;
Phase 2 trains from scratch on the selected coreset.

DeepCore reference implementation:
    https://github.com/PatrickZH/DeepCore/blob/main/deepcore/methods/el2n.py
    (classification version — this file is the segmentation adaptation)
"""

from __future__ import annotations

from typing import List, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .base_pruner import BasePruner
from .utils import aggregate_score

try:
    from opencd_setup import opencd_forward_logits
except ImportError:
    opencd_forward_logits = None


class EL2NPruner(BasePruner):
    """
    EL2N coreset selection for change detection segmentation.

    Scores are averaged over `n_checkpoints` snapshots taken during a
    warm-up training run (10% of total max_iters by default).

    Args:
        keep_ratio:    Fraction of samples to keep (e.g. 0.10 for 10%).
        n_checkpoints: Number of warm-up snapshots to average (default 5).
        batch_size:    Scoring batch size.
        aggregation:   Pixel→sample aggregation strategy.
                       One of: "mean", "change_only", "change_weighted".
        device:        "cuda" or "cpu".
        num_workers:   DataLoader workers.
        seed:          Random seed.
    """

    name = "el2n"

    def __init__(
        self,
        keep_ratio: float,
        n_checkpoints: int = 5,
        batch_size: int = 32,
        aggregation: str = "change_weighted",
        device: str = "cuda",
        num_workers: int = 4,
        seed: int = 42,
    ):
        super().__init__(keep_ratio, seed)
        self.n_checkpoints = n_checkpoints
        self.batch_size    = batch_size
        self.aggregation   = aggregation
        self.device        = device
        self.num_workers   = num_workers

    def _score_once(self, dataset, model: torch.nn.Module) -> np.ndarray:
        """
        Score all samples with a single model checkpoint.

        The model must be an Open-CD segmentor; use opencd_forward_logits()
        (concatenated dual input + model._forward).
        """
        if opencd_forward_logits is None:
            raise ImportError("opencd_setup is required for EL2N scoring with Open-CD models.")
        model.eval()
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
                imgs   = batch["img"].to(self.device)             # [B, 2, C, H, W]
                masks  = batch["gt_semantic_seg"].to(self.device) # [B, 1, H, W]

                logits = opencd_forward_logits(model, imgs)
                if logits.shape[-2:] != masks.shape[-2:]:
                    logits = F.interpolate(
                        logits,
                        size=masks.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )

                # Probability of "change" class; sigmoid on binary logit or
                # softmax on two-class logit — handle both conventions.
                if logits.shape[1] == 1:
                    # Binary output: single logit
                    probs = torch.sigmoid(logits.squeeze(1))      # [B, H, W]
                else:
                    # Two-class output: softmax, take change class (index 1)
                    probs = torch.softmax(logits, dim=1)[:, 1]    # [B, H, W]

                target = masks.squeeze(1).float()                 # [B, H, W]

                for i in range(imgs.size(0)):
                    px_err = (probs[i] - target[i]).pow(2)        # [H, W]
                    score  = aggregate_score(
                        px_err, target[i].bool(), self.aggregation
                    )
                    scores.append(score)

        return np.array(scores, dtype=np.float32)

    def score_samples(
        self,
        dataset,
        model: Union[torch.nn.Module, List[torch.nn.Module], None] = None,
    ) -> np.ndarray:
        """
        Compute EL2N importance scores, optionally averaged across checkpoints.

        Args:
            dataset: BaseCDDataset instance.
            model:   A single checkpoint or a list of checkpoint models.
                     If a list, scores are averaged element-wise.

        Returns:
            np.ndarray[N], dtype float32.
        """
        if model is None:
            raise ValueError(
                "EL2NPruner requires a (partially) trained model. "
                "Run the warm-up phase in score.py first, then pass "
                "the checkpoint(s) here."
            )

        if isinstance(model, list):
            all_scores = np.stack(
                [self._score_once(dataset, m) for m in model], axis=0
            )
            return all_scores.mean(axis=0)

        return self._score_once(dataset, model)
