"""
Random coreset selection — the mandatory baseline.

Any pruning method that does not outperform random selection at a given
keep ratio provides no useful data efficiency gain.

Reference: standard baseline in Paul et al. 2021 (NeurIPS), Sorscher et al. 2022 (NeurIPS).
"""

import numpy as np

from .base_pruner import BasePruner


class RandomPruner(BasePruner):
    """
    Uniform random subset selection. No model or feature extraction required.

    Assigns each sample an i.i.d. Uniform[0, 1] score and keeps the top-k.
    The result is equivalent to sampling without replacement.

    Args:
        keep_ratio: Fraction of samples to retain.
        seed:       Random seed for reproducibility.
    """

    name = "random"

    def score_samples(self, dataset, model=None) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        return rng.random(len(dataset)).astype(np.float32)
