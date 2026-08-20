"""
Label Diversity (LD) coreset selection for bi-temporal change detection.

Adaptation of Nogueira et al. 2026 (IEEE Access) for binary CD:
  Original: k-means on the multi-class label frequency histogram; select
            the sample closest to each cluster centroid.
  Ours:     For binary masks, the class frequency histogram collapses to a
            single scalar (change_ratio), making naive k-means equivalent
            to quantile binning.  We recover diversity by using a *spatial*
            change density histogram: divide the 512×512 mask into a G×G
            grid of cells and record the mean change density per cell.
            This G²-dim descriptor captures *where* and *how* change is
            distributed (edge vs. interior, linear corridor vs. diffuse
            fire scar, etc.) rather than just how much change exists overall.

Spatial histogram (G=4 example):
    ┌───┬───┬───┬───┐
    │0.0│0.0│0.1│0.0│   Each cell = 128×128 px
    ├───┼───┼───┼───┤   Value = mean(mask) inside the cell
    │0.0│0.7│0.9│0.3│
    ├───┼───┼───┼───┤   → flatten → 16-dim label feature vector
    │0.0│0.4│0.8│0.1│
    ├───┼───┼───┼───┤
    │0.0│0.0│0.0│0.0│
    └───┴───┴───┴───┘

k-means clusters patches with similar spatial change *patterns*; one
representative per cluster is kept, ensuring the coreset covers logging
along edges, interior clearcuts, linear corridors, diffuse low-intensity
change — all types the model needs to generalise over.

No images or training required. Only change masks are read.

References:
    Nogueira et al., "Core-Set Selection for Data-efficient Land Cover
    Segmentation", IEEE Access 2026. https://arxiv.org/abs/2505.01225

    Code (FA, FD, LA, LD):
        https://github.com/microsoft/data-centric-satellite-segmentation
"""

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import DataLoader

from .base_pruner import BasePruner


class LDPruner(BasePruner):
    """
    Label Diversity (LD) coreset selection for bi-temporal change detection.

    Computes a G×G spatial change density histogram per mask and runs
    MiniBatchKMeans in that G²-dimensional space.  One sample per cluster
    (the one nearest the centroid) is selected for the coreset.

    Args:
        keep_ratio:  Fraction of samples to keep (= n_clusters / N).
        grid_size:   G — number of cells per side of the spatial grid.
                     Default 8 → 64-dim feature.  Larger G captures finer
                     spatial patterns but increases clustering cost.
        batch_size:  DataLoader batch size for mask loading.
        n_init:      MiniBatchKMeans n_init (default 10).
        num_workers: DataLoader workers.
        seed:        Random seed for k-means initialisation.
    """

    name = "ld"

    def __init__(
        self,
        keep_ratio: float,
        grid_size: int = 8,
        batch_size: int = 256,
        n_init: int = 10,
        num_workers: int = 4,
        seed: int = 42,
        **unused_kwargs,
    ):
        super().__init__(keep_ratio, seed)
        self.grid_size   = grid_size
        self.batch_size  = batch_size
        self.n_init      = n_init
        self.num_workers = num_workers

    def _spatial_histogram(self, masks: torch.Tensor) -> np.ndarray:
        """
        Compute spatial change density histogram for a batch of masks.

        Divides each mask into a grid_size×grid_size grid of non-overlapping
        cells and records the mean change density (fraction of 1-pixels) in
        each cell.  Cells that don't perfectly tile the mask are truncated
        (floor division of H and W).

        Args:
            masks: Tensor[B, 1, H, W] — binary change masks (0/1, long).
        Returns:
            np.ndarray[B, G*G] — spatial histogram feature per sample.
        """
        B, _, H, W = masks.shape
        G      = self.grid_size
        cell_h = H // G
        cell_w = W // G

        feats  = np.zeros((B, G * G), dtype=np.float32)
        masks_f = masks.squeeze(1).float().numpy()   # [B, H, W]

        for i in range(G):
            for j in range(G):
                cell = masks_f[
                    :,
                    i * cell_h : (i + 1) * cell_h,
                    j * cell_w : (j + 1) * cell_w,
                ]                                    # [B, cell_h, cell_w]
                feats[:, i * G + j] = cell.mean(axis=(1, 2))

        return feats

    def _extract_label_features(self, dataset) -> np.ndarray:
        """
        Collect spatial change histograms for all samples in the dataset.

        Only "gt_semantic_seg" is consumed from each batch dict — images
        are not loaded by this method.

        Returns:
            np.ndarray[N, G*G], dtype float32.
        """
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
        all_feats = []
        for batch in loader:
            masks = batch["gt_semantic_seg"].cpu()   # [B, 1, H, W]
            all_feats.append(self._spatial_histogram(masks))

        return np.concatenate(all_feats, axis=0)     # [N, G*G]

    def score_samples(self, dataset, model=None) -> np.ndarray:
        """LD selection is via clustering — scores are unused."""
        return np.zeros(len(dataset), dtype=np.float32)

    def select(self, dataset, model=None) -> np.ndarray:
        """
        Cluster spatial change histograms into n_keep groups; return the
        index of the sample closest to each cluster centroid.

        MiniBatchKMeans is used for memory efficiency with large datasets.
        Empty clusters (can occur at very low keep ratios) are silently
        skipped, so the returned array may have fewer than n_keep elements
        in degenerate cases.

        Returns:
            np.ndarray of selected sample indices (length ≤ n_keep).
        """
        feats  = self._extract_label_features(dataset)     # [N, G*G]
        n_keep = max(1, int(np.ceil(self.keep_ratio * len(feats))))

        km = MiniBatchKMeans(
            n_clusters=n_keep,
            random_state=self.seed,
            n_init=self.n_init,
            batch_size=min(1024, len(feats)),
        )
        labels = km.fit_predict(feats)                     # [N]

        selected = []
        for c in range(n_keep):
            members = np.where(labels == c)[0]
            if len(members) == 0:
                continue   # empty cluster — skip
            centroid = km.cluster_centers_[c]              # [G*G]
            dists    = np.linalg.norm(feats[members] - centroid, axis=1)
            selected.append(members[int(np.argmin(dists))])

        return np.array(selected)
