"""
D² Pruning for bi-temporal change detection .

D² Pruning (Maharana et al., NeurIPS 2024) selects a coreset by combining
per-sample difficulty scores with a k-NN graph diversity penalty so that the
kept samples are both hard AND diverse.  The graph reweighting rule is:

    reweighted(s) = difficulty(s)
                    − beta · Σ_{n ∈ NN(s)} sim(s, n) · difficulty(n)

A high-difficulty sample whose neighbours are equally hard is down-weighted,
favouring isolated hard examples over dense clusters of similar hard samples.

Bi-temporal CD adaptation
-------------------------
We use **change-weighted EL2N** as the difficulty signal (no TC counterfactual
subtraction, i.e. alpha=0) and build the k-NN graph on |T2 − T1| ResNet-18
difference features (same feature space as FD/KCenter).  No stratification is
applied (single global budget), matching the original D² paper's setup.


References:
    D²: Maharana et al., "D2 Pruning: Message Passing for Balancing Diversity
        and Difficulty in Data Pruning", NeurIPS 2024.
        https://github.com/adymaharana/d2pruning
    EL2N: Paul et al., "Deep Learning on a Data Diet", NeurIPS 2021.
          https://arxiv.org/abs/2107.07075
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as tvm
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader

from .base_pruner import BasePruner
from .utils import aggregate_score

try:
    from opencd_setup import opencd_forward_logits
except ImportError:
    opencd_forward_logits = None  # type: ignore[assignment]


_DEFAULT_BIN_EDGES: List[float] = [0.0, 0.01, 0.05, 0.20]


class D2Pruner(BasePruner):
    """
    D² Pruning for bi-temporal change detection.

k

    Requires a warm-up run (same warm-up checkpoints as EL2NPruner / BiTeD2).

    Args:
        keep_ratio:    Fraction of samples to keep (e.g. 0.10 for 10%).
        beta:          D² graph reweighting strength (default 0.5, paper value).
                       Set to 0 to reduce to plain change-weighted EL2N.
        k_neighbors:   k for the k-NN diversity graph (default 10).
        n_checkpoints: Number of warm-up snapshots to average difficulty over.
        aggregation:   Pixel→sample aggregation for EL2N error.
                       One of: \"mean\", \"change_only\", \"change_weighted\" (default).
        batch_size:    DataLoader batch size for scoring and feature extraction.
        num_workers:   DataLoader worker count.
        device:        \"cuda\" or \"cpu\".
        seed:          Random seed.
    """

    name = "d2"

    def __init__(
        self,
        keep_ratio: float,
        alpha: float = 0.0,
        n_checkpoints: int = 5,
        aggregation: str = "change_weighted",
        beta: float = 0.5,
        k_neighbors: int = 10,
        bin_edges: Optional[List[float]] = None,
        batch_size: int = 32,
        num_workers: int = 4,
        device: str = "cuda",
        seed: int = 42,
    ):
        super().__init__(keep_ratio, seed)
        self.alpha        = alpha
        self.n_checkpoints = n_checkpoints
        self.aggregation  = aggregation
        self.beta         = beta
        self.k_neighbors  = k_neighbors
        # None means no stratification; use sentinel to preserve None semantics.
        self.bin_edges    = bin_edges  # None = single global bin
        self.batch_size   = batch_size
        self.num_workers  = num_workers
        self.device       = device
        self._diff_encoder: Optional[torch.nn.Module] = None

    # ──────────────────────────────────────────────────────────────────────────
    # Diff-image feature encoder (shared between feature extraction and graph)
    # ──────────────────────────────────────────────────────────────────────────

    def _get_diff_encoder(self) -> torch.nn.Module:
        """Frozen ImageNet ResNet-18 up to (and including) the avg-pool layer."""
        if self._diff_encoder is None:
            backbone = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
            self._diff_encoder = torch.nn.Sequential(
                *list(backbone.children())[:-1]   # drop FC head; output [B,512,1,1]
            ).to(self.device).eval()
        return self._diff_encoder

    def _extract_diff_features(self, dataset) -> np.ndarray:
        """
        Extract [N, 512] feature vectors from |T2 − T1| difference images.

        Uses first 3 channels of the difference image so ResNet-18 (RGB)
        works on both RGB and multispectral inputs.
        """
        enc    = self._get_diff_encoder()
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
                imgs = batch["img"].to(self.device)          # [B, 2, C, H, W]
                diff = (imgs[:, 1] - imgs[:, 0]).abs()[:, :3]  # [B, 3, H, W]
                f    = enc(diff).squeeze(-1).squeeze(-1)     # [B, 512]
                feats.append(f.cpu().numpy())
        return np.concatenate(feats, axis=0)                 # [N, 512]

    # ──────────────────────────────────────────────────────────────────────────
    # Diversity graph
    # ──────────────────────────────────────────────────────────────────────────

    def _build_knn_graph(
        self, feats: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build a k-NN graph on feature matrix using cosine distance.

        Args:
            feats: [N, D] feature matrix.

        Returns:
            nbr_indices: [N, k] int array — k nearest neighbour indices per sample.
            sims:        [N, k] float array — cosine similarity to each neighbour.
                         Similarity = 1 − cosine_distance ∈ [0, 1].
        """
        k = min(self.k_neighbors, len(feats) - 1)  # guard: k < N
        nn_model = NearestNeighbors(
            n_neighbors=k + 1,   # +1 because sklearn includes the query point itself
            metric="cosine",
            algorithm="auto",
            n_jobs=-1,
        ).fit(feats)
        distances, indices = nn_model.kneighbors(feats)
        # sklearn cosine metric: distance = 1 − cosine_similarity
        sims = (1.0 - distances[:, 1:]).astype(np.float32)   # [N, k], exclude self
        nbr_indices = indices[:, 1:].astype(np.int64)          # [N, k]
        return nbr_indices, sims

    # ──────────────────────────────────────────────────────────────────────────
    # Change-ratio stratification
    # ──────────────────────────────────────────────────────────────────────────

    def _assign_bins(self, ratios: np.ndarray) -> np.ndarray:
        """
        Assign each sample to a change-ratio bin.

        If bin_edges is None, all samples land in bin 0 (no stratification).
        Otherwise uses _DEFAULT_BIN_EDGES (or the custom list passed at init):
            B0: ratio == 0           (pure no-change)
            B1: 0   < ratio ≤ 0.01
            B2: 0.01< ratio ≤ 0.05
            B3: 0.05< ratio ≤ 0.20
            B4: ratio > 0.20

        Args:
            ratios: [N] float array of per-sample change ratios.

        Returns:
            [N] int array of bin assignments.
        """
        if self.bin_edges is None:
            return np.zeros(len(ratios), dtype=np.int32)

        edges = self.bin_edges
        bins  = np.zeros(len(ratios), dtype=np.int32)
        for i, edge in enumerate(edges):
            bins[ratios > edge] = i + 1
        return bins

    def _allocate_budget(
        self, n_keep: int, bins: np.ndarray
    ) -> Dict[int, int]:
        """
        Allocate the keep budget across non-empty bins.

        Strategy:
          1. Floor = n_keep // n_nonempty_bins  (uniform across bins)
          2. Leftover distributed proportionally to bin sizes
          3. Each bin's allocation is capped at its actual size

        Args:
            n_keep: Total samples to keep.
            bins:   [N] int array of bin assignments.

        Returns:
            Dict mapping bin_id → number of samples to take from that bin.
        """
        unique_bins, bin_counts = np.unique(bins, return_counts=True)
        n_bins = len(unique_bins)
        if n_bins == 0:
            return {}

        floor    = n_keep // n_bins
        leftover = n_keep - floor * n_bins

        # Distribute leftover proportionally to bin size
        props     = bin_counts / bin_counts.sum()
        raw_extra = props * leftover
        extra     = np.floor(raw_extra).astype(int)
        remaining = leftover - int(extra.sum())
        if remaining > 0:
            fracs    = raw_extra - extra
            top_idxs = np.argsort(fracs)[::-1][:remaining]
            extra[top_idxs] += 1

        budget: Dict[int, int] = {}
        for i, b in enumerate(unique_bins):
            alloc         = int(floor) + int(extra[i])
            budget[int(b)] = min(alloc, int(bin_counts[i]))

        return budget

    # ──────────────────────────────────────────────────────────────────────────
    # TC-EL2N scoring (dual forward pass per batch)
    # ──────────────────────────────────────────────────────────────────────────

    def _score_once(
        self,
        dataset,
        model: torch.nn.Module,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Single model checkpoint scoring pass.

        For each batch, performs TWO forward passes:
          1. f(T1, T2) vs M  → e_pair   (change-weighted EL2N)

        Also collects change_ratio metadata for stratification.

        Args:
            dataset: BaseCDDataset instance.
            model:   A single Open-CD checkpoint model (nn.Module).

        Returns:
            e_pair:        [N] float32 — pair EL2N score per sample.
            change_ratios: [N] float32 — fraction of changed pixels per sample.
        """
        if opencd_forward_logits is None:
            raise ImportError(
                "opencd_setup is required for BiTeD² scoring. "
                "Ensure the open-cd/ directory is present."
            )

        model.eval()
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=(self.device == "cuda"),
        )

        e_pair_list:   List[float] = []
        ratios_list:   List[float] = []

        with torch.no_grad():
            for batch in loader:
                imgs  = batch["img"].to(self.device)              # [B, 2, C, H, W]
                masks = batch["gt_semantic_seg"].to(self.device)  # [B, 1, H, W]
                ratios_list.extend(batch["change_ratio"].tolist())

                # ── Forward 1: real pair (T1, T2) vs ground-truth mask M ─────
                logits_pair = opencd_forward_logits(model, imgs)  # [B, C, H', W']
                if logits_pair.shape[-2:] != masks.shape[-2:]:
                    logits_pair = F.interpolate(
                        logits_pair, size=masks.shape[-2:],
                        mode="bilinear", align_corners=False,
                    )

                # ── Convert logits to change probabilities ────────────────────
                if logits_pair.shape[1] == 1:
                    # Binary (single-channel sigmoid)
                    probs_pair   = torch.sigmoid(logits_pair.squeeze(1))    # [B,H,W]
                else:
                    # Multi-class (2-class softmax, index 1 = "change")
                    probs_pair   = torch.softmax(logits_pair, dim=1)[:, 1]

                target = masks.squeeze(1).float()   # [B, H, W]

                for i in range(imgs.size(0)):
                    # e_pair: change-weighted pixel error for the real pair
                    px_err_pair = (probs_pair[i] - target[i]).pow(2)  # [H,W]
                    e_pair_list.append(
                        aggregate_score(px_err_pair, target[i].bool(), self.aggregation)
                    )

        return (
            np.array(e_pair_list,   dtype=np.float32),
            np.array(ratios_list,   dtype=np.float32),
        )

    def _compute_tc_scores(
        self,
        dataset,
        model: Union[torch.nn.Module, List[torch.nn.Module]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute TC-EL2N importance scores and collect change ratios.

        Scores are averaged across multiple checkpoint snapshots when a list
        is provided (identical interface to EL2NPruner).

        Args:
            dataset: BaseCDDataset instance.
            model:   Single checkpoint or list of checkpoints.

        Returns:
            tc:      [N] float32 — Temporal-Counterfactual EL2N scores.
            ratios:  [N] float32 — change_ratio per sample (for stratification).
        """
        if isinstance(model, list):
            all_e_pair:   List[np.ndarray] = []
            ratios = None
            for m in model:
                ep, r = self._score_once(dataset, m)
                all_e_pair.append(ep)
                if ratios is None:
                    ratios = r                      # metadata — same across ckpts
            e_pair   = np.stack(all_e_pair).mean(axis=0)
        else:
            e_pair, ratios = self._score_once(dataset, model)

        tc = e_pair
        return tc, ratios   # type: ignore[return-value]

    # ──────────────────────────────────────────────────────────────────────────
    # BasePruner interface
    # ──────────────────────────────────────────────────────────────────────────

    def score_samples(
        self,
        dataset,
        model: Union[torch.nn.Module, List[torch.nn.Module], None] = None,
    ) -> np.ndarray:
        """
        Return TC-EL2N importance scores [N].

        Exposed for compatibility with BasePruner.select; the full BiTeD²
        pipeline (with graph reweighting and stratification) runs via select().

        Args:
            dataset: BaseCDDataset instance.
            model:   Single checkpoint or list of checkpoints (required).
        """
        if model is None:
            raise ValueError(
                "D2Pruner requires warm-up checkpoints. "
                "Pass model=<list of checkpoint nn.Modules> or call "
                "run_experiment.py which handles the warm-up phase automatically."
            )
        tc, _ = self._compute_tc_scores(dataset, model)
        return tc

    def select(
        self,
        dataset,
        model: Union[torch.nn.Module, List[torch.nn.Module], None] = None,
    ) -> np.ndarray:
        """
        Full D² selection pipeline.

        Steps:
            1. Compute TC-EL2N scores (dual forward pass over warm-up checkpoints).
            2. Build k-NN graph on |T2-T1| diff features; D²-reweight TC scores.
            3. Assign samples to change-ratio bins; allocate per-bin budget.
            4. Within each bin, select top-k by reweighted score.

        Args:
            dataset: BaseCDDataset instance.
            model:   Single checkpoint or list of checkpoints (warm-up snapshots).

        Returns:
            np.ndarray[int] of selected sample indices (length ≈ keep_ratio × N).
        """
        if model is None:
            raise ValueError(
                "D2Pruner requires warm-up checkpoints. "
                "Run the warm-up phase first (score.py) and pass the "
                "checkpoint list returned by run_warmup()."
            )

        N = len(dataset)
        n_keep = max(1, int(np.ceil(self.keep_ratio * N)))

        # ── 1. TC-EL2N scores ────────────────────────────────────────────────
        tc, ratios = self._compute_tc_scores(dataset, model)

        # ── 2. Diversity graph reweighting ───────────────────────────────────
        if self.beta > 0.0 and N > self.k_neighbors + 1:
            feats                = self._extract_diff_features(dataset)  # [N,512]
            nbr_indices, sims    = self._build_knn_graph(feats)          # [N,k], [N,k]
            neighbour_tc         = tc[nbr_indices]                       # [N,k]
            reweighted: np.ndarray = tc - self.beta * (sims * neighbour_tc).sum(axis=1)
        else:
            reweighted = tc

        # ── 3. Change-ratio stratification ───────────────────────────────────
        bins   = self._assign_bins(ratios)                       # [N]
        budget = self._allocate_budget(n_keep, bins)             # bin_id → count

        # ── 4. Per-bin greedy top-k selection ────────────────────────────────
        selected: List[int] = []
        for b, k_b in budget.items():
            if k_b <= 0:
                continue
            idx_b = np.where(bins == b)[0]
            if len(idx_b) == 0:
                continue
            # Descending sort by reweighted score; take top k_b
            order = np.argsort(-reweighted[idx_b])
            selected.extend(idx_b[order[:k_b]].tolist())

        return np.array(selected, dtype=np.int64)
