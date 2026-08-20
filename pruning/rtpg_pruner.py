"""
RTPG / DCA: Descriptor-Calibrated Adaptive pruning

Two variants:

1. FDCPrunePruner
   Randomly sample oversample_factor*k candidates and iteratively prune
   until only k remain.

2. FDCGrowPruner
   Randomly initialise with init_fraction*k samples and greedily add
   until k remain.

Signals (I3 + L1 + F1 + F4):
    I3  Image diversity      — min pairwise L2 distance in pixel-space
                               (pre-image flattened to a vector)
    L1  Change ratio         — proximity to full-dataset mean change ratio;
                               score = –|cr_i – mu_cr|, so typical samples
                               score high and outliers score low
    F1  Feature diversity    — min pairwise cosine distance in feature-space
                               (ResNet-18 pre/post features)
    F4  Label–feat           — per-sample cosine distance pre↔post feature
                               (proxy for the subset-level Pearson correlation)

Coefficients are dataset-specific (supplied at construction time).
Two pre-set coefficient sets are registered:

    dca-p-levir  / dca-g-levir   LEVIR-CD (random-forest weights)
    dca-p-redd   / dca-g-redd    REDDPlus  (random-forest weights)

Ablation variants (single signal only) are also registered:

    dca-p-i3 / dca-g-i3   — I3 only
    dca-p-l1 / dca-g-l1   — L1 only
    dca-p-f1 / dca-g-f1   — F1 only
    dca-p-f4 / dca-g-f4   — F4 only

No CD model required.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as tvm
from tqdm import tqdm
import traceback
from torch.utils.data import DataLoader

from .base_pruner import BasePruner


# ── Coefficient presets (random-forest regression weights) ────────────────────

COEF_LEVIR = {
    "alpha": 0.47916,   # I3  image_diversity
    "beta":  0.74968,   # L1  change_ratio
    "gamma": 0.01183,   # F1  feature_diversity
    "delta": 0.00334,   # F4  label_feat_consistency
}

COEF_REDD = {
    "alpha": 0.00549,   # I3  image_diversity
    "beta":  1.78127,   # L1  change_ratio
    "gamma": 0.01511,   # F1  feature_diversity
    "delta": 0.00691,   # F4  label_feat_consistency
}


# ── Normalisation helper ───────────────────────────────────────────────────────

def _minmax_norm(values: np.ndarray) -> np.ndarray:
    vmin = float(values.min())
    vmax = float(values.max())
    if vmax - vmin < 1e-8:
        return np.full_like(values, 0.5, dtype=np.float32)
    return ((values - vmin) / (vmax - vmin)).astype(np.float32)


def _batched_min_l2_dist(
    queries: np.ndarray,
    targets: np.ndarray,
    *,
    row_batch: int = 32,
    col_batch: int = 256,
    query_ids: np.ndarray | None = None,
    target_ids: np.ndarray | None = None,
    exclude_self: bool = False,
) -> np.ndarray:
    """
    Per-query minimum L2 distance to any target row.

    Uses ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x·y so peak memory is
    O(row_batch * col_batch), not O(P * M * V).
    """
    queries = queries.astype(np.float32, copy=False)
    targets = targets.astype(np.float32, copy=False)
    P = queries.shape[0]
    M = targets.shape[0]
    q_norm = np.einsum("ij,ij->i", queries, queries, dtype=np.float32)
    t_norm = np.einsum("ij,ij->i", targets, targets, dtype=np.float32)
    out = np.full(P, np.inf, dtype=np.float32)

    for i0 in range(0, P, row_batch):
        i1 = min(i0 + row_batch, P)
        rows = queries[i0:i1]
        row_min = np.full(i1 - i0, np.inf, dtype=np.float32)

        for j0 in range(0, M, col_batch):
            j1 = min(j0 + col_batch, M)
            cols = targets[j0:j1]

            sq = q_norm[i0:i1, None] + t_norm[j0:j1][None, :] - 2.0 * (rows @ cols.T)
            np.maximum(sq, 0.0, out=sq)
            dist = np.sqrt(sq, dtype=np.float32)

            if exclude_self and query_ids is not None and target_ids is not None:
                same = query_ids[i0:i1, None] == target_ids[j0:j1][None, :]
                dist[same] = np.inf

            row_min = np.minimum(row_min, dist.min(axis=1))

        out[i0:i1] = row_min

    return out


# ── Shared base ───────────────────────────────────────────────────────────────

class _DCABase(BasePruner):
    """
    Shared precomputation for DCA pruners.

    Precomputes for every sample:
        pre_vecs       [N, H*W*3]   flattened pre-image (uint8 → float32)
        change_ratios  [N]
        pre_feats      [N, D]       ResNet-18 features for pre-image
        post_feats     [N, D]       ResNet-18 features for post-image
        f4_per_sample  [N]          cosine dist(pre_feat, post_feat) per sample
    """

    def __init__(
        self,
        keep_ratio: float,
        alpha: float = 1.0,   # I3  image diversity
        beta:  float = 1.0,   # L1  change ratio
        gamma: float = 1.0,   # F1  feature diversity
        delta: float = 1.0,   # F4  label–feat consistency proxy
        use_i3: bool = True,
        use_l1: bool = True,
        use_f1: bool = True,
        use_f4: bool = True,
        stratified_init: bool = False,
        init_n_bins: int = 10,
        batch_size: int = 64,
        device: str = "cuda",
        num_workers: int = 4,
        seed: int = 42,
    ):
        super().__init__(keep_ratio, seed)

        self.alpha = float(alpha) if use_i3 else 0.0
        self.beta  = float(beta)  if use_l1 else 0.0
        self.gamma = float(gamma) if use_f1 else 0.0
        self.delta = float(delta) if use_f4 else 0.0

        self.stratified_init = bool(stratified_init)
        self.init_n_bins     = int(init_n_bins)

        self.batch_size  = batch_size
        self.device      = device
        self.num_workers = num_workers

        self._encoder = None

    # ------------------------------------------------------------------
    def _get_encoder(self):
        if self._encoder is None:
            backbone = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
            self._encoder = (
                torch.nn.Sequential(*list(backbone.children())[:-1])
                .to(self.device)
                .eval()
            )
            for p in self._encoder.parameters():
                p.requires_grad_(False)
        return self._encoder

    # ------------------------------------------------------------------
    def _precompute(self, dataset) -> dict:
        """
        Returns a dict with keys:
            pre_vecs       np.ndarray  [N, H*W*3]  float32
            change_ratios  np.ndarray  [N]          float32
            pre_feats      np.ndarray  [N, D]       float32
            post_feats     np.ndarray  [N, D]       float32
            f4_per_sample  np.ndarray  [N]          float32
        """
        enc = self._get_encoder()

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=(self.device == "cuda"),
        )

        pre_vec_list  = []   # flattened uint8 pre-images
        pre_feat_list = []
        post_feat_list = []
        cr_list       = []

        with torch.no_grad():
            for batch in loader:
                imgs = batch["img"].to(self.device)  # [B, 2, C, H, W]

                pre_imgs_t  = imgs[:, 0, :3]          # [B, 3, H, W]
                post_imgs_t = imgs[:, 1, :3]           # [B, 3, H, W]

                # ── I3: flattened pre-image vectors (pixel-space) ──────────
                # Normalise to [0,1] before flattening so large-H/W images
                # don't dominate by magnitude; keep float32.
                pre_flat = (
                    pre_imgs_t.cpu().float()
                    .view(pre_imgs_t.shape[0], -1)
                    .numpy()
                )
                pre_vec_list.append(pre_flat)

                # ── F1 / F4: encoder features ─────────────────────────────
                pre_f  = enc(pre_imgs_t ).squeeze(-1).squeeze(-1)  # [B, D]
                post_f = enc(post_imgs_t).squeeze(-1).squeeze(-1)  # [B, D]

                pre_feat_list.append(pre_f.cpu().numpy())
                post_feat_list.append(post_f.cpu().numpy())

                # ── L1: change ratio ──────────────────────────────────────
                cr_list.append(
                    batch["change_ratio"].numpy().reshape(-1)
                )

        pre_vecs      = np.concatenate(pre_vec_list,   axis=0).astype(np.float32)
        pre_feats     = np.concatenate(pre_feat_list,  axis=0).astype(np.float32)
        post_feats    = np.concatenate(post_feat_list, axis=0).astype(np.float32)
        change_ratios = np.concatenate(cr_list,        axis=0).astype(np.float32)
        mu_cr         = float(change_ratios.mean())

        # F4 proxy: per-sample cosine dist(pre_feat, post_feat)
        pre_t  = torch.from_numpy(pre_feats)
        post_t = torch.from_numpy(post_feats)
        pre_n  = F.normalize(pre_t,  dim=-1)
        post_n = F.normalize(post_t, dim=-1)
        f4_per_sample = (1.0 - (pre_n * post_n).sum(dim=-1)).numpy().astype(np.float32)

        print(
            f"[DCA] N={len(change_ratios)} "
            f"mu_cr={mu_cr:.4f} "
            f"mean_f4={f4_per_sample.mean():.4f}"
        )

        return {
            "pre_vecs":      pre_vecs,
            "change_ratios": change_ratios,
            "mu_cr":         mu_cr,
            "pre_feats":     pre_feats,
            "post_feats":    post_feats,
            "f4_per_sample": f4_per_sample,
        }

    # ------------------------------------------------------------------
    def _score_pool(
        self,
        pool_idx: np.ndarray,
        cache: dict,
        sel_idx: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Compute DCA scores for every index in ``pool_idx``.

        If ``sel_idx`` is None, pairwise distances are computed within
        ``pool_idx`` itself (prune mode).  Otherwise distances are computed
        between ``pool_idx`` (candidates) and ``sel_idx`` (current selection)
        in grow mode.

        Returns:
            scores: [len(pool_idx)] float32
        """
        # ── I3: min L2 distance in pixel-space ────────────────────────────
        # Batched matmul blocks; peak memory O(row_batch * col_batch), not O(P*M*V).
        if self.alpha > 0.0:
            pv_pool = cache["pre_vecs"][pool_idx]          # [P, V]
            if sel_idx is None:
                i3_vals = _batched_min_l2_dist(
                    pv_pool,
                    pv_pool,
                    query_ids=pool_idx,
                    target_ids=pool_idx,
                    exclude_self=True,
                )
            else:
                pv_sel = cache["pre_vecs"][sel_idx]        # [S, V]
                i3_vals = _batched_min_l2_dist(pv_pool, pv_sel)
            i3_n = _minmax_norm(i3_vals)
        else:
            i3_n = np.zeros(len(pool_idx), dtype=np.float32)

        # ── L1: proximity to full-dataset mean change ratio ───────────────
        # Samples close to mu_cr score high; outliers score low.
        if self.beta > 0.0:
            l1_n = 1-np.abs(cache["change_ratios"][pool_idx] - cache["mu_cr"])
        else:
            l1_n = np.zeros(len(pool_idx), dtype=np.float32)

        # ── F1: min cosine distance in feature-space ──────────────────────
        if self.gamma > 0.0:
            pf_pool = torch.from_numpy(cache["pre_feats"][pool_idx])   # [P,D]
            qf_pool = torch.from_numpy(cache["post_feats"][pool_idx])  # [P,D]
            # stack pre+post into [2P, D] for each pool member
            feats_pool = torch.cat([pf_pool, qf_pool], dim=0)          # [2P,D]

            if sel_idx is None:
                # prune: pairwise within pool (2P × 2P)
                fn = F.normalize(feats_pool, dim=-1)
                sim = fn @ fn.t()                                       # [2P,2P]
                dist = (1.0 - sim).clamp(0.0).cpu().numpy().astype(np.float32)
                P = len(pool_idx)
                # For each pool element p, find min dist across all others
                # We interleave: pre[p]=row p, post[p]=row P+p
                f1_vals = np.empty(P, dtype=np.float32)
                for p in range(P):
                    rows = [p, P + p]
                    # all columns except self
                    all_cols = [c for c in range(2 * P) if c not in rows]
                    if all_cols:
                        f1_vals[p] = dist[np.ix_(rows, all_cols)].min()
                    else:
                        f1_vals[p] = 0.0
            else:
                # grow: distance from candidate features to selection features
                pf_sel = torch.from_numpy(cache["pre_feats"][sel_idx])   # [S,D]
                qf_sel = torch.from_numpy(cache["post_feats"][sel_idx])  # [S,D]
                feats_sel = torch.cat([pf_sel, qf_sel], dim=0)           # [2S,D]

                fp = F.normalize(feats_pool, dim=-1)   # [2P,D]
                fs = F.normalize(feats_sel,  dim=-1)   # [2S,D]
                sim  = fp @ fs.t()                     # [2P,2S]
                dist = (1.0 - sim).clamp(0.0).cpu().numpy().astype(np.float32)
                P = len(pool_idx)
                f1_vals = np.empty(P, dtype=np.float32)
                for p in range(P):
                    rows = [p, P + p]
                    f1_vals[p] = dist[rows, :].min()

            f1_n = _minmax_norm(f1_vals)
        else:
            f1_n = np.zeros(len(pool_idx), dtype=np.float32)

        # ── F4 proxy: per-sample cosine dist pre↔post feat ────────────────
        if self.delta > 0.0:
            f4_n = _minmax_norm(cache["f4_per_sample"][pool_idx])
        else:
            f4_n = np.zeros(len(pool_idx), dtype=np.float32)

        # ── Combine ───────────────────────────────────────────────────────
        scores = (
            self.alpha * i3_n
            + self.beta  * l1_n
            + self.gamma * f1_n
            + self.delta * f4_n
        )
        return scores

    def _stratified_sample(
        self,
        change_ratios: np.ndarray,
        n_select: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Sample ``n_select`` indices stratified by change-ratio bins so the
        initial pool mirrors the full-dataset population distribution.
        """
        n = len(change_ratios)
        n_select = min(int(n_select), n)
        if n_select <= 0:
            return np.array([], dtype=np.int64)

        cr_min = float(change_ratios.min())
        cr_max = float(change_ratios.max())
        if cr_max - cr_min < 1e-8:
            return rng.choice(n, size=n_select, replace=False)

        bin_edges = np.linspace(cr_min, cr_max + 1e-8, self.init_n_bins + 1)
        bin_labels = np.digitize(change_ratios, bin_edges[1:])

        unique_bins, bin_counts = np.unique(bin_labels, return_counts=True)
        props = bin_counts.astype(np.float64) / bin_counts.sum()
        raw_alloc = props * n_select
        alloc = np.floor(raw_alloc).astype(int)
        remaining = n_select - int(alloc.sum())
        if remaining > 0:
            fracs = raw_alloc - alloc
            for idx in np.argsort(fracs)[::-1][:remaining]:
                alloc[idx] += 1

        selected: list[int] = []
        for i, b in enumerate(unique_bins):
            k = min(int(alloc[i]), int(bin_counts[i]))
            if k <= 0:
                continue
            members = np.where(bin_labels == b)[0]
            selected.extend(rng.choice(members, size=k, replace=False).tolist())

        if len(selected) < n_select:
            mask = np.ones(n, dtype=bool)
            if selected:
                mask[np.asarray(selected, dtype=np.int64)] = False
            rest = np.where(mask)[0]
            need = n_select - len(selected)
            if len(rest) >= need:
                selected.extend(rng.choice(rest, size=need, replace=False).tolist())
            else:
                selected.extend(rest.tolist())

        return np.asarray(selected[:n_select], dtype=np.int64)

    # BasePruner protocol: not used (we override select), but required.
    def score_samples(self, dataset, model=None) -> np.ndarray:
        return np.zeros(len(dataset), dtype=np.float32)


# ============================================================
# DCA-PRUNE
# ============================================================


class FDCPrunePruner(_DCABase):
    """
    DCA-Prune: Random → oversample → iterative worst-removal.

    Randomly sample oversample_factor×k candidates.
    Iteratively remove the sample with the lowest DCA score until k remain.
    """

    name = "dca_prune"

    def __init__(
        self,
        keep_ratio: float,
        oversample_factor: float = 2.0,
        alpha: float = 1.0,
        beta:  float = 1.0,
        gamma: float = 1.0,
        delta: float = 1.0,
        use_i3: bool = True,
        use_l1: bool = True,
        use_f1: bool = True,
        use_f4: bool = True,
        stratified_init: bool = False,
        init_n_bins: int = 10,
        batch_size: int = 64,
        device: str = "cuda",
        num_workers: int = 4,
        seed: int = 42,
    ):
        super().__init__(
            keep_ratio=keep_ratio,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            delta=delta,
            use_i3=use_i3,
            use_l1=use_l1,
            use_f1=use_f1,
            use_f4=use_f4,
            stratified_init=stratified_init,
            init_n_bins=init_n_bins,
            batch_size=batch_size,
            device=device,
            num_workers=num_workers,
            seed=seed,
        )
        self.oversample_factor = oversample_factor

    def select(self, dataset, model=None) -> np.ndarray:

        rng = np.random.default_rng(self.seed)
        n   = len(dataset)

        n_keep    = max(1, int(np.ceil(self.keep_ratio * n)))
        pool_size = min(n, max(n_keep, int(np.ceil(self.oversample_factor * n_keep))))

        print(f"[DCAPrune] k={n_keep}, pool={pool_size}")

        cache = self._precompute(dataset)

        if self.stratified_init:
            pool = self._stratified_sample(cache["change_ratios"], pool_size, rng)
        else:
            pool = rng.choice(n, size=pool_size, replace=False)

        while len(pool) > n_keep:
            scores      = self._score_pool(pool, cache, sel_idx=None)
            worst_local = int(np.argmin(scores))
            pool        = np.delete(pool, worst_local)

        return np.array(pool, dtype=np.int64)


# ============================================================
# DCA-GROW
# ============================================================


class FDCGrowPruner(_DCABase):
    """
    DCA-Grow: Random seed subset + greedy growth.

    Start from init_fraction×k random samples.
    Greedily add the sample that maximises the DCA score until k remain.
    """

    name = "dca_grow"

    def __init__(
        self,
        keep_ratio: float,
        init_fraction: float = 0.5,
        alpha: float = 1.0,
        beta:  float = 1.0,
        gamma: float = 1.0,
        delta: float = 1.0,
        use_i3: bool = True,
        use_l1: bool = True,
        use_f1: bool = True,
        use_f4: bool = True,
        stratified_init: bool = False,
        init_n_bins: int = 10,
        batch_size: int = 64,
        device: str = "cuda",
        num_workers: int = 4,
        seed: int = 42,
    ):
        super().__init__(
            keep_ratio=keep_ratio,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            delta=delta,
            use_i3=use_i3,
            use_l1=use_l1,
            use_f1=use_f1,
            use_f4=use_f4,
            stratified_init=stratified_init,
            init_n_bins=init_n_bins,
            batch_size=batch_size,
            device=device,
            num_workers=num_workers,
            seed=seed,
        )
        self.init_fraction = init_fraction

    def select(self, dataset, model=None) -> np.ndarray:

        rng = np.random.default_rng(self.seed)
        n   = len(dataset)

        n_keep = max(1, int(np.ceil(self.keep_ratio * n)))
        n_init = max(1, int(np.ceil(self.init_fraction * n_keep)))

        print(f"[DCAGrow] k={n_keep}, init={n_init}")

        cache = self._precompute(dataset)

        if self.stratified_init:
            init_idx = self._stratified_sample(cache["change_ratios"], n_init, rng)
        else:
            init_idx = rng.choice(n, size=n_init, replace=False)
        selected      = list(init_idx)
        selected_mask = np.zeros(n, dtype=bool)
        selected_mask[selected] = True

        while len(selected) < n_keep:
            candidates = np.where(~selected_mask)[0]
            if len(candidates) == 0:
                break

            sel_idx = np.asarray(selected, dtype=np.int64)
            scores  = self._score_pool(candidates, cache, sel_idx=sel_idx)

            best_local = int(np.argmax(scores))
            best_idx   = int(candidates[best_local])

            selected.append(best_idx)
            selected_mask[best_idx] = True

        return np.array(selected, dtype=np.int64)
