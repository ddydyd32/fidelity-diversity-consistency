"""
descriptors.py — Per-sample descriptor primitives shared between
step2_descriptors.py and pruning.

Each per-sample descriptor function accepts a ``SampleData`` dict plus optional
context tensors, and returns a single ``float`` for that one sample.

Multi-sample helpers (I3, F1, F4, X1, X2) also live here; they accept
pre-aggregated arrays and return a single float for the entire subset.

New descriptor list (L1–L3, I1–I3, F1–F6, X1–X2 = 14 total):

  Label-space (L):
    L1  Change Ratio                per-sample → mean over subset
    L2  Morphological Complexity    per-sample → mean over subset
    L3  Connected Component Density per-sample → mean over subset

  Image-space (I):
    I1  Mean Absolute Difference    per-sample → mean over subset
    I2  Difference Image Entropy    per-sample → mean over subset
    I3  Intra-Set Image Diversity   multi-sample (pairwise L2 among pre-images)

  Feature-space (F):
    F1  Intra-Set Feature Diversity  multi-sample (pairwise cosine, all 2N vecs)
    F2  Pre/Post Feature Distance    per-sample → mean over subset
    F3  Distance to Dataset Centroid per-sample → mean over subset (pre-feat only)
    F4  Label-Feature Consistency    multi-sample (Pearson corr)
    F5  Distance to Centroid-Diff    per-sample → mean over subset
    F6  Maximum Mean Discrepancy     multi-sample (RBF-kernel MMD vs full set)

  Cross-space (X):
    X1  Mask-Difference Calibration      multi-sample (Spearman corr)
    X2  Coreset Compression Fidelity     multi-sample (KL divergence)

SampleData keys
---------------
pre_img      : np.ndarray  [H, W, 3] uint8
post_img     : np.ndarray  [H, W, 3] uint8
mask         : np.ndarray  [H, W]    uint8
change_ratio : float
pre_feat     : torch.Tensor  [d]
post_feat    : torch.Tensor  [d]
diff_feat    : torch.Tensor  [d]  = |pre_feat − post_feat|

Not all keys are required by every function; each docstring states what it uses.
"""

from __future__ import annotations

import warnings
import numpy as np
import torch
import torch.nn.functional as F_
from typing import TypedDict


class SampleData(TypedDict, total=False):
    """Typed dict for one processed change-detection sample."""
    pre_img:      np.ndarray    # [H, W, 3] uint8
    post_img:     np.ndarray    # [H, W, 3] uint8
    mask:         np.ndarray    # [H, W] uint8
    change_ratio: float
    pre_feat:     torch.Tensor  # [d]
    post_feat:    torch.Tensor  # [d]
    diff_feat:    torch.Tensor  # [d] = |pre_feat − post_feat|


# ── Internal helper ───────────────────────────────────────────────────────────

def _cosine_dist_1d(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine distance between two vectors, robustly handling any input rank."""
    return float(1.0 - F_.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1), dim=1).item())


# ── Per-sample label-space descriptors ───────────────────────────────────────

def L1(sample: SampleData) -> float:
    """L1: Change ratio for this sample.  r = sum(M) / (H*W).  Uses: ``change_ratio``."""
    return float(sample["change_ratio"])


def L2(sample: SampleData) -> float:
    """
    L2: Morphological Complexity — mean isoperimetric quotient per connected
    component in this sample.

    IQ = perimeter² / (4π × area).  Returns 0.0 if no valid CCs found.
    Uses: ``mask``.
    """
    try:
        from skimage.measure import label as sk_label, regionprops
    except ImportError:
        warnings.warn("scikit-image not installed; L2 returns NaN.")
        return float("nan")

    m = sample["mask"]
    labeled = sk_label(m, connectivity=2)
    iq_values = []
    for prop in regionprops(labeled):
        if prop.area < 4:
            continue
        perim = prop.perimeter
        if perim < 1e-8:
            continue
        iq_values.append((perim ** 2) / (4 * np.pi * prop.area))
    return float(np.mean(iq_values)) if iq_values else 0.0


def L3(sample: SampleData) -> float:
    """
    L3: Connected Component Density = n_components / sum(changed pixels) for
    this sample.

    Returns 0.0 if the mask has no foreground pixels.
    Uses: ``mask``.
    """
    try:
        from skimage.measure import label as sk_label
    except ImportError:
        warnings.warn("scikit-image not installed; L3 returns NaN.")
        return float("nan")

    m = sample["mask"]
    n_pixels = m.sum()
    if n_pixels < 1:
        return 0.0
    labeled = sk_label(m, connectivity=2)
    n_cc = int(labeled.max())
    return float(n_cc) / float(n_pixels)


# ── Per-sample image-space descriptors ───────────────────────────────────────

def I1(sample: SampleData) -> float:
    """
    I1: L1 norm of (pre − post) normalised by spatial size, i.e.
    sum(|pre − post|) / (H * W).

    Uses: ``pre_img``, ``post_img``.
    """
    diff = np.abs(
        sample["pre_img"].astype(np.float32)
        - sample["post_img"].astype(np.float32)
    )
    H, W = diff.shape[:2]
    return float(diff.sum() / (H * W))


def I2(sample: SampleData, n_bins: int = 256) -> float:
    """
    I2: Shannon entropy of the |pre − post| histogram for this sample.

    Uses: ``pre_img``, ``post_img``.
    """
    diff_flat = np.abs(
        sample["pre_img"].astype(np.float32)
        - sample["post_img"].astype(np.float32)
    ).flatten()
    counts, _ = np.histogram(diff_flat, bins=n_bins, range=(0, 255))
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return float(-np.sum(p * np.log(p + 1e-12)))


# ── Per-sample feature-space descriptors ─────────────────────────────────────

def F2(sample: SampleData) -> float:
    """
    F2: Cosine distance between pre and post feature vectors for this sample.

    Uses: ``pre_feat``, ``post_feat``.
    """
    return _cosine_dist_1d(sample["pre_feat"], sample["post_feat"])


def F3(sample: SampleData, centroid: torch.Tensor) -> float:
    """
    F3: Cosine distance from this sample's pre-image feature vector to the
    full-dataset feature centroid.

    Averaging per-sample values over a subset gives the subset's mean distance
    to the dataset centroid (pre-images only).

    Uses: ``pre_feat``.
    """
    return _cosine_dist_1d(sample["pre_feat"], centroid)


def F5(sample: SampleData, centroid_diff: torch.Tensor) -> float:
    """
    F5: Cosine distance from this sample's feature-difference vector to the
    centroid of all feature-difference vectors in the full dataset.

    Low F5  → sample change is "typical" (diff_feat near centroid_diff).
    High F5 → sample change is an outlier in feature-diff space.

    Uses: ``diff_feat``.
    """
    return _cosine_dist_1d(sample["diff_feat"], centroid_diff)


# ── Multi-sample helpers (pairwise / distributional) ─────────────────────────
# These subset-level descriptors cannot be decomposed per-sample.

def I3(pre_imgs: list[np.ndarray]) -> float:
    """
    I3: Mean pairwise L2 distance among all pre-images.

    Flattens each image to a vector, then computes the mean of all N*(N-1)/2
    pairwise L2 distances.  Returns 0 for subsets with fewer than 2 images.
    """
    n = len(pre_imgs)
    if n < 2:
        return 0.0
    vecs = [p.astype(np.float32).flatten() for p in pre_imgs]
    dists = [
        np.linalg.norm(vecs[i] - vecs[j])
        for i in range(n)
        for j in range(i + 1, n)
    ]
    return float(np.mean(dists))


def F1(all_feats: torch.Tensor) -> float:
    """
    F1: Mean pairwise cosine distance among all 2*N feature vectors (pre + post).

    all_feats: [2*N, d]
    """
    from correlation.encoder_utils import mean_pairwise_cosine_distance
    return mean_pairwise_cosine_distance(all_feats)


def _as_numpy_f32(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float32, copy=False)
    return np.asarray(x, dtype=np.float32)


def _rbf_kernel(A: np.ndarray, B: np.ndarray, sigma: float) -> np.ndarray:
    """RBF kernel matrix between rows of A (m, d) and B (n, d)."""
    a_norm = np.einsum("ij,ij->i", A, A, dtype=np.float64)
    b_norm = np.einsum("ij,ij->i", B, B, dtype=np.float64)
    sq_dist = a_norm[:, None] + b_norm[None, :] - 2.0 * (A @ B.T)
    np.maximum(sq_dist, 0.0, out=sq_dist)
    return np.exp(-sq_dist / (2.0 * sigma ** 2), dtype=np.float64)


def _zero_diagonal(K: np.ndarray) -> None:
    np.fill_diagonal(K, 0.0)


def _select_bandwidth(
    D: np.ndarray,
    method: str = "median",
    rng: np.random.Generator | None = None,
    max_samples: int = 2000,
) -> float:
    """Median heuristic: sigma from pairwise distances in the full dataset."""
    if method != "median":
        raise ValueError(f"Unsupported bandwidth method: {method}")

    N = D.shape[0]
    if rng is None:
        rng = np.random.default_rng(0)

    if N > max_samples:
        idx = rng.choice(N, size=max_samples, replace=False)
        D_sub = D[idx]
    else:
        D_sub = D

    n = D_sub.shape[0]
    if n < 2:
        return 1.0

    a_norm = np.einsum("ij,ij->i", D_sub, D_sub, dtype=np.float64)
    sq_dist = a_norm[:, None] + a_norm[None, :] - 2.0 * (D_sub @ D_sub.T)
    np.maximum(sq_dist, 0.0, out=sq_dist)
    med = float(np.median(sq_dist[np.triu_indices(n, k=1)]))
    if med <= 0.0:
        return 1.0
    return float(np.sqrt(med / 2.0))


def _mmd2_unbiased(S: np.ndarray, D: np.ndarray, sigma: float) -> float:
    k = S.shape[0]
    N = D.shape[0]

    K_SS = _rbf_kernel(S, S, sigma)
    K_DD = _rbf_kernel(D, D, sigma)
    K_SD = _rbf_kernel(S, D, sigma)

    _zero_diagonal(K_SS)
    _zero_diagonal(K_DD)

    term1 = K_SS.sum() / (k * (k - 1))
    term2 = K_DD.sum() / (N * (N - 1))
    term3 = K_SD.sum() / (k * N)
    return float(term1 + term2 - 2.0 * term3)


def F6(
    coreset_feats: torch.Tensor | np.ndarray,   # [k, d]
    dataset_feats: torch.Tensor | np.ndarray,   # [N, d]
    sigma: float | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    """
    F6: Maximum Mean Discrepancy (RBF kernel) between coreset pre-image
    features and the full-dataset pre-image feature distribution.

    Uses the unbiased MMD² estimator with diagonals zeroed, then returns
    sqrt(max(mmd², 0)) for numerical stability.

    Uses: pre-image feature vectors only (``pre_feat``).
    """
    S = _as_numpy_f32(coreset_feats)
    D = _as_numpy_f32(dataset_feats)
    k, N = S.shape[0], D.shape[0]
    if k < 2 or N < 2:
        return 0.0

    if sigma is None:
        sigma = _select_bandwidth(D, method="median", rng=rng)

    mmd2 = _mmd2_unbiased(S, D, sigma)
    return float(np.sqrt(max(mmd2, 0.0)))


def F4(
    pre_feats:     torch.Tensor,   # [N, d]
    post_feats:    torch.Tensor,   # [N, d]
    change_ratios: np.ndarray,     # [N]
) -> float:
    """
    F4: Pearson correlation between per-sample feature distance and change ratio.

    Returns 0.0 if N < 3 or if the correlation is NaN.
    """
    from scipy import stats
    from correlation.encoder_utils import cosine_distance

    n = pre_feats.shape[0]
    if n < 3:
        return 0.0
    feat_dists = cosine_distance(pre_feats, post_feats).numpy()
    r, _ = stats.pearsonr(feat_dists, change_ratios)
    return 0.0 if np.isnan(r) else float(r)


def X1(
    pixel_diffs:   np.ndarray,   # [N]  per-sample sum(|pre-post|)/(H*W)
    change_ratios: np.ndarray,   # [N]
) -> float:
    """
    X1: Spearman rank correlation between per-sample pixel-intensity change
    (||pre_i − post_i||_1 / (H*W)) and labelled change ratio.

    Returns 0.0 if N < 3 or if the correlation is NaN.
    """
    from scipy import stats

    n = len(pixel_diffs)
    if n < 3:
        return 0.0
    r, _ = stats.spearmanr(pixel_diffs, change_ratios)
    return 0.0 if np.isnan(r) else float(r)


def X2(
    subset_change_ratios:  np.ndarray,   # [N_subset]
    dataset_change_ratios: np.ndarray,   # [N_full]
    n_bins: int = 20,
) -> float:
    """
    X2: KL divergence KL(subset || full) between the label-ratio histograms
    of the subset and the full dataset.

    Both histograms are computed over [0, 1] with ``n_bins`` equal-width bins.
    Small additive smoothing (1e-10) prevents log(0).
    Returns 0.0 if the subset is empty.
    """
    if len(subset_change_ratios) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    p_sub,  _ = np.histogram(subset_change_ratios,  bins=bins)
    p_full, _ = np.histogram(dataset_change_ratios, bins=bins)

    p_sub  = p_sub.astype(np.float64)  + 1e-10
    p_full = p_full.astype(np.float64) + 1e-10
    p_sub  /= p_sub.sum()
    p_full /= p_full.sum()

    return float(np.sum(p_sub * np.log(p_sub / p_full)))
