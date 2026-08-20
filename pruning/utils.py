"""
Score aggregation utilities: reduce per-pixel score maps to sample-level scalars.

This is the core adaptation for applying classification-era coreset methods
to dense prediction (change detection) tasks with extreme class imbalance.
"""

import torch


def aggregate_score(
    pixel_scores: torch.Tensor,
    change_mask: torch.Tensor,
    strategy: str = "change_weighted",
) -> float:
    """
    Reduce a per-pixel score map to a single sample-level importance score.

    Three strategies handle the extreme class imbalance (<5% changed pixels)
    typical in forest disturbance datasets:

        "mean"
            Plain mean over all pixels. Dominated by background in highly
            imbalanced datasets — not recommended for forest data.

        "change_only"
            Mean over changed pixels only. Ignores background entirely.
            Risk: samples with very few changed pixels get noisy scores.

        "change_weighted"  (recommended default)
            Inverse-frequency weighted mean: changed pixels receive weight
            proportional to 1/change_ratio so they contribute symmetrically
            with unchanged pixels regardless of imbalance ratio. This is the
            segmentation analogue of class-balanced loss weighting.

    Args:
        pixel_scores: Tensor[H, W] — per-pixel score (e.g. EL2N error per pixel).
        change_mask:  Tensor[H, W] — ground-truth binary change mask (0/1 or bool).
        strategy:     Aggregation strategy. One of: "mean", "change_only",
                      "change_weighted".

    Returns:
        Scalar float — sample-level importance score.
    """
    if strategy == "mean":
        return pixel_scores.mean().item()

    changed  = change_mask.bool()
    n_changed = changed.sum().item()

    if n_changed == 0:
        # No change pixels: score on no-change region only.
        # Useful for retaining hard negatives (samples that look like change
        # but aren't) when using change_only or change_weighted strategies.
        return pixel_scores.mean().item()

    if strategy == "change_only":
        return pixel_scores[changed].mean().item()

    if strategy == "change_weighted":
        total            = float(pixel_scores.numel())
        n_unchanged      = total - n_changed
        weight_changed   = total / (n_changed   + 1e-8)
        weight_unchanged = total / (n_unchanged + 1e-8)
        w = torch.where(changed,
                        torch.tensor(weight_changed,   device=pixel_scores.device),
                        torch.tensor(weight_unchanged, device=pixel_scores.device))
        return (pixel_scores * w).mean().item()

    raise ValueError(
        f"Unknown aggregation strategy '{strategy}'. "
        f"Choose one of: 'mean', 'change_only', 'change_weighted'."
    )
