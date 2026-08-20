"""
Base class for all change detection datasets.

All datasets must return a standardised dict and resize to CANONICAL_SIZE.
"""

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# Single source of truth for patch resolution used across all datasets,
# pruners, and training configs.
CANONICAL_SIZE = (512, 512)   # (H, W)


def resize_to_canonical(tensor: torch.Tensor) -> torch.Tensor:
    """
    Resize a CHW or HW tensor to CANONICAL_SIZE.

    Selects interpolation mode by dtype:
      - long / int8 (masks) → nearest-neighbour (preserves discrete labels)
      - float (images)      → bilinear with align_corners=False

    Args:
        tensor: Tensor[C, H, W] for images or Tensor[1, H, W] for masks.
    Returns:
        Tensor resized to CANONICAL_SIZE, same dtype as input.
    """
    if tensor.shape[-2:] == torch.Size(CANONICAL_SIZE):
        return tensor  # already correct — no-op

    is_mask = tensor.dtype in (torch.long, torch.int8, torch.int16, torch.int32)
    mode = "nearest" if is_mask else "bilinear"
    align = None if is_mask else False

    return (
        F.interpolate(
            tensor.unsqueeze(0).float(),
            size=CANONICAL_SIZE,
            mode=mode,
            align_corners=align,
        )
        .squeeze(0)
        .to(tensor.dtype)
    )


class BaseCDDataset(Dataset, ABC):
    """
    Abstract base class for bi-temporal change detection datasets.

    Every concrete subclass must return a dict from __getitem__ with:
        "img":             Tensor[2, C, H, W]  — stacked [pre, post] at CANONICAL_SIZE
        "gt_semantic_seg": Tensor[1, H, W]     — binary change mask (0=no-change, 1=change)
        "sample_id":       str                 — unique ID used for coreset index tracking
        "change_ratio":    float               — fraction of pixels that changed (for pruners)

    All spatial tensors MUST be at CANONICAL_SIZE = (512, 512).
    Use resize_to_canonical() in your __getitem__ to enforce this.
    """

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, idx: int) -> dict: ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable dataset name, used in result filenames."""
        ...
