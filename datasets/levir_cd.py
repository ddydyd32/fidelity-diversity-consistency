"""
LEVIR-CD building change detection dataset.

Download: https://justchenhao.github.io/LEVIR/
Open-CD config key: 'LEVIRCDDataset'

Expected directory layout (standard LEVIR-CD split):
  <root>/
    train/
      A/      <- pre-change images  (*.png)
      B/      <- post-change images (*.png)
      label/  <- binary masks       (*.png, 255=change)
    val/  ...
    test/ ...
"""

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .base_cd_dataset import BaseCDDataset, resize_to_canonical


class LEVIRCDDataset(BaseCDDataset):
    """
    LEVIR-CD binary change detection dataset.

    637 image pairs (256×256 px tiles, split 445/64/128).
    Domain: building appearance/disappearance, VHR aerial imagery (0.5 m/px).
    Labels: binary change mask — 255 in the PNG means "changed", converted to 0/1.

    Images are resized from their native 256×256 to CANONICAL_SIZE (512×512).

    Args:
        root:      Root directory containing train/val/test splits.
        split:     One of "train", "val", "test".
        transform: Optional callable applied to the returned dict.
    """

    name = "levir_cd"

    def __init__(self, root: str, split: str = "train", transform=None):
        self.root = Path(root) / split
        self.transform = transform
        self.samples = sorted((self.root / "A").glob("*.png"))

        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"No .png files found in {self.root / 'A'}. "
                f"Check that `root` points to the LEVIR-CD directory."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        fname = self.samples[idx].name

        pre  = np.array(Image.open(self.root / "A"     / fname).convert("RGB"))
        post = np.array(Image.open(self.root / "B"     / fname).convert("RGB"))
        mask = np.array(Image.open(self.root / "label" / fname).convert("L"))

        # LEVIR-CD labels: 255 = change, 0 = no-change → binarise to {0, 1}
        mask_bin = (mask > 127).astype(np.uint8)
        change_ratio = float(mask_bin.mean())

        pre_t  = torch.from_numpy(pre ).permute(2, 0, 1).float() / 255.0   # [3, H, W]
        post_t = torch.from_numpy(post).permute(2, 0, 1).float() / 255.0   # [3, H, W]
        mask_t = torch.from_numpy(mask_bin).unsqueeze(0).long()             # [1, H, W]

        pre_t  = resize_to_canonical(pre_t)
        post_t = resize_to_canonical(post_t)
        mask_t = resize_to_canonical(mask_t)

        sample = {
            "img":             torch.stack([pre_t, post_t]),   # [2, 3, 512, 512]
            "gt_semantic_seg": mask_t,                          # [1, 512, 512]
            "sample_id":       f"{self.name}_{fname}",
            "change_ratio":    change_ratio,
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample
