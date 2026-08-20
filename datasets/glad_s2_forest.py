"""
GLAD-S2 Amazon Forest Change Detection dataset.

Produced by gee_scripts/export_glad_s2_patches.js +
            gee_scripts/split_patches.py

Expected layout:
  <root>/
    pre/    <- Sentinel-2 pre-disturbance GeoTIFFs  (*.tif, 6 bands)
    post/   <- Sentinel-2 post-disturbance GeoTIFFs (*.tif, 6 bands)
    mask/   <- GLAD-S2 binary alert masks            (*.tif, 0/1)
    train.txt   val.txt   test.txt

Bands: B4, B3, B2, B8, B11, B12 (RGB + NIR + SWIR1 + SWIR2)
Labels: 0 = no change, 1 = GLAD-S2 high-confidence forest loss (≥ confidence 2)

Access:
  GEE asset: UMD/GLAD/S2/V1   (free with GEE account)
  Alert paper: Hansen et al. 2016, Pickens et al. 2020
  GFW data page: https://www.globalforestwatch.org/
"""

from pathlib import Path

import numpy as np
import torch

from .base_cd_dataset import BaseCDDataset, resize_to_canonical

try:
    import rasterio
    _RASTERIO_AVAILABLE = True
except ImportError:
    _RASTERIO_AVAILABLE = False


def _require_rasterio():
    if not _RASTERIO_AVAILABLE:
        raise ImportError(
            "rasterio is required for GLADS2ForestDataset. "
            "Install it with: pip install rasterio"
        )


def _read_tif_normalised(path: Path) -> torch.Tensor:
    """
    Read a GeoTIFF and return a per-channel min-max normalised float tensor [C, H, W].
    """
    _require_rasterio()
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)   # [C, H, W]

    # Per-channel min-max normalisation to [0, 1]
    mn  = arr.min(axis=(1, 2), keepdims=True)
    mx  = arr.max(axis=(1, 2), keepdims=True)
    arr = (arr - mn) / (mx - mn + 1e-8)

    return torch.from_numpy(arr)


class GLADS2ForestDataset(BaseCDDataset):
    """
    GLAD-S2 Amazon Forest Change Dataset.

    ~10,000 bi-temporal 512×512 Sentinel-2 patch pairs covering the Amazon
    Basin. Extreme class imbalance (<5% changed pixels), which is the central
    challenge this project addresses.

    Args:
        root:      Root directory (contains pre/, post/, mask/, *.txt splits).
        split:     One of "train", "val", "test".
        transform: Optional callable applied to the returned dict.
    """

    name = "glad_s2_forest"
    N_BANDS = 6   # B4, B3, B2, B8, B11, B12

    def __init__(self, root: str, split: str = "train", transform=None):
        _require_rasterio()
        self.root = Path(root)
        self.transform = transform

        split_file = self.root / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(
                f"Split file not found: {split_file}. "
                f"Run gee_scripts/split_patches.py to generate splits."
            )
        self.samples = [
            line.strip()
            for line in split_file.read_text().splitlines()
            if line.strip()
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        stem = self.samples[idx]

        pre  = _read_tif_normalised(self.root / "pre"  / f"{stem}.tif")   # [6, H, W]
        post = _read_tif_normalised(self.root / "post" / f"{stem}.tif")   # [6, H, W]

        _require_rasterio()
        with rasterio.open(self.root / "mask" / f"{stem}.tif") as src:
            mask = src.read(1).astype(np.uint8)   # [H, W]

        change_ratio = float(mask.mean())

        pre_t  = resize_to_canonical(pre)
        post_t = resize_to_canonical(post)
        mask_t = resize_to_canonical(
            torch.from_numpy(mask).unsqueeze(0).long()
        )

        sample = {
            "img":             torch.stack([pre_t, post_t]),   # [2, 6, 512, 512]
            "gt_semantic_seg": mask_t,                          # [1, 512, 512]
            "sample_id":       f"{self.name}_{stem}",
            "change_ratio":    change_ratio,
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample
