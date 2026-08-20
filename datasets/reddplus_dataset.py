"""
REDDPlus semantic change detection dataset.

CSV format (tab-separated, relative paths from <root>):
    before_img  after_img  before_label  after_label

The binary change mask is derived on the fly as pixels where
before_label != after_label (semantic change detection / SCD setup).

Data lives in:
  downloads/exports_reddplus_cloud0.10/
    exports_images_{train,val,test}/    <- RGB PNGs
    exports_labels_{train,val,test}_agree0.9/  <- label PNGs
    forest_{train,val,test}.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .base_cd_dataset import BaseCDDataset, resize_to_canonical
from .levir_cd import LEVIRCDDataset
from .glad_s2_forest import GLADS2ForestDataset


class REDDPlusDataset(BaseCDDataset):
    """
    REDDPlus semantic change detection dataset.

    Reads a tab-separated CSV with columns:
        before_img  after_img  before_label  after_label

    Paths in the CSV are relative to `root`. The binary change mask
    is derived as: changed = (before_label != after_label).

    To use a different change derivation logic, subclass and override
    `_make_change_mask`.

    Args:
        root:      Base directory prepended to all paths in the CSV.
        csv_path:  Path to the TSV file (e.g. forest_train.csv).
        transform: Optional callable applied to the returned dict.
    """

    name = "reddplus"

    def __init__(self, root: str, csv_path: str, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.df = pd.read_csv(csv_path, sep="\t")
        keep_countries = ['Brazil', 'boli2', 'bolivia']
        # if the field "before_img" contains the country name, keep the row; otherwise, drop it
        self.df = self.df[self.df["before_img"].str.contains("|".join(keep_countries))]
        print(f"Loaded REDDPlus dataset with {len(self.df)} samples after filtering for countries: {keep_countries}.")

        required = {"before_img", "after_img", "before_label", "after_label"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(
                f"CSV '{csv_path}' is missing required columns: {missing}. "
                f"Found columns: {list(self.df.columns)}"
            )

    def __len__(self) -> int:
        return len(self.df)

    def _make_change_mask(
        self,
        label_before: np.ndarray,
        label_after: np.ndarray,
    ) -> np.ndarray:
        """
        Derive binary change mask from two semantic label arrays.

        Default: pixel changed if any channel differs between before/after.
        Override this method to implement custom change logic.

        Returns:
            np.ndarray[H, W], dtype uint8, values {0, 1}.
        """
        if label_before.ndim == 3:
            diff = np.any(label_before != label_after, axis=2)
        else:
            diff = label_before != label_after
        return diff.astype(np.uint8)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        def load_img(rel_path: str) -> torch.Tensor:
            img = np.array(Image.open(self.root / rel_path).convert("RGB"))
            t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            return resize_to_canonical(t)

        def load_label(rel_path: str) -> np.ndarray:
            return np.array(Image.open(self.root / rel_path))

        pre_t  = load_img(row["before_img"])
        post_t = load_img(row["after_img"])

        lbl_before = load_label(row["before_label"])
        lbl_after  = load_label(row["after_label"])
        mask       = self._make_change_mask(lbl_before, lbl_after)  # [H, W]
        change_ratio = float(mask.mean())

        mask_t = resize_to_canonical(
            torch.from_numpy(mask).unsqueeze(0).long()
        )

        sample = {
            "img":             torch.stack([pre_t, post_t]),   # [2, 3, 512, 512]
            "gt_semantic_seg": mask_t,                          # [1, 512, 512]
            "sample_id":       f"{self.name}_{idx}_{Path(row['before_img']).stem}",
            "change_ratio":    change_ratio,
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample


# ── Dataset registry ──────────────────────────────────────────────────────────
# Single place to look up all available datasets.
# To add a new dataset: import it, subclass BaseCDDataset, and add one entry.

DATASET_REGISTRY: dict = {
    "levir_cd": {
        "class":       LEVIRCDDataset,
        "description": "Building change detection, VHR (0.5 m), LEVIR 2020",
        "url":         "https://justchenhao.github.io/LEVIR/",
        "domain":      "building",
        "imbalance":   "moderate (~15–20% changed pixels)",
        "init_kwargs": ["root", "split"],   # positional kwargs for __init__
    },
    "glad_s2_forest": {
        "class":       GLADS2ForestDataset,
        "description": "Amazon primary forest loss, Sentinel-2 (10 m), GLAD-S2 alerts (UMD)",
        "url":         "https://glad.umd.edu/dataset/glad-forest-alerts",
        "domain":      "forest",
        "imbalance":   "extreme (<5% changed pixels)",
        "init_kwargs": ["root", "split"],
    },
    "reddplus": {
        "class":       REDDPlusDataset,
        "description": "REDDPlus semantic CD dataset, loaded from TSV (before/after label pairs)",
        "url":         None,
        "domain":      "forest / custom",
        "imbalance":   "dataset-specific",
        "init_kwargs": ["root", "csv_path"],
    },
    # ── To add a new dataset ──────────────────────────────────────────────
    # "my_dataset": {
    #     "class":       MyDataset,    # must inherit BaseCDDataset
    #     "description": "...",
    #     "url":         "...",
    #     "domain":      "...",
    #     "imbalance":   "...",
    #     "init_kwargs": [...],
    # },
}


def get_dataset(name: str, **kwargs) -> BaseCDDataset:
    """
    Instantiate a dataset by name.

    Args:
        name:   Key in DATASET_REGISTRY (e.g. "levir_cd", "reddplus").
        **kwargs: Passed directly to the dataset class __init__.

    Returns:
        Instantiated BaseCDDataset.
    """
    if name not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset '{name}'. "
            f"Available: {list(DATASET_REGISTRY.keys())}"
        )
    return DATASET_REGISTRY[name]["class"](**kwargs)
